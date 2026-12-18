"""Bounded, single-shot MP4 export for one verified Phase 7 render job.

FFmpeg/ffprobe are optional user-installed executables. This module never runs
at import time, never uses a shell, accepts only verified project PNG/WAV inputs,
and supports optional bounded PCM-WAV music. The subprocess controls are
best-effort defense-in-depth, not an OS/container sandbox.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import wave
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import Field, ValidationError, model_validator

from studio_core.models import StrictModel, utcnow
from studio_core.render_jobs import RenderJobError, SceneRenderService
from studio_core.speech_jobs import SpeechJobError, SpeechJobService
from studio_core.storage import ProjectStore, StorageError, atomic_write

try:
    import fcntl
except ImportError:  # pragma: no cover - Linux/Colab uses flock; threads remain serialized.
    fcntl = None  # type: ignore[assignment]

try:
    import resource
except ImportError:  # pragma: no cover - export worker is Linux/POSIX only.
    resource = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

VIDEO_EXPORT_SCHEMA_VERSION = 1
VIDEO_EXPORT_PLAN_SCHEMA_VERSION = 1
MAX_EXPORT_DURATION_SECONDS = 10.0
MAX_EXPORT_FRAMES = 240
MAX_EXPORT_FPS = 24
MAX_EXPORT_MUSIC_BYTES = 50 * 1024 * 1024
MAX_EXPORT_MUSIC_SECONDS = 120.0
MAX_EXPORT_FRAME_INPUT_BYTES = 512 * 1024 * 1024
MAX_EXPORT_MP4_BYTES = 128 * 1024 * 1024
MAX_EXPORT_JSON_BYTES = 4 * 1024 * 1024
MAX_EXPORT_JOB_JSON_BYTES = 1024 * 1024
MAX_FFPROBE_JSON_BYTES = 64 * 1024
MAX_FFMPEG_TIMEOUT_SECONDS = 300.0
MAX_FFMPEG_PREFLIGHT_TIMEOUT_SECONDS = 30.0
MAX_FFMPEG_LOG_TAIL_BYTES = 12 * 1024
MAX_PROCESS_LOG_BYTES = 2 * 1024 * 1024
MAX_MUSIC_GAIN = 0.30
MIN_MUSIC_GAIN = 0.0
_SAFE_RESOLUTIONS = {"480x270", "640x360", "960x540"}
SUPPORTED_VIDEO_ENCODERS = ("libx264", "libvpx-vp9", "libsvtav1")
VIDEO_CODEC_FALLBACKS = ("libvpx-vp9", "libsvtav1")
VideoCodec = Literal["libx264", "libvpx-vp9", "libsvtav1"]
_PROBE_CODEC_NAMES: dict[str, str] = {
    "libx264": "h264",
    "libvpx-vp9": "vp9",
    "libsvtav1": "av1",
}
_VIDEO_ENCODER_OPTIONS: dict[str, tuple[str, ...]] = {
    "libx264": ("-preset", "veryfast", "-crf", "23"),
    "libvpx-vp9": ("-deadline", "realtime", "-cpu-used", "5", "-crf", "33", "-b:v", "0"),
    "libsvtav1": ("-preset", "10", "-crf", "38"),
}
_ENCODER_ROW_PATTERN = re.compile(r"(?m)^\s*[A-Z.]{6}[ \t]+([A-Za-z0-9_-]+)(?:[ \t]|$)")
_PROJECT_ID_PATTERN = r"^[0-9a-f]{64}$"


class VideoExportError(StorageError):
    """A bounded audio/video export or its persisted result is invalid."""


class VideoExportBusyError(VideoExportError):
    """A different export writer currently owns this DATA_DIR."""


class VideoExportOptions(StrictModel):
    """Small safe option surface; output codec choices map to fixed encoder settings."""

    video_codec: VideoCodec = "libx264"
    music_gain: float = Field(
        default=0.12,
        ge=MIN_MUSIC_GAIN,
        le=MAX_MUSIC_GAIN,
        allow_inf_nan=False,
    )


class VideoExportPlan(StrictModel):
    """Immutable one-render-job export snapshot, tied to verified audio and frames."""

    schema_version: Literal[1] = VIDEO_EXPORT_PLAN_SCHEMA_VERSION
    export_id: UUID
    project_id: UUID
    render_job_id: UUID
    render_plan_sha256: str = Field(pattern=_PROJECT_ID_PATTERN)
    speech_job_id: UUID
    unit_id: str = Field(pattern=r"^[1-9][0-9]*:[1-9][0-9]*$", max_length=16)
    source_audio_sha256: str = Field(pattern=_PROJECT_ID_PATTERN)
    source_audio_duration_seconds: float = Field(gt=0, le=120.0, allow_inf_nan=False)
    frame_count: int = Field(ge=1, le=MAX_EXPORT_FRAMES)
    rendered_duration_seconds: float = Field(
        gt=0, le=MAX_EXPORT_DURATION_SECONDS, allow_inf_nan=False
    )
    fps: Literal[12, 24]
    resolution: Literal["480x270", "640x360", "960x540"]
    music_sha256: str | None = Field(default=None, pattern=_PROJECT_ID_PATTERN)
    music_byte_size: int | None = Field(default=None, ge=1, le=MAX_EXPORT_MUSIC_BYTES)
    music_duration_seconds: float | None = Field(
        default=None, gt=0, le=MAX_EXPORT_MUSIC_SECONDS, allow_inf_nan=False
    )
    music_sample_rate: int | None = Field(default=None, ge=8000, le=192000)
    music_channels: int | None = Field(default=None, ge=1, le=2)
    music_source_name: str | None = Field(default=None, min_length=1, max_length=160)
    options: VideoExportOptions = Field(default_factory=VideoExportOptions)
    created_at: datetime = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def inputs_and_mix_match(self) -> VideoExportPlan:
        if self.export_id.int == 0:
            raise ValueError("Video export ID cannot be empty.")
        expected_duration = self.frame_count / self.fps
        if abs(self.rendered_duration_seconds - expected_duration) > 1e-6:
            raise ValueError("Export duration must match the selected verified frame count/FPS.")
        if self.rendered_duration_seconds > self.source_audio_duration_seconds + 1e-9:
            raise ValueError("Export frames must not outlast the matching verified dialogue WAV.")
        music_fields = (
            self.music_sha256,
            self.music_byte_size,
            self.music_duration_seconds,
            self.music_sample_rate,
            self.music_channels,
            self.music_source_name,
        )
        if self.music_sha256 is None:
            if any(value is not None for value in music_fields[1:]):
                raise ValueError("Music metadata cannot be present without a music hash.")
        elif any(value is None for value in music_fields):
            raise ValueError("Optional music requires a complete WAV/hash snapshot.")
        return self


class VideoExportJob(StrictModel):
    """Progress and integrity metadata for one final MP4."""

    schema_version: Literal[1] = VIDEO_EXPORT_SCHEMA_VERSION
    id: UUID
    project_id: UUID
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    status: Literal["pending", "running", "interrupted", "failed", "completed"] = "pending"
    stage: str = Field(default="pending", min_length=1, max_length=200)
    plan_sha256: str = Field(pattern=_PROJECT_ID_PATTERN)
    ffmpeg_version: str | None = Field(default=None, max_length=200)
    ffprobe_version: str | None = Field(default=None, max_length=200)
    video_codec: VideoCodec | None = None
    output_sha256: str | None = Field(default=None, pattern=_PROJECT_ID_PATTERN)
    output_byte_size: int | None = Field(default=None, ge=1, le=MAX_EXPORT_MP4_BYTES)
    output_duration_seconds: float | None = Field(
        default=None, gt=0, le=MAX_EXPORT_DURATION_SECONDS + 0.25
    )
    error: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def output_matches_status(self) -> VideoExportJob:
        output_values = (self.output_sha256, self.output_byte_size, self.output_duration_seconds)
        if self.status == "completed":
            if self.video_codec is None:
                # Phase 8's first prototype supported only libx264; preserve those saved jobs.
                self.video_codec = "libx264"
            if any(value is None for value in output_values):
                raise ValueError("A completed export requires verified MP4 metadata and hash.")
            if not self.ffmpeg_version or not self.ffprobe_version:
                raise ValueError("A completed export must record both tool versions.")
            if self.error is not None:
                raise ValueError("A completed export cannot include an error.")
        elif any(value is not None for value in output_values):
            raise ValueError("Non-completed export jobs cannot advertise an output artifact.")
        return self


class FFmpegToolInfo(StrictModel):
    ffmpeg_version: str = Field(min_length=1, max_length=200)
    ffprobe_version: str = Field(min_length=1, max_length=200)
    available_video_encoders: list[VideoCodec] = Field(default_factory=list, max_length=3)


def resolve_video_codec(requested: VideoCodec, available: Sequence[str]) -> VideoCodec:
    """Resolve libx264 preference to a supported fallback, or explain the missing encoder."""
    if requested not in SUPPORTED_VIDEO_ENCODERS:
        raise VideoExportError(f"Unsupported requested video encoder: {requested!r}.")
    available_set = set(available)
    if requested in available_set:
        return requested
    if requested == "libx264":
        for fallback in VIDEO_CODEC_FALLBACKS:
            if fallback in available_set:
                return fallback  # type: ignore[return-value] -- tuple values are the VideoCodec literals.
        detected = ", ".join(codec for codec in SUPPORTED_VIDEO_ENCODERS if codec in available_set)
        detail = detected or "none"
        raise VideoExportError(
            "This FFmpeg build does not expose libx264 or a supported fallback "
            "(libvpx-vp9/libsvtav1). Supported video encoders detected: "
            f"{detail}. Install an FFmpeg build with one of these encoders and AAC."
        )
    detected = ", ".join(codec for codec in SUPPORTED_VIDEO_ENCODERS if codec in available_set)
    detail = detected or "none"
    raise VideoExportError(
        f"Requested FFmpeg video encoder {requested!r} is unavailable. "
        f"Supported video encoders detected: {detail}. Choose an available codec or install "
        "a build with the requested encoder."
    )


class MP4ProbeInfo(StrictModel):
    """Normalized subset of ffprobe output used to verify a generated MP4."""

    format_name: str = Field(min_length=1, max_length=200)
    duration_seconds: float = Field(
        gt=0, le=MAX_EXPORT_DURATION_SECONDS + 0.25, allow_inf_nan=False
    )
    size_bytes: int = Field(gt=0, le=MAX_EXPORT_MP4_BYTES)
    video_codec: str = Field(min_length=1, max_length=32)
    width: int = Field(ge=1, le=960)
    height: int = Field(ge=1, le=540)
    frame_rate: float = Field(gt=0, le=MAX_EXPORT_FPS, allow_inf_nan=False)
    frame_count: int | None = Field(default=None, ge=1, le=MAX_EXPORT_FRAMES)
    audio_codec: str = Field(min_length=1, max_length=32)
    sample_rate: int = Field(ge=8000, le=192000)
    channels: int = Field(ge=1, le=2)


@dataclass(frozen=True)
class VideoExportOutcome:
    """A completed job plus its hash-verified playback/download path."""

    job: VideoExportJob
    path: Path
    probe: MP4ProbeInfo


def _thread_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve(strict=False))
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.Lock())


_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()
_LOCK_WARNING_EMITTED = False


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _read_bounded_bytes(path: Path, *, maximum_bytes: int, label: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise VideoExportError(f"{label} is missing or is a symbolic link.")
    try:
        with path.open("rb") as source:
            content = source.read(maximum_bytes + 1)
    except OSError as exc:
        raise VideoExportError(f"Could not read {label}.") from exc
    if len(content) > maximum_bytes:
        raise VideoExportError(f"{label} exceeds the configured size limit.")
    return content


def _sha256_file(path: Path, *, maximum_bytes: int = MAX_EXPORT_MP4_BYTES) -> str:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum_bytes:
        raise VideoExportError("File is missing, symlinked, or exceeds its hash-check size cap.")
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            total += len(chunk)
            if total > maximum_bytes:
                raise VideoExportError("File grew beyond its hash-check size cap.")
            digest.update(chunk)
    return digest.hexdigest()


def _safe_copy_hash(
    source: Path,
    destination: Path,
    *,
    maximum_bytes: int,
    expected_sha256: str | None = None,
) -> tuple[int, str]:
    if (
        source.is_symlink()
        or not source.is_file()
        or destination.exists()
        or destination.is_symlink()
    ):
        raise VideoExportError("Export staging requires regular, non-symlink files.")
    digest = hashlib.sha256()
    written = 0
    try:
        with source.open("rb") as input_file, destination.open("xb") as output_file:
            while True:
                chunk = input_file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > maximum_bytes:
                    raise VideoExportError("Staged export input exceeds the configured size cap.")
                digest.update(chunk)
                output_file.write(chunk)
            output_file.flush()
            os.fsync(output_file.fileno())
    except VideoExportError:
        destination.unlink(missing_ok=True)
        raise
    except OSError as exc:
        destination.unlink(missing_ok=True)
        raise VideoExportError("Could not make a private export input snapshot.") from exc
    sha256 = digest.hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        destination.unlink(missing_ok=True)
        raise VideoExportError("An export input changed while it was staged.")
    return written, sha256


def _json_no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value: {value}")


def _parse_json(content: bytes, *, label: str) -> object:
    try:
        return json.loads(
            content.decode("utf-8"),
            object_pairs_hook=_json_no_duplicates,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise VideoExportError(f"{label} is not strict UTF-8 JSON.") from exc


def _positive_int(value: object, label: str, maximum: int) -> int:
    if type(value) is int:
        parsed = value
    elif isinstance(value, str) and re.fullmatch(r"[0-9]{1,12}", value):
        parsed = int(value)
    else:
        raise VideoExportError(f"ffprobe returned an invalid {label}.")
    if parsed <= 0 or parsed > maximum:
        raise VideoExportError(f"ffprobe returned an out-of-bounds {label}.")
    return parsed


def parse_ffprobe_json(content: bytes) -> MP4ProbeInfo:
    """Parse a tiny, duplicate-free ffprobe result for exactly one video+audio MP4."""
    document = _parse_json(content, label="ffprobe result")
    if not isinstance(document, dict) or set(document) != {"format", "streams"}:
        raise VideoExportError("ffprobe result has an unexpected document shape.")
    format_data = document["format"]
    streams = document["streams"]
    if not isinstance(format_data, dict) or not isinstance(streams, list) or len(streams) != 2:
        raise VideoExportError("Export must contain exactly one video and one audio stream.")
    videos = [
        item for item in streams if isinstance(item, dict) and item.get("codec_type") == "video"
    ]
    audios = [
        item for item in streams if isinstance(item, dict) and item.get("codec_type") == "audio"
    ]
    if len(videos) != 1 or len(audios) != 1:
        raise VideoExportError(
            "Export must contain exactly one supported video and one AAC audio stream."
        )
    video, audio = videos[0], audios[0]
    format_name = format_data.get("format_name")
    if not isinstance(format_name, str) or not format_name or len(format_name) > 200:
        raise VideoExportError("ffprobe returned an invalid MP4 container name.")
    duration_raw = format_data.get("duration")
    if isinstance(duration_raw, bool):
        raise VideoExportError("ffprobe returned an invalid MP4 duration.")
    try:
        duration = float(duration_raw)
    except (TypeError, ValueError) as exc:
        raise VideoExportError("ffprobe returned an invalid MP4 duration.") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise VideoExportError("ffprobe returned a non-finite or empty MP4 duration.")
    size = _positive_int(format_data.get("size"), "MP4 size", MAX_EXPORT_MP4_BYTES)
    codec_video = video.get("codec_name")
    codec_audio = audio.get("codec_name")
    if not isinstance(codec_video, str) or not isinstance(codec_audio, str):
        raise VideoExportError("ffprobe did not report the output codecs.")
    frame_rate_raw = video.get("avg_frame_rate") or video.get("r_frame_rate")
    try:
        frame_rate = float(Fraction(str(frame_rate_raw)))
    except (ValueError, ZeroDivisionError, TypeError) as exc:
        raise VideoExportError("ffprobe returned an invalid video frame rate.") from exc
    if not math.isfinite(frame_rate) or frame_rate <= 0:
        raise VideoExportError("ffprobe returned a non-finite video frame rate.")
    width = _positive_int(video.get("width"), "video width", 960)
    height = _positive_int(video.get("height"), "video height", 540)
    sample_rate = _positive_int(audio.get("sample_rate"), "audio sample rate", 192000)
    channels = _positive_int(audio.get("channels"), "audio channel count", 2)
    if channels not in (1, 2):
        raise VideoExportError("ffprobe returned an unsupported output channel count.")
    frame_count_raw = video.get("nb_frames")
    frame_count = None
    if frame_count_raw not in (None, "N/A", ""):
        frame_count = _positive_int(frame_count_raw, "video frame count", MAX_EXPORT_FRAMES)
    try:
        return MP4ProbeInfo(
            format_name=format_name,
            duration_seconds=duration,
            size_bytes=size,
            video_codec=codec_video,
            width=width,
            height=height,
            frame_rate=frame_rate,
            frame_count=frame_count,
            audio_codec=codec_audio,
            sample_rate=sample_rate,
            channels=channels,
        )
    except ValidationError as exc:
        raise VideoExportError("ffprobe metadata exceeded the export limits.") from exc


def _wav_metadata(
    content: bytes, *, label: str, maximum_bytes: int, maximum_duration: float
) -> tuple[int, int, int, float]:
    if not isinstance(content, bytes) or not 44 <= len(content) <= maximum_bytes:
        raise VideoExportError(f"{label} is empty or exceeds the configured WAV size limit.")
    if content[:4] != b"RIFF" or content[8:12] != b"WAVE":
        raise VideoExportError(f"{label} must be a RIFF/WAVE file.")
    try:
        with wave.open(BytesIO(content), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
            compression = wav_file.getcomptype()
    except (wave.Error, EOFError, OSError) as exc:
        raise VideoExportError(f"{label} is not a supported PCM WAV file.") from exc
    if compression != "NONE":
        raise VideoExportError(f"{label} must use uncompressed PCM audio.")
    if channels not in (1, 2) or sample_width not in (1, 2, 3, 4):
        raise VideoExportError(f"{label} has an unsupported channel count or sample width.")
    if not 8000 <= sample_rate <= 192000 or frame_count <= 0:
        raise VideoExportError(f"{label} has invalid PCM sample metadata.")
    duration = frame_count / sample_rate
    if not math.isfinite(duration) or duration > maximum_duration:
        raise VideoExportError(f"{label} exceeds the configured duration limit.")
    if frame_count * channels * sample_width > len(content):
        raise VideoExportError(f"{label} declares more PCM data than the file contains.")
    return sample_rate, channels, frame_count, duration


def validate_mp4_container(path: Path) -> None:
    """Check bounded top-level ISO BMFF boxes; codec/timing checks use ffprobe too."""
    if path.is_symlink() or not path.is_file():
        raise VideoExportError("MP4 output is missing or is not a regular file.")
    size = path.stat().st_size
    if not 32 <= size <= MAX_EXPORT_MP4_BYTES:
        raise VideoExportError("MP4 output is empty or exceeds the configured size cap.")
    boxes: list[tuple[bytes, int]] = []
    offset = 0
    try:
        with path.open("rb") as source:
            while offset < size:
                if len(boxes) >= 4096 or size - offset < 8:
                    raise VideoExportError("MP4 contains an invalid or excessive box structure.")
                header = source.read(8)
                box_size = int.from_bytes(header[:4], "big")
                box_type = header[4:8]
                header_size = 8
                if box_size == 1:
                    extended = source.read(8)
                    if len(extended) != 8:
                        raise VideoExportError("MP4 contains a truncated extended box header.")
                    box_size = int.from_bytes(extended, "big")
                    header_size = 16
                elif box_size == 0:
                    box_size = size - offset
                if box_size < header_size or offset + box_size > size:
                    raise VideoExportError("MP4 contains an invalid box size.")
                boxes.append((box_type, offset))
                source.seek(offset + box_size)
                offset += box_size
    except OSError as exc:
        raise VideoExportError("Could not inspect MP4 container structure.") from exc
    types = [kind for kind, _ in boxes]
    if not types or types[0] != b"ftyp" or b"moov" not in types or b"mdat" not in types:
        raise VideoExportError("MP4 is missing a required ftyp, moov or mdat box.")
    if types.index(b"moov") > types.index(b"mdat"):
        raise VideoExportError("MP4 metadata is not in fast-start order.")


def _safe_remove_tree(path: Path, parent: Path) -> None:
    if path.is_symlink():
        path.unlink()
        return
    if not path.exists():
        return
    try:
        resolved_parent = parent.resolve(strict=True)
        resolved_path = path.resolve(strict=True)
        resolved_path.relative_to(resolved_parent)
    except (OSError, ValueError) as exc:
        raise VideoExportError(
            "Refusing to remove export files outside their private directory."
        ) from exc
    if resolved_path.is_dir():
        shutil.rmtree(resolved_path)
    else:
        resolved_path.unlink()


class VideoExportStore:
    """Bounded export metadata and artifacts under each project's exports directory."""

    def __init__(self, projects: ProjectStore):
        self.projects = projects
        self.settings = projects.settings
        try:
            self.settings.initialise()
        except OSError as exc:
            raise VideoExportError("Could not initialise video-export storage.") from exc

    def _project_exports_dir(self, project_id: UUID | str, *, create: bool) -> Path:
        try:
            project_uuid = UUID(str(project_id))
            self.projects.load(project_uuid)
            project_dir = self.projects.project_path(project_uuid)
            if project_dir.is_symlink():
                raise VideoExportError("Project directory must not be a symbolic link.")
            project_root = project_dir.resolve(strict=True)
            project_root.relative_to(self.settings.projects_dir.resolve(strict=True))
            exports_dir = project_dir / "exports"
            if exports_dir.is_symlink():
                raise VideoExportError(
                    "Project video-export directory must not be a symbolic link."
                )
            if create:
                exports_dir.mkdir(mode=0o700, exist_ok=True)
            elif not exports_dir.exists():
                return exports_dir
            elif not exports_dir.is_dir():
                raise VideoExportError("Project video-export path is not a directory.")
            exports_dir.resolve(strict=exports_dir.exists()).relative_to(project_root)
            return exports_dir
        except VideoExportError:
            raise
        except (StorageError, OSError, ValueError) as exc:
            raise VideoExportError("Could not access project video-export storage safely.") from exc

    def _job_dir(
        self, project_id: UUID | str, export_id: UUID | str, *, create: bool = False
    ) -> Path:
        try:
            export_uuid = UUID(str(export_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise VideoExportError("Invalid video-export ID.") from exc
        root = self._project_exports_dir(project_id, create=create)
        job_dir = root / str(export_uuid)
        if job_dir.is_symlink():
            raise VideoExportError("Video-export job directory must not be a symbolic link.")
        if create:
            try:
                job_dir.mkdir(mode=0o700, exist_ok=False)
            except OSError as exc:
                raise VideoExportError(
                    "Could not create a new video-export job directory."
                ) from exc
        elif not job_dir.is_dir():
            raise VideoExportError("Video-export job directory is missing.")
        try:
            job_dir.resolve(strict=True).relative_to(root.resolve(strict=True))
        except (OSError, ValueError) as exc:
            raise VideoExportError("Video-export job escaped its project directory.") from exc
        return job_dir

    def job_directory(self, project_id: UUID | str, export_id: UUID | str) -> Path:
        return self._job_dir(project_id, export_id)

    def _read_model(self, path: Path, model: type[StrictModel], label: str, limit: int) -> Any:
        if path.is_symlink() or not path.is_file():
            raise VideoExportError(f"{label} is missing or is a symbolic link.")
        try:
            if path.stat().st_size > limit:
                raise VideoExportError(f"{label} exceeds the configured size limit.")
            document = _parse_json(
                _read_bounded_bytes(path, maximum_bytes=limit, label=label), label=label
            )
            return model.model_validate(document)
        except VideoExportError:
            raise
        except (OSError, ValidationError) as exc:
            raise VideoExportError(f"{label} is invalid or unreadable.") from exc

    def create(
        self, job: VideoExportJob, plan: VideoExportPlan, music_bytes: bytes | None
    ) -> VideoExportJob:
        if job.id != plan.export_id or job.project_id != plan.project_id:
            raise VideoExportError("Video-export metadata does not match its immutable plan.")
        encoded = (plan.model_dump_json(indent=2) + "\n").encode("utf-8")
        if len(encoded) > MAX_EXPORT_JSON_BYTES:
            raise VideoExportError("Video-export plan exceeds its bounded size limit.")
        if _sha256_bytes(encoded) != job.plan_sha256 or job.status != "pending":
            raise VideoExportError("Video-export metadata does not match the immutable plan hash.")
        if (music_bytes is None) != (plan.music_sha256 is None):
            raise VideoExportError("Optional music bytes do not match the export plan.")
        job_dir = self._job_dir(job.project_id, job.id, create=True)
        try:
            if music_bytes is not None:
                if (
                    _sha256_bytes(music_bytes) != plan.music_sha256
                    or len(music_bytes) != plan.music_byte_size
                ):
                    raise VideoExportError("Optional music bytes do not match the saved plan hash.")
                _atomic_write_bytes(job_dir / "music.wav", music_bytes)
            atomic_write(job_dir / "plan.json", encoded.decode("utf-8"))
            atomic_write(job_dir / "job.json", job.model_dump_json(indent=2) + "\n")
        except Exception:
            try:
                _safe_remove_tree(job_dir, job_dir.parent)
            except VideoExportError:
                logger.warning("Could not clean incomplete video-export directory %s", job_dir)
            raise
        return job

    def load(self, project_id: UUID | str, export_id: UUID | str) -> VideoExportJob:
        job_uuid = UUID(str(export_id))
        job_dir = self._job_dir(project_id, job_uuid)
        job = self._read_model(
            job_dir / "job.json",
            VideoExportJob,
            "video-export job metadata",
            MAX_EXPORT_JOB_JSON_BYTES,
        )
        if job.id != job_uuid or job.project_id != UUID(str(project_id)):
            raise VideoExportError("Video-export job IDs do not match their storage directory.")
        return job

    def load_plan(self, project_id: UUID | str, export_id: UUID | str) -> VideoExportPlan:
        job = self.load(project_id, export_id)
        job_dir = self._job_dir(project_id, export_id)
        plan = self._read_model(
            job_dir / "plan.json", VideoExportPlan, "video-export plan", MAX_EXPORT_JSON_BYTES
        )
        if plan.project_id != job.project_id or plan.export_id != job.id:
            raise VideoExportError("Video-export plan IDs do not match their storage directory.")
        if (
            _sha256_file(job_dir / "plan.json", maximum_bytes=MAX_EXPORT_JSON_BYTES)
            != job.plan_sha256
        ):
            raise VideoExportError("Video-export plan hash no longer matches its job metadata.")
        return plan

    def save(self, job: VideoExportJob) -> VideoExportJob:
        job_dir = self._job_dir(job.project_id, job.id)
        path = job_dir / "job.json"
        if path.is_symlink():
            raise VideoExportError("Video-export job metadata must not be a symbolic link.")
        updated = VideoExportJob.model_validate(
            job.model_copy(update={"updated_at": utcnow()}).model_dump()
        )
        encoded = updated.model_dump_json(indent=2) + "\n"
        if len(encoded.encode("utf-8")) > MAX_EXPORT_JOB_JSON_BYTES:
            raise VideoExportError("Video-export job metadata exceeds its size limit.")
        atomic_write(path, encoded)
        return updated

    def list(self, project_id: UUID | str) -> list[VideoExportJob]:
        root = self._project_exports_dir(project_id, create=False)
        if not root.exists():
            return []
        try:
            entries = sorted(root.iterdir())
        except OSError as exc:
            raise VideoExportError("Could not list video-export jobs.") from exc
        jobs: list[VideoExportJob] = []
        for entry in entries:
            if not entry.is_dir() or entry.is_symlink() or entry.name.startswith("."):
                continue
            if not (entry / "job.json").is_file():
                continue
            try:
                jobs.append(self.load(project_id, entry.name))
            except VideoExportError as exc:
                logger.warning("Skipping unreadable video-export job %s: %s", entry.name, exc)
        return sorted(jobs, key=lambda item: (item.created_at, str(item.id)))

    def output_path(self, project_id: UUID | str, export_id: UUID | str) -> Path:
        job_dir = self._job_dir(project_id, export_id)
        path = job_dir / "final.mp4"
        if path.is_symlink():
            raise VideoExportError("MP4 output must not be a symbolic link.")
        try:
            path.resolve(strict=False).relative_to(job_dir.resolve(strict=True))
        except (OSError, ValueError) as exc:
            raise VideoExportError("MP4 output escaped its private export directory.") from exc
        return path

    def remove_output(self, project_id: UUID | str, export_id: UUID | str) -> None:
        path = self.output_path(project_id, export_id)
        if path.exists():
            path.unlink()

    @contextmanager
    def writer_lock(self) -> Iterator[None]:
        lock_path = self.settings.data_dir / ".video-exports.lock"
        thread_lock = _thread_lock_for(lock_path)
        if not thread_lock.acquire(blocking=False):
            raise VideoExportBusyError("Another video-export worker is active in this notebook.")
        lock_file = None
        global _LOCK_WARNING_EMITTED
        try:
            if fcntl is not None:
                try:
                    lock_file = lock_path.open("a+b")
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if lock_file is not None:
                        lock_file.close()
                        lock_file = None
                    if exc.errno in {errno.EACCES, errno.EAGAIN}:
                        raise VideoExportBusyError(
                            "Another runtime holds the export lock."
                        ) from exc
                    if not _LOCK_WARNING_EMITTED:
                        logger.warning("Filesystem advisory locks are unavailable for exports.")
                        _LOCK_WARNING_EMITTED = True
            yield
        finally:
            if lock_file is not None:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                lock_file.close()
            thread_lock.release()


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    temporary: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=".tmp-music-", delete=False
        ) as file:
            temporary = Path(file.name)
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        temporary = None
    except OSError as exc:
        raise VideoExportError("Could not persist the optional music WAV.") from exc
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove temporary music input %s", temporary)


def _resolve_executable(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 1000:
        raise VideoExportError(f"Enter a {label} executable name or absolute path.")
    value = value.strip()
    if os.sep in value or (os.altsep and os.altsep in value):
        try:
            candidate = Path(value).expanduser().resolve(strict=True)
        except OSError as exc:
            raise VideoExportError(
                f"{label} executable was not found at the entered path."
            ) from exc
        found = str(candidate)
    else:
        found = shutil.which(value) or ""
    path = Path(found) if found else None
    if path is None or not path.is_file() or not os.access(path, os.X_OK):
        raise VideoExportError(
            f"{label} was not found or is not executable. Install a trusted FFmpeg build separately; "
            "this project does not download or install it."
        )
    return str(path)


def _terminate_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (OSError, AttributeError):
        try:
            process.terminate()
        except OSError:
            pass
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (OSError, AttributeError):
            try:
                process.kill()
            except OSError:
                pass
        try:
            process.wait(timeout=5.0)
        except (OSError, subprocess.TimeoutExpired):
            pass


class FFmpegRunner:
    """Fixed-argv FFmpeg/ffprobe adapter with bounded logs, environment and resources."""

    def __init__(
        self,
        settings_root: Path,
        *,
        ffmpeg_executable: str = "ffmpeg",
        ffprobe_executable: str | None = None,
        timeout_seconds: float = MAX_FFMPEG_TIMEOUT_SECONDS,
    ) -> None:
        if (
            not math.isfinite(timeout_seconds)
            or not 1 <= timeout_seconds <= MAX_FFMPEG_TIMEOUT_SECONDS
        ):
            raise VideoExportError("FFmpeg timeout is outside the configured limit.")
        if os.name != "posix" or resource is None:
            raise VideoExportError("Guarded FFmpeg export currently requires Linux/POSIX limits.")
        self.settings_root = Path(settings_root)
        self.ffmpeg_executable = ffmpeg_executable.strip()
        self.ffprobe_executable = ffprobe_executable.strip() if ffprobe_executable else None
        self.timeout_seconds = timeout_seconds

    def _private_root(self) -> Path:
        if self.settings_root.is_symlink():
            raise VideoExportError("FFmpeg scratch storage must not be a symbolic link.")
        try:
            self.settings_root.mkdir(parents=True, exist_ok=True)
            root = self.settings_root.resolve(strict=True)
            if not root.is_dir():
                raise VideoExportError("FFmpeg scratch storage must be a directory.")
            return root
        except VideoExportError:
            raise
        except OSError as exc:
            raise VideoExportError("Could not prepare private FFmpeg scratch storage.") from exc

    def _executables(self) -> tuple[str, str]:
        ffmpeg = _resolve_executable(self.ffmpeg_executable, "FFmpeg")
        if self.ffprobe_executable:
            ffprobe = _resolve_executable(self.ffprobe_executable, "ffprobe")
        elif os.sep in self.ffmpeg_executable or (
            os.altsep and os.altsep in self.ffmpeg_executable
        ):
            sibling_name = (
                "ffprobe.exe" if self.ffmpeg_executable.lower().endswith(".exe") else "ffprobe"
            )
            sibling = Path(ffmpeg).with_name(sibling_name)
            ffprobe = _resolve_executable(str(sibling), "ffprobe")
        else:
            ffprobe = _resolve_executable("ffprobe", "ffprobe")
        return ffmpeg, ffprobe

    @staticmethod
    def _child_environment(workdir: Path) -> dict[str, str]:
        environment = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(workdir),
            "TMPDIR": str(workdir),
            "TEMP": str(workdir),
            "TMP": str(workdir),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "OMP_NUM_THREADS": "2",
        }
        if "LD_LIBRARY_PATH" in os.environ:
            environment["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        return environment

    @staticmethod
    def _tail(path: Path) -> str:
        try:
            with path.open("rb") as source:
                source.seek(0, os.SEEK_END)
                size = source.tell()
                source.seek(max(0, size - MAX_FFMPEG_LOG_TAIL_BYTES))
                return source.read(MAX_FFMPEG_LOG_TAIL_BYTES).decode("utf-8", errors="replace")
        except OSError:
            return ""

    def _launch(
        self,
        command: Sequence[str],
        *,
        workdir: Path,
        label: str,
        timeout: float,
        stdout_path: Path | None = None,
        max_file_bytes: int = MAX_PROCESS_LOG_BYTES,
    ) -> tuple[int, str]:
        workdir_real = workdir.resolve(strict=True)
        try:
            workdir_real.relative_to(self._private_root())
        except (OSError, ValueError) as exc:
            raise VideoExportError(
                "FFmpeg working directory is outside private DATA_DIR scratch."
            ) from exc
        if not workdir_real.is_dir():
            raise VideoExportError("FFmpeg working directory is not a directory.")
        log_path = workdir_real / f"{label}.log"
        if log_path.exists() or log_path.is_symlink():
            raise VideoExportError("FFmpeg private log path already exists.")
        if stdout_path is not None:
            if stdout_path.exists() or stdout_path.is_symlink():
                raise VideoExportError("FFprobe output path already exists.")
            try:
                stdout_path.resolve(strict=False).relative_to(workdir_real)
            except (OSError, ValueError) as exc:
                raise VideoExportError(
                    "FFprobe output escaped its private working directory."
                ) from exc
        if type(max_file_bytes) is not int or not 1 <= max_file_bytes <= MAX_EXPORT_MP4_BYTES:
            raise VideoExportError("FFmpeg process file-size limit is out of bounds.")
        helper = Path(__file__).with_name("_resource_exec.py")
        if helper.is_symlink() or not helper.is_file() or not sys.executable:
            raise VideoExportError("Could not locate the guarded subprocess launcher.")
        guarded_command = [
            sys.executable,
            "-I",
            str(helper.resolve(strict=True)),
            str(max_file_bytes),
            "--",
            *command,
        ]
        try:
            with log_path.open("xb") as log_file:
                stdout_file = None
                try:
                    if stdout_path is None:
                        process = subprocess.Popen(
                            guarded_command,
                            cwd=workdir_real,
                            env=self._child_environment(workdir_real),
                            stdin=subprocess.DEVNULL,
                            stdout=log_file,
                            stderr=subprocess.STDOUT,
                            shell=False,
                            close_fds=True,
                            start_new_session=True,
                        )
                    else:
                        stdout_file = stdout_path.open("xb")
                        process = subprocess.Popen(
                            guarded_command,
                            cwd=workdir_real,
                            env=self._child_environment(workdir_real),
                            stdin=subprocess.DEVNULL,
                            stdout=stdout_file,
                            stderr=log_file,
                            shell=False,
                            close_fds=True,
                            start_new_session=True,
                        )
                    return_code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired as exc:
                    _terminate_group(process)
                    raise VideoExportError(
                        f"FFmpeg/ffprobe exceeded its {timeout:g}-second time limit; output is not accepted."
                    ) from exc
                finally:
                    if stdout_file is not None:
                        stdout_file.close()
        except VideoExportError:
            raise
        except FileNotFoundError as exc:
            raise VideoExportError("FFmpeg/ffprobe executable disappeared before launch.") from exc
        except PermissionError as exc:
            raise VideoExportError(
                "Selected FFmpeg/ffprobe executable could not be launched."
            ) from exc
        except OSError as exc:
            raise VideoExportError(
                f"Could not start guarded FFmpeg/ffprobe process: {exc}"
            ) from exc
        tail = self._tail(log_path)
        if return_code != 0:
            detail = tail.strip()
            raise VideoExportError(
                "FFmpeg/ffprobe returned a non-zero exit code. "
                + (
                    f"Bounded log tail: {detail[-1000:]}"
                    if detail
                    else f"Exit code: {return_code}."
                )
            )
        return return_code, tail

    @staticmethod
    def _read_log(path: Path, *, maximum_bytes: int = MAX_PROCESS_LOG_BYTES) -> str:
        try:
            size = path.stat().st_size
            if size > maximum_bytes:
                raise VideoExportError("FFmpeg preflight output exceeded the configured log cap.")
            return path.read_text(encoding="utf-8", errors="replace")
        except VideoExportError:
            raise
        except OSError as exc:
            raise VideoExportError("Could not read FFmpeg preflight output.") from exc

    def preflight(self, workdir: Path) -> FFmpegToolInfo:
        """Check tool versions/AAC and discover supported video encoders without media inputs."""
        ffmpeg, ffprobe = self._executables()
        for executable, label, expected_prefix in (
            (ffmpeg, "ffmpeg-version", "ffmpeg version "),
            (ffprobe, "ffprobe-version", "ffprobe version "),
        ):
            code, _ = self._launch(
                [executable, "-version"],
                workdir=workdir,
                label=label,
                timeout=MAX_FFMPEG_PREFLIGHT_TIMEOUT_SECONDS,
            )
            text = self._read_log(workdir / f"{label}.log", maximum_bytes=MAX_PROCESS_LOG_BYTES)
            first_line = text.splitlines()[0] if text.splitlines() else ""
            if code != 0 or not first_line.startswith(expected_prefix):
                raise VideoExportError(
                    f"Selected {label.split('-')[0]} did not report a valid version."
                )
        code, _ = self._launch(
            [ffmpeg, "-hide_banner", "-encoders"],
            workdir=workdir,
            label="ffmpeg-encoders",
            timeout=MAX_FFMPEG_PREFLIGHT_TIMEOUT_SECONDS,
        )
        encoders = self._read_log(
            workdir / "ffmpeg-encoders.log", maximum_bytes=MAX_PROCESS_LOG_BYTES
        )
        if code != 0:
            raise VideoExportError(
                "Could not list FFmpeg encoders; inspect the bounded preflight log."
            )
        encoder_names = set(_ENCODER_ROW_PATTERN.findall(encoders))
        if "aac" not in encoder_names:
            raise VideoExportError(
                "This FFmpeg build is missing the required AAC audio encoder. "
                "Install a build that exposes the native AAC encoder."
            )
        available_video = [
            encoder for encoder in SUPPORTED_VIDEO_ENCODERS if encoder in encoder_names
        ]
        ffmpeg_line = self._read_log(workdir / "ffmpeg-version.log").splitlines()[0].strip()
        ffprobe_line = self._read_log(workdir / "ffprobe-version.log").splitlines()[0].strip()
        return FFmpegToolInfo(
            ffmpeg_version=ffmpeg_line[:200],
            ffprobe_version=ffprobe_line[:200],
            available_video_encoders=available_video,
        )

    def encode(
        self,
        workdir: Path,
        *,
        frame_count: int,
        fps: Literal[12, 24],
        resolution: str,
        duration_seconds: float,
        music_gain: float,
        has_music: bool,
        video_codec: VideoCodec = "libx264",
    ) -> Path:
        """Encode one verified image sequence and matching dialogue/music to a fixed MP4."""
        ffmpeg, _ = self._executables()
        if video_codec not in SUPPORTED_VIDEO_ENCODERS:
            raise VideoExportError(f"Unsupported requested video encoder: {video_codec!r}.")
        if (
            type(frame_count) is not int
            or not 1 <= frame_count <= MAX_EXPORT_FRAMES
            or fps not in (12, 24)
            or resolution not in _SAFE_RESOLUTIONS
            or not math.isfinite(duration_seconds)
            or abs(duration_seconds - frame_count / fps) > 1e-6
            or not MIN_MUSIC_GAIN <= music_gain <= MAX_MUSIC_GAIN
            or video_codec not in SUPPORTED_VIDEO_ENCODERS
        ):
            raise VideoExportError("FFmpeg request exceeded the bounded export settings.")
        workdir = workdir.resolve(strict=True)
        width, height = (int(part) for part in resolution.split("x"))
        for index in (1, frame_count):
            frame = workdir / f"frame_{index:06d}.png"
            if frame.is_symlink() or not frame.is_file():
                raise VideoExportError("FFmpeg image sequence is missing a verified frame.")
        dialogue = workdir / "dialogue.wav"
        if dialogue.is_symlink() or not dialogue.is_file():
            raise VideoExportError("FFmpeg export is missing its staged dialogue WAV.")
        music = workdir / "music.wav"
        if has_music and (music.is_symlink() or not music.is_file()):
            raise VideoExportError("FFmpeg export is missing its staged music WAV.")
        if not has_music and music.exists():
            raise VideoExportError("FFmpeg export received unexpected music input.")
        output = workdir / "encoded.mp4"
        if output.exists() or output.is_symlink():
            raise VideoExportError("FFmpeg output path already exists.")

        command = [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-threads",
            "2",
            "-filter_threads",
            "2",
            "-filter_complex_threads",
            "2",
            "-framerate",
            str(fps),
            "-start_number",
            "1",
            "-protocol_whitelist",
            "file",
            "-i",
            "frame_%06d.png",
            "-protocol_whitelist",
            "file",
            "-i",
            "dialogue.wav",
        ]
        duration_text = f"{duration_seconds:.6f}"
        if has_music:
            command.extend(
                [
                    "-stream_loop",
                    "-1",
                    "-protocol_whitelist",
                    "file",
                    "-i",
                    "music.wav",
                    "-filter_complex",
                    (
                        f"[1:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                        f"atrim=duration={duration_text},asetpts=PTS-STARTPTS[voice];"
                        f"[2:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                        f"volume={music_gain:.6f},atrim=duration={duration_text},"
                        "asetpts=PTS-STARTPTS[music];"
                        "[voice][music]amix=inputs=2:duration=first:dropout_transition=0:"
                        "normalize=0,alimiter=limit=0.95,"
                        f"atrim=duration={duration_text},asetpts=PTS-STARTPTS[aout]"
                    ),
                    "-map",
                    "0:v:0",
                    "-map",
                    "[aout]",
                ]
            )
        else:
            command.extend(
                [
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-af",
                    "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo",
                ]
            )
        command.extend(
            [
                "-frames:v",
                str(frame_count),
                "-t",
                duration_text,
                "-r",
                str(fps),
                "-c:v",
                video_codec,
                *_VIDEO_ENCODER_OPTIONS[video_codec],
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-movflags",
                "+faststart",
                "-fs",
                str(MAX_EXPORT_MP4_BYTES),
                "-f",
                "mp4",
                "encoded.mp4",
            ]
        )
        self._launch(
            command,
            workdir=workdir,
            label="ffmpeg-encode",
            timeout=self.timeout_seconds,
            max_file_bytes=MAX_EXPORT_MP4_BYTES,
        )
        if output.is_symlink() or not output.is_file():
            raise VideoExportError("FFmpeg did not create its bounded MP4 output.")
        if not 32 <= output.stat().st_size <= MAX_EXPORT_MP4_BYTES:
            raise VideoExportError("FFmpeg MP4 output is empty or exceeds the configured cap.")
        return output

    def probe(self, workdir: Path, output_path: Path) -> MP4ProbeInfo:
        """Run ffprobe on the just-generated MP4 and return a strict metadata subset."""
        _, ffprobe = self._executables()
        workdir = workdir.resolve(strict=True)
        output_path = output_path.resolve(strict=True)
        try:
            output_path.relative_to(workdir)
        except ValueError as exc:
            raise VideoExportError(
                "ffprobe only accepts the MP4 staged in its private work directory."
            ) from exc
        if output_path.is_symlink() or not output_path.is_file():
            raise VideoExportError("ffprobe input must be a regular generated MP4.")
        json_path = workdir / "ffprobe.json"
        command = [
            ffprobe,
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-show_entries",
            "format=format_name,duration,size:stream=codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,sample_rate,channels,nb_frames",
            "-of",
            "json",
            str(output_path),
        ]
        self._launch(
            command,
            workdir=workdir,
            label="ffprobe-output",
            timeout=MAX_FFMPEG_PREFLIGHT_TIMEOUT_SECONDS,
            stdout_path=json_path,
            max_file_bytes=MAX_FFPROBE_JSON_BYTES,
        )
        return parse_ffprobe_json(
            _read_bounded_bytes(
                json_path, maximum_bytes=MAX_FFPROBE_JSON_BYTES, label="ffprobe output"
            )
        )


class VideoExportService:
    """Create and render a one-shot MP4 from one completed Phase 7 scene job."""

    def __init__(
        self,
        projects: ProjectStore,
        speech_jobs: SpeechJobService,
        scene_renders: SceneRenderService,
        *,
        runner_factory: type[FFmpegRunner] | Any = FFmpegRunner,
    ) -> None:
        self.projects = projects
        self.speech_jobs = speech_jobs
        self.scene_renders = scene_renders
        self.settings = projects.settings
        self.store = VideoExportStore(projects)
        self.runner_factory = runner_factory

    def _safe_cache_dir(self) -> Path:
        cache = self.settings.cache_dir
        if cache.is_symlink():
            raise VideoExportError("FFmpeg scratch storage must not be a symbolic link.")
        try:
            root = self.settings.data_dir.resolve(strict=True)
            cache_real = cache.resolve(strict=True)
            cache_real.relative_to(root)
            if not cache_real.is_dir():
                raise VideoExportError("FFmpeg scratch storage must be a directory.")
            return cache_real
        except VideoExportError:
            raise
        except (OSError, ValueError) as exc:
            raise VideoExportError(
                "Could not verify FFmpeg scratch storage under DATA_DIR."
            ) from exc

    @staticmethod
    def _clean_music_name(value: str) -> str:
        if not isinstance(value, str) or len(value) > 1000:
            raise VideoExportError("Music filename is invalid.")
        name = value.replace("\\", "/").split("/")[-1].strip()
        if not name or len(name) > 160 or any(ord(char) < 32 for char in name):
            raise VideoExportError("Music filename is invalid.")
        if Path(name).suffix.lower() != ".wav":
            raise VideoExportError("Optional background music must be uploaded as a PCM .wav file.")
        return name

    def create(
        self,
        project_id: UUID | str,
        render_job_id: UUID | str,
        *,
        options: VideoExportOptions,
        music_filename: str | None = None,
        music_wav_bytes: bytes | None = None,
        rights_acknowledged: bool = False,
    ) -> VideoExportJob:
        if not rights_acknowledged:
            raise VideoExportError(
                "Confirm input rights, use only trusted media, and review the unresolved speech-output rights notice before queueing export."
            )
        try:
            project_uuid = UUID(str(project_id))
            render_uuid = UUID(str(render_job_id))
            options = (
                options
                if isinstance(options, VideoExportOptions)
                else VideoExportOptions.model_validate(options)
            )
        except (ValueError, TypeError, AttributeError, ValidationError) as exc:
            raise VideoExportError("Invalid project, render job, or export options.") from exc
        self.projects.load(project_uuid)
        try:
            render_job = self.scene_renders.get(project_uuid, render_uuid)
            render_plan = self.scene_renders.store.load_plan(project_uuid, render_uuid)
            verified_audio = self.speech_jobs.get_verified_completed_audio(
                project_uuid, render_plan.speech_job_id, render_plan.unit_id
            )
        except (RenderJobError, SpeechJobError) as exc:
            raise VideoExportError(
                f"Export needs a valid completed render and speech clip: {exc}"
            ) from exc
        if (
            render_job.status != "completed"
            or render_job.completed_chunks != render_job.total_chunks
        ):
            raise VideoExportError(
                "Export requires every image chunk of the selected render job to be verified."
            )
        if (
            render_plan.project_id != project_uuid
            or render_plan.render_job_id != render_uuid
            or render_plan.speech_job_id != verified_audio.checkpoint.job_id
            or render_plan.unit_id != verified_audio.unit.unit_id
            or render_plan.source_audio_sha256 != verified_audio.checkpoint.artifact_sha256
            or abs(
                render_plan.source_audio_duration_seconds
                - verified_audio.checkpoint.duration_seconds
            )
            > 0.04
        ):
            raise VideoExportError(
                "Render plan does not match the selected verified dialogue clip."
            )
        frames = self.scene_renders.list_verified_frames(project_uuid, render_uuid)
        if len(frames) != render_plan.frame_count:
            raise VideoExportError(
                "Render job does not have every expected hash-verified PNG frame."
            )

        music_bytes: bytes | None = None
        music_metadata: tuple[int, int, int, float] | None = None
        clean_name: str | None = None
        if music_wav_bytes is None and music_filename is not None:
            raise VideoExportError("Music filename was provided without a WAV file.")
        if music_wav_bytes is not None:
            if not isinstance(music_wav_bytes, (bytes, bytearray, memoryview)):
                raise VideoExportError("Music upload did not contain a valid byte payload.")
            if len(music_wav_bytes) > MAX_EXPORT_MUSIC_BYTES:
                raise VideoExportError("Optional background music exceeds the 50 MiB upload limit.")
            music_bytes = bytes(music_wav_bytes)
            clean_name = self._clean_music_name(music_filename or "")
            music_metadata = _wav_metadata(
                music_bytes,
                label="Optional background music",
                maximum_bytes=MAX_EXPORT_MUSIC_BYTES,
                maximum_duration=MAX_EXPORT_MUSIC_SECONDS,
            )
        elif music_filename is not None:
            raise VideoExportError("Music filename was provided without a WAV file.")

        export_id = uuid4()
        resolution = render_plan.options.resolution
        plan = VideoExportPlan(
            export_id=export_id,
            project_id=project_uuid,
            render_job_id=render_uuid,
            render_plan_sha256=render_job.plan_sha256,
            speech_job_id=render_plan.speech_job_id,
            unit_id=render_plan.unit_id,
            source_audio_sha256=verified_audio.checkpoint.artifact_sha256 or "",
            source_audio_duration_seconds=verified_audio.checkpoint.duration_seconds or 0,
            frame_count=render_plan.frame_count,
            rendered_duration_seconds=render_plan.rendered_duration_seconds,
            fps=render_plan.options.fps,
            resolution=resolution,
            music_sha256=_sha256_bytes(music_bytes) if music_bytes is not None else None,
            music_byte_size=len(music_bytes) if music_bytes is not None else None,
            music_duration_seconds=music_metadata[3] if music_metadata else None,
            music_sample_rate=music_metadata[0] if music_metadata else None,
            music_channels=music_metadata[1] if music_metadata else None,
            music_source_name=clean_name,
            options=options,
        )
        encoded = (plan.model_dump_json(indent=2) + "\n").encode("utf-8")
        job = VideoExportJob(
            id=export_id,
            project_id=project_uuid,
            plan_sha256=_sha256_bytes(encoded),
        )
        return self.store.create(job, plan, music_bytes)

    def get(self, project_id: UUID | str, export_id: UUID | str) -> VideoExportJob:
        job = self.store.load(project_id, export_id)
        self.store.load_plan(project_id, export_id)
        if job.status == "completed":
            try:
                self.get_verified_output(project_id, export_id)
            except VideoExportError:
                return job.model_copy(
                    update={
                        "status": "interrupted",
                        "stage": "saved MP4 failed integrity validation; rerun export",
                        "error": "The final MP4 is missing or no longer matches its saved hash.",
                        "output_sha256": None,
                        "output_byte_size": None,
                        "output_duration_seconds": None,
                    }
                )
        return job

    def list(self, project_id: UUID | str) -> list[VideoExportJob]:
        return self.store.list(project_id)

    def _verify_probe(
        self, probe: MP4ProbeInfo, plan: VideoExportPlan, path: Path, video_codec: VideoCodec
    ) -> None:
        width, height = (int(part) for part in plan.resolution.split("x"))
        if "mp4" not in {name.strip() for name in probe.format_name.split(",")}:
            raise VideoExportError("ffprobe did not identify an MP4 container.")
        expected_video_codec = _PROBE_CODEC_NAMES[video_codec]
        if probe.video_codec != expected_video_codec or probe.audio_codec != "aac":
            raise VideoExportError(
                f"Export must contain {expected_video_codec} video and AAC audio streams "
                f"for the selected {video_codec} encoder."
            )
        if (probe.width, probe.height) != (width, height):
            raise VideoExportError("Final MP4 dimensions do not match the immutable render plan.")
        if abs(probe.frame_rate - plan.fps) > 0.01:
            raise VideoExportError("Final MP4 frame rate does not match the render plan.")
        if probe.frame_count is not None and probe.frame_count != plan.frame_count:
            raise VideoExportError("Final MP4 frame count does not match the render plan.")
        tolerance = max(0.15, 1.0 / plan.fps)
        if abs(probe.duration_seconds - plan.rendered_duration_seconds) > tolerance:
            raise VideoExportError(
                "Final MP4 duration does not match its bounded render/audio plan."
            )
        if probe.sample_rate != 48000 or probe.channels != 2:
            raise VideoExportError("Final AAC audio must be 48 kHz stereo.")
        if probe.size_bytes != path.stat().st_size:
            raise VideoExportError("ffprobe MP4 size does not match the generated file.")

    def _validated_plan_inputs(
        self,
        project_uuid: UUID,
        job: VideoExportJob,
        plan: VideoExportPlan,
        workdir: Path,
    ) -> tuple[Path, int]:
        try:
            current_render_job = self.scene_renders.get(project_uuid, plan.render_job_id)
            current_render_plan = self.scene_renders.store.load_plan(
                project_uuid, plan.render_job_id
            )
            verified_audio = self.speech_jobs.get_verified_completed_audio(
                project_uuid, plan.speech_job_id, plan.unit_id
            )
        except (RenderJobError, SpeechJobError) as exc:
            raise VideoExportError(f"A source artifact is no longer valid: {exc}") from exc
        if (
            current_render_job.status != "completed"
            or current_render_job.plan_sha256 != plan.render_plan_sha256
            or current_render_plan.speech_job_id != plan.speech_job_id
            or current_render_plan.unit_id != plan.unit_id
            or current_render_plan.source_audio_sha256 != plan.source_audio_sha256
            or current_render_plan.frame_count != plan.frame_count
            or current_render_plan.options.fps != plan.fps
            or current_render_plan.options.resolution != plan.resolution
            or verified_audio.checkpoint.artifact_sha256 != plan.source_audio_sha256
            or abs(verified_audio.checkpoint.duration_seconds - plan.source_audio_duration_seconds)
            > 0.04
        ):
            raise VideoExportError(
                "Source render/audio inputs changed after the export was queued."
            )
        source_audio_duration = verified_audio.checkpoint.duration_seconds or 0
        audio_path = workdir / "dialogue.wav"
        _safe_copy_hash(
            verified_audio.path,
            audio_path,
            maximum_bytes=MAX_EXPORT_MUSIC_BYTES,
            expected_sha256=plan.source_audio_sha256,
        )
        try:
            sample_rate, channels, frame_count, actual_duration = _wav_metadata(
                audio_path.read_bytes(),
                label="Verified dialogue clip",
                maximum_bytes=MAX_EXPORT_MUSIC_BYTES,
                maximum_duration=120.0,
            )
        except OSError as exc:
            raise VideoExportError("Could not read the staged dialogue WAV.") from exc
        if (
            frame_count <= 0
            or abs(actual_duration - source_audio_duration) > 0.04
            or actual_duration + 1e-9 < plan.rendered_duration_seconds
        ):
            raise VideoExportError(
                "Dialogue WAV duration no longer matches the verified render plan."
            )
        del sample_rate, channels

        if plan.music_sha256 is not None:
            music_path = self.store.job_directory(project_uuid, job.id) / "music.wav"
            if music_path.is_symlink() or not music_path.is_file():
                raise VideoExportError("Saved optional music WAV is missing.")
            staged_music = workdir / "music.wav"
            music_size, _ = _safe_copy_hash(
                music_path,
                staged_music,
                maximum_bytes=MAX_EXPORT_MUSIC_BYTES,
                expected_sha256=plan.music_sha256,
            )
            if music_size != plan.music_byte_size:
                raise VideoExportError(
                    "Saved optional music WAV size differs from the immutable plan."
                )
            try:
                rate, channels, _, duration = _wav_metadata(
                    staged_music.read_bytes(),
                    label="Saved optional music",
                    maximum_bytes=MAX_EXPORT_MUSIC_BYTES,
                    maximum_duration=MAX_EXPORT_MUSIC_SECONDS,
                )
            except OSError as exc:
                raise VideoExportError("Could not read the staged optional music WAV.") from exc
            if (
                rate != plan.music_sample_rate
                or channels != plan.music_channels
                or abs(duration - (plan.music_duration_seconds or 0)) > 1e-6
            ):
                raise VideoExportError(
                    "Saved optional music metadata differs from the immutable plan."
                )

        verified_frames = self.scene_renders.list_verified_frames(project_uuid, plan.render_job_id)
        if len(verified_frames) != plan.frame_count:
            raise VideoExportError("Source render no longer contains every verified frame.")
        checkpoint_hashes: dict[int, tuple[int, str]] = {}
        for index in range(current_render_job.total_chunks):
            checkpoint = self.scene_renders.store.load_checkpoint(
                project_uuid, plan.render_job_id, index
            )
            if checkpoint is None:
                raise VideoExportError("A verified PNG chunk checkpoint is missing.")
            for artifact in checkpoint.frames:
                if artifact.frame_number in checkpoint_hashes:
                    raise VideoExportError("Render job contains a duplicate frame checkpoint.")
                checkpoint_hashes[artifact.frame_number] = (artifact.byte_size, artifact.sha256)
        total_bytes = 0
        for frame_number, frame_path in enumerate(verified_frames, start=1):
            expected = checkpoint_hashes.get(frame_number)
            if expected is None:
                raise VideoExportError("Render job checkpoint frame order is incomplete.")
            frame_bytes, _ = _safe_copy_hash(
                frame_path,
                workdir / f"frame_{frame_number:06d}.png",
                maximum_bytes=MAX_EXPORT_FRAME_INPUT_BYTES,
                expected_sha256=expected[1],
            )
            if frame_bytes != expected[0]:
                raise VideoExportError(
                    "Staged PNG size changed after render checkpoint verification."
                )
            total_bytes += frame_bytes
            if total_bytes > MAX_EXPORT_FRAME_INPUT_BYTES:
                raise VideoExportError(
                    "Total checkpointed PNG input exceeds the Phase 8 export cap."
                )
        return audio_path, total_bytes

    def _commit_output(
        self, source: Path, project_uuid: UUID, export_id: UUID, expected_sha256: str
    ) -> tuple[Path, int]:
        destination = self.store.output_path(project_uuid, export_id)
        job_dir = destination.parent
        if destination.exists():
            if destination.is_symlink():
                raise VideoExportError("Refusing to replace a symbolic-link MP4 output.")
            destination.unlink()
        temporary = job_dir / f".final-{uuid4().hex}.tmp"
        size = 0
        digest = hashlib.sha256()
        try:
            if source.is_symlink() or not source.is_file():
                raise VideoExportError("Validated FFmpeg output disappeared before commit.")
            with source.open("rb") as input_file, temporary.open("xb") as output_file:
                while True:
                    chunk = input_file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_EXPORT_MP4_BYTES:
                        raise VideoExportError("Final MP4 exceeds the configured output size cap.")
                    digest.update(chunk)
                    output_file.write(chunk)
                output_file.flush()
                os.fsync(output_file.fileno())
            sha256 = digest.hexdigest()
            if sha256 != expected_sha256:
                raise VideoExportError("Final MP4 changed while it was being committed.")
            os.replace(temporary, destination)
            return destination, size
        except VideoExportError:
            raise
        except OSError as exc:
            raise VideoExportError("Could not atomically save the verified final MP4.") from exc
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove temporary MP4 file %s", temporary)

    def get_verified_output(self, project_id: UUID | str, export_id: UUID | str) -> Path:
        job = self.store.load(project_id, export_id)
        plan = self.store.load_plan(project_id, export_id)
        if job.status != "completed" or not job.output_sha256 or job.output_byte_size is None:
            raise VideoExportError("This video-export job has no completed MP4 output.")
        path = self.store.output_path(project_id, export_id)
        try:
            size = path.stat().st_size
            if (
                size != job.output_byte_size
                or size > MAX_EXPORT_MP4_BYTES
                or _sha256_file(path) != job.output_sha256
            ):
                raise VideoExportError("Final MP4 no longer matches its saved hash and size.")
            validate_mp4_container(path)
        except OSError as exc:
            raise VideoExportError("Final MP4 is missing or unreadable.") from exc
        if abs((job.output_duration_seconds or 0) - plan.rendered_duration_seconds) > max(
            0.15, 1.0 / plan.fps
        ):
            raise VideoExportError("Saved MP4 duration metadata no longer matches the plan.")
        return path

    def recover_interrupted(self, project_id: UUID | str | None = None) -> list[VideoExportJob]:
        recovered: list[VideoExportJob] = []
        with self.store.writer_lock():
            project_ids = (
                [UUID(str(project_id))]
                if project_id is not None
                else [project.id for project in self.projects.list_projects()]
            )
            for project_uuid in project_ids:
                for job in self.store.list(project_uuid):
                    if job.status == "running":
                        interrupted = job.model_copy(
                            update={
                                "status": "interrupted",
                                "stage": "previous FFmpeg process stopped before a verified MP4 commit",
                                "error": "The previous notebook/runtime stopped during export.",
                                "output_sha256": None,
                                "output_byte_size": None,
                                "output_duration_seconds": None,
                            }
                        )
                        recovered.append(self.store.save(interrupted))
        return recovered

    def run(
        self,
        project_id: UUID | str,
        export_id: UUID | str,
        *,
        ffmpeg_executable: str = "ffmpeg",
        ffprobe_executable: str | None = None,
        trusted_tools_acknowledged: bool = False,
    ) -> VideoExportOutcome:
        if not trusted_tools_acknowledged:
            raise VideoExportError(
                "Confirm that you trust the staged media and selected FFmpeg/ffprobe executables."
            )
        try:
            project_uuid = UUID(str(project_id))
            export_uuid = UUID(str(export_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise VideoExportError("Invalid project or export job ID.") from exc

        with self.store.writer_lock():
            job = self.store.load(project_uuid, export_uuid)
            plan = self.store.load_plan(project_uuid, export_uuid)
            if job.plan_sha256 != _sha256_file(
                self.store.job_directory(project_uuid, export_uuid) / "plan.json",
                maximum_bytes=MAX_EXPORT_JSON_BYTES,
            ):
                raise VideoExportError("Export plan hash no longer matches its progress record.")
            if job.status == "completed":
                try:
                    path = self.get_verified_output(project_uuid, export_uuid)
                    if job.output_duration_seconds is None:
                        raise VideoExportError("Completed MP4 is missing saved duration metadata.")
                    return VideoExportOutcome(
                        job=job,
                        path=path,
                        probe=MP4ProbeInfo(
                            format_name="mp4",
                            duration_seconds=job.output_duration_seconds,
                            size_bytes=job.output_byte_size or 1,
                            video_codec=_PROBE_CODEC_NAMES[job.video_codec or "libx264"],
                            width=int(plan.resolution.split("x")[0]),
                            height=int(plan.resolution.split("x")[1]),
                            frame_rate=float(plan.fps),
                            frame_count=plan.frame_count,
                            audio_codec="aac",
                            sample_rate=48000,
                            channels=2,
                        ),
                    )
                except VideoExportError:
                    self.store.remove_output(project_uuid, export_uuid)
                    job = job.model_copy(
                        update={
                            "status": "interrupted",
                            "stage": "verified MP4 was missing or corrupted; export can be retried",
                            "error": "Saved output failed integrity verification.",
                            "output_sha256": None,
                            "output_byte_size": None,
                            "output_duration_seconds": None,
                        }
                    )
                    job = self.store.save(job)
            if job.status == "running":
                job = job.model_copy(
                    update={
                        "status": "interrupted",
                        "stage": "recovering stale FFmpeg state",
                        "error": "The previous FFmpeg process did not complete.",
                    }
                )
                job = self.store.save(job)

            cache_root = self._safe_cache_dir()
            runner = self.runner_factory(
                cache_root,
                ffmpeg_executable=ffmpeg_executable,
                ffprobe_executable=ffprobe_executable,
                timeout_seconds=MAX_FFMPEG_TIMEOUT_SECONDS,
            )
            try:
                with tempfile.TemporaryDirectory(
                    prefix=".ffmpeg-export-", dir=cache_root
                ) as temporary:
                    workdir = Path(temporary)
                    tool_info = runner.preflight(workdir)
                    if job.ffmpeg_version is not None and (
                        tool_info.ffmpeg_version != job.ffmpeg_version
                        or tool_info.ffprobe_version != job.ffprobe_version
                    ):
                        raise VideoExportError(
                            "Selected FFmpeg/ffprobe versions differ from the export snapshot; "
                            "resume with the original pair."
                        )
                    video_codec = resolve_video_codec(
                        plan.options.video_codec, tool_info.available_video_encoders
                    )
                    if job.video_codec is not None and job.video_codec != video_codec:
                        raise VideoExportError(
                            "Selected FFmpeg build resolves to a different video encoder than this "
                            f"export snapshot ({video_codec} != {job.video_codec}); use the original build."
                        )
                    job = job.model_copy(
                        update={
                            "status": "running",
                            "stage": (
                                f"FFmpeg preflight passed; selected {video_codec}; staging verified inputs"
                            ),
                            "ffmpeg_version": tool_info.ffmpeg_version,
                            "ffprobe_version": tool_info.ffprobe_version,
                            "video_codec": video_codec,
                            "error": None,
                            "output_sha256": None,
                            "output_byte_size": None,
                            "output_duration_seconds": None,
                        }
                    )
                    job = self.store.save(job)
                    with self.scene_renders.store.writer_lock():
                        _, staged_png_bytes = self._validated_plan_inputs(
                            project_uuid, job, plan, workdir
                        )
                    if staged_png_bytes > MAX_EXPORT_FRAME_INPUT_BYTES:
                        raise VideoExportError(
                            "Staged PNG inputs exceed the Phase 8 output budget."
                        )
                    encoded_path = runner.encode(
                        workdir,
                        frame_count=plan.frame_count,
                        fps=plan.fps,
                        resolution=plan.resolution,
                        duration_seconds=plan.rendered_duration_seconds,
                        music_gain=plan.options.music_gain,
                        has_music=plan.music_sha256 is not None,
                        video_codec=video_codec,
                    )
                    validate_mp4_container(encoded_path)
                    probe = runner.probe(workdir, encoded_path)
                    self._verify_probe(probe, plan, encoded_path, video_codec)
                    output_sha = _sha256_file(encoded_path)
                    output_path, output_size = self._commit_output(
                        encoded_path, project_uuid, export_uuid, output_sha
                    )
                    updated = job.model_copy(
                        update={
                            "status": "completed",
                            "stage": (
                                f"MP4 container, {video_codec} video/AAC streams, duration and hash verified"
                            ),
                            "output_sha256": output_sha,
                            "output_byte_size": output_size,
                            "output_duration_seconds": probe.duration_seconds,
                            "error": None,
                        }
                    )
                    updated = self.store.save(updated)
                    return VideoExportOutcome(updated, output_path, probe)
            except VideoExportError as exc:
                try:
                    failed = job.model_copy(
                        update={
                            "status": "failed",
                            "stage": "MP4 export failed before a verified output was committed",
                            "output_sha256": None,
                            "output_byte_size": None,
                            "output_duration_seconds": None,
                            "error": str(exc)[:1000],
                        }
                    )
                    self.store.save(failed)
                except Exception:
                    logger.exception("Could not save failed export state for %s", export_uuid)
                raise
            except Exception as exc:
                error = f"Video export stopped unexpectedly ({type(exc).__name__})."
                try:
                    failed = job.model_copy(
                        update={
                            "status": "failed",
                            "stage": "MP4 export failed before a verified output was committed",
                            "output_sha256": None,
                            "output_byte_size": None,
                            "output_duration_seconds": None,
                            "error": error,
                        }
                    )
                    self.store.save(failed)
                except Exception:
                    logger.exception("Could not save failed export state for %s", export_uuid)
                raise VideoExportError(error) from exc


__all__ = [
    "FFmpegRunner",
    "SUPPORTED_VIDEO_ENCODERS",
    "VIDEO_CODEC_FALLBACKS",
    "VideoCodec",
    "FFmpegToolInfo",
    "MP4ProbeInfo",
    "VideoExportBusyError",
    "VideoExportError",
    "VideoExportJob",
    "VideoExportOptions",
    "VideoExportOutcome",
    "VideoExportPlan",
    "VideoExportService",
    "VideoExportStore",
    "parse_ffprobe_json",
    "resolve_video_codec",
    "validate_mp4_container",
]
