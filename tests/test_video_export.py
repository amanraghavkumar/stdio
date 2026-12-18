from __future__ import annotations

import hashlib
import json
import struct
import wave
import zlib
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest

from studio_core.characters import CharacterStore
from studio_core.config import Settings
from studio_core.models import VoiceProfile
from studio_core.render_jobs import (
    BlenderPreflightResult,
    BlenderWorkerResult,
    RenderOptions,
    SceneRenderService,
)
from studio_core.scripts import ScriptService
from studio_core.speech_jobs import SpeechJobService
from studio_core.storage import ProjectStore
from studio_core.tts import TTSService
from studio_core.video_export import (
    FFmpegToolInfo,
    MP4ProbeInfo,
    VideoExportError,
    VideoExportJob,
    VideoExportOptions,
    VideoExportService,
    parse_ffprobe_json,
    validate_mp4_container,
)


def _tiny_glb() -> bytes:
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [1, 0, 1],
            }
        ],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
        "buffers": [{"byteLength": 36}],
    }
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 4)
    binary = struct.pack("<9f", 0, 0, 0, 0, 0, 1, 1, 0, 0)
    json_part = struct.pack("<II", len(encoded), 0x4E4F534A) + encoded
    bin_part = struct.pack("<II", len(binary), 0x004E4942) + binary
    return (
        struct.pack("<4sII", b"glTF", 2, 12 + len(json_part) + len(bin_part)) + json_part + bin_part
    )


def _wav(seconds: float = 1.0, *, channels: int = 1, rate: int = 24000) -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(b"\0\0" * int(seconds * rate * channels))
    return output.getvalue()


def _png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    row = b"\x00" + b"\x30\x50\x70\xff" * width
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def _mp4_boxes() -> bytes:
    def box(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I4s", len(payload) + 8, kind) + payload

    ftyp = box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2")
    moov = box(b"moov", b"mock metadata")
    mdat = box(b"mdat", b"mock encoded packets")
    return ftyp + moov + mdat


class FakeBackend:
    engine_id = "mock-video-export"
    model_id = "tests/mock-video-export"
    model_revision = "mock-v1"
    cache_identity = "mock-video-export-runtime-v1"

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        return _wav()


class FakeBlenderRunner:
    def __init__(self, settings_root: Path, executable: str, timeout_seconds: float = 300):
        self.settings_root = settings_root
        self.executable = executable

    def preflight(self, device):
        return BlenderPreflightResult("5.3.0", "CPU")

    def version(self):
        return "5.3.0"

    def render_chunk(self, request, *, workdir):
        output = Path(request["output_dir"])
        width, height = request["resolution"]
        for frame in range(request["frame_start"], request["frame_end"] + 1):
            (output / f"frame_{frame:06d}.png").write_bytes(_png(width, height))
        return BlenderWorkerResult(
            mode="render",
            status="completed",
            blender_version="5.3.0",
            blender_version_tuple=(5, 3, 0),
            device_used="CPU",
            frame_start=request["frame_start"],
            frame_end=request["frame_end"],
            frames_rendered=request["frame_end"] - request["frame_start"] + 1,
        )


class FakeFFmpegRunner:
    calls: list[dict[str, object]] = []

    def __init__(
        self,
        settings_root: Path,
        *,
        ffmpeg_executable: str = "ffmpeg",
        ffprobe_executable: str | None = None,
        timeout_seconds: float = 300,
    ):
        self.settings_root = settings_root
        self.ffmpeg_executable = ffmpeg_executable
        self.ffprobe_executable = ffprobe_executable
        self.timeout_seconds = timeout_seconds

    def preflight(self, workdir: Path) -> FFmpegToolInfo:
        self.calls.append({"step": "preflight"})
        return FFmpegToolInfo(
            ffmpeg_version="ffmpeg version 7.1 mock",
            ffprobe_version="ffprobe version 7.1 mock",
            available_video_encoders=["libx264", "libvpx-vp9", "libsvtav1"],
        )

    def encode(
        self,
        workdir: Path,
        *,
        frame_count: int,
        fps: int,
        resolution: str,
        duration_seconds: float,
        music_gain: float,
        has_music: bool,
        video_codec: str = "libx264",
    ) -> Path:
        self.calls.append(
            {
                "step": "encode",
                "frame_count": frame_count,
                "fps": fps,
                "resolution": resolution,
                "duration_seconds": duration_seconds,
                "music_gain": music_gain,
                "has_music": has_music,
                "video_codec": video_codec,
            }
        )
        assert (workdir / "dialogue.wav").is_file()
        assert (workdir / "frame_000001.png").is_file()
        assert (workdir / f"frame_{frame_count:06d}.png").is_file()
        assert (workdir / "music.wav").is_file() is has_music
        expectation_path = workdir / "expectation.json"
        if expectation_path.is_file():
            expectation = json.loads(expectation_path.read_text())
            expectation["video_codec"] = video_codec
            expectation_path.write_text(json.dumps(expectation), encoding="utf-8")
        output = workdir / "encoded.mp4"
        output.write_bytes(_mp4_boxes())
        return output

    def probe(self, workdir: Path, output_path: Path) -> MP4ProbeInfo:
        self.calls.append({"step": "probe"})
        plan = json.loads((workdir / "expectation.json").read_text())
        return MP4ProbeInfo(
            format_name="mov,mp4,m4a,3gp,3g2,mj2",
            duration_seconds=plan["duration"],
            size_bytes=output_path.stat().st_size,
            video_codec={
                "libx264": "h264",
                "libvpx-vp9": "vp9",
                "libsvtav1": "av1",
            }.get(plan.get("video_codec", "libx264"), "h264"),
            width=plan["width"],
            height=plan["height"],
            frame_rate=plan["fps"],
            frame_count=plan["frame_count"],
            audio_codec="aac",
            sample_rate=48000,
            channels=2,
        )


class PlanAwareFakeFFmpegRunner(FakeFFmpegRunner):
    plan: dict[str, object] = {}

    def preflight(self, workdir: Path) -> FFmpegToolInfo:
        width, height = (int(part) for part in self.plan["resolution"].split("x"))
        (workdir / "expectation.json").write_text(
            json.dumps(
                {
                    "duration": self.plan["duration"],
                    "width": width,
                    "height": height,
                    "fps": self.plan["fps"],
                    "frame_count": self.plan["frame_count"],
                    "video_codec": self.plan.get("video_codec", "libx264"),
                }
            ),
            encoding="utf-8",
        )
        return super().preflight(workdir)


class ExportFixture:
    def __init__(self, root: Path):
        self.settings = Settings(root / "data")
        self.projects = ProjectStore(self.settings)
        self.characters = CharacterStore(self.settings, self.projects)
        self.project = self.projects.create("Video export prototype")
        self.character = self.characters.add_character(
            name="Hero", upload_name="hero.glb", content=_tiny_glb()
        )
        self.project = self.characters.attach(self.project.id, self.character.id)
        backend = FakeBackend()
        tts = TTSService(self.settings, self.characters, backend)
        tts.save_voice(
            self.character.id,
            VoiceProfile(
                engine=backend.engine_id,
                language="en-IN",
                description="Synthetic voice fixture.",
                speaker_name="Mock Hero",
                seed=7,
                settings={"temperature": 1.0},
                model_revision=backend.model_revision,
            ),
        )
        ScriptService(self.projects, self.characters).save(self.project.id, "Hero: hello export")
        self.speech = SpeechJobService(self.projects, self.characters, tts)
        self.speech_job = self.speech.create(self.project.id)
        assert self.speech.run(self.project.id, self.speech_job.id).status == "completed"
        self.scene = SceneRenderService(
            self.projects,
            self.characters,
            self.speech,
            runner_factory=FakeBlenderRunner,
        )
        render_job = self.scene.create(
            self.project.id,
            self.speech_job.id,
            "1:1",
            options=RenderOptions(
                duration_seconds=1,
                fps=12,
                resolution="480x270",
                samples=4,
                chunk_frames=12,
            ),
            trusted_asset_acknowledged=True,
        )
        assert (
            self.scene.run_next_chunk(
                self.project.id,
                render_job.id,
                executable="mock-blender",
                trusted_asset_acknowledged=True,
            ).job.status
            == "completed"
        )
        self.render_job = self.scene.store.load(self.project.id, render_job.id)
        self.service = VideoExportService(
            self.projects,
            self.speech,
            self.scene,
            runner_factory=PlanAwareFakeFFmpegRunner,
        )


def test_saved_completed_export_without_codec_loads_as_legacy_libx264() -> None:
    job = VideoExportJob(
        id=uuid4(),
        project_id=uuid4(),
        status="completed",
        stage="legacy completed H.264 export",
        plan_sha256="a" * 64,
        ffmpeg_version="ffmpeg version legacy",
        ffprobe_version="ffprobe version legacy",
        output_sha256="b" * 64,
        output_byte_size=128,
        output_duration_seconds=1.0,
    )
    assert job.video_codec == "libx264"


def test_video_export_queues_and_builds_hash_verified_mp4(tmp_path: Path) -> None:
    fixture = ExportFixture(tmp_path)
    PlanAwareFakeFFmpegRunner.calls = []
    PlanAwareFakeFFmpegRunner.plan = {
        "duration": 1.0,
        "fps": 12,
        "frame_count": 12,
        "resolution": "480x270",
    }
    job = fixture.service.create(
        fixture.project.id,
        fixture.render_job.id,
        options=VideoExportOptions(),
        rights_acknowledged=True,
    )
    outcome = fixture.service.run(
        fixture.project.id,
        job.id,
        ffmpeg_executable="mock-ffmpeg",
        trusted_tools_acknowledged=True,
    )
    assert outcome.job.status == "completed"
    assert outcome.probe.video_codec == "h264"
    assert outcome.probe.audio_codec == "aac"
    assert outcome.probe.frame_count == 12
    assert outcome.path.is_file()
    assert hashlib.sha256(outcome.path.read_bytes()).hexdigest() == outcome.job.output_sha256
    assert [call["step"] for call in PlanAwareFakeFFmpegRunner.calls] == [
        "preflight",
        "encode",
        "probe",
    ]
    assert fixture.service.get_verified_output(fixture.project.id, job.id) == outcome.path
    assert outcome.job.video_codec == "libx264"


def test_default_libx264_falls_back_to_runtime_detected_vp9(tmp_path: Path) -> None:
    class VP9OnlyRunner(PlanAwareFakeFFmpegRunner):
        def preflight(self, workdir: Path) -> FFmpegToolInfo:
            info = super().preflight(workdir)
            return info.model_copy(update={"available_video_encoders": ["libvpx-vp9"]})

    fixture = ExportFixture(tmp_path)
    VP9OnlyRunner.plan = {
        "duration": 1.0,
        "fps": 12,
        "frame_count": 12,
        "resolution": "480x270",
    }
    fixture.service.runner_factory = VP9OnlyRunner
    job = fixture.service.create(
        fixture.project.id,
        fixture.render_job.id,
        options=VideoExportOptions(),
        rights_acknowledged=True,
    )
    outcome = fixture.service.run(fixture.project.id, job.id, trusted_tools_acknowledged=True)
    assert outcome.job.status == "completed"
    assert outcome.job.video_codec == "libvpx-vp9"
    assert outcome.probe.video_codec == "vp9"


def test_requested_missing_codec_has_clear_error(tmp_path: Path) -> None:
    class X264OnlyRunner(PlanAwareFakeFFmpegRunner):
        def preflight(self, workdir: Path) -> FFmpegToolInfo:
            info = super().preflight(workdir)
            return info.model_copy(update={"available_video_encoders": ["libx264"]})

    fixture = ExportFixture(tmp_path)
    X264OnlyRunner.plan = {
        "duration": 1.0,
        "fps": 12,
        "frame_count": 12,
        "resolution": "480x270",
    }
    fixture.service.runner_factory = X264OnlyRunner
    job = fixture.service.create(
        fixture.project.id,
        fixture.render_job.id,
        options=VideoExportOptions(video_codec="libvpx-vp9"),
        rights_acknowledged=True,
    )
    with pytest.raises(
        VideoExportError, match="Requested FFmpeg video encoder 'libvpx-vp9' is unavailable"
    ):
        fixture.service.run(fixture.project.id, job.id, trusted_tools_acknowledged=True)
    saved = fixture.service.store.load(fixture.project.id, job.id)
    assert saved.status == "failed"
    assert saved.video_codec is None


def test_video_export_mixes_optional_bounded_pcm_wav_music(tmp_path: Path) -> None:
    fixture = ExportFixture(tmp_path)
    PlanAwareFakeFFmpegRunner.plan = {
        "duration": 1.0,
        "fps": 12,
        "frame_count": 12,
        "resolution": "480x270",
    }
    music = _wav(channels=2, rate=44100)
    job = fixture.service.create(
        fixture.project.id,
        fixture.render_job.id,
        options=VideoExportOptions(music_gain=0.08),
        music_filename="background.wav",
        music_wav_bytes=music,
        rights_acknowledged=True,
    )
    saved_plan = fixture.service.store.load_plan(fixture.project.id, job.id)
    assert saved_plan.music_sha256 == hashlib.sha256(music).hexdigest()
    assert saved_plan.music_source_name == "background.wav"
    outcome = fixture.service.run(
        fixture.project.id,
        job.id,
        trusted_tools_acknowledged=True,
    )
    assert outcome.job.status == "completed"
    assert PlanAwareFakeFFmpegRunner.calls[-2]["has_music"] is True
    assert PlanAwareFakeFFmpegRunner.calls[-2]["music_gain"] == pytest.approx(0.08)


def test_video_export_requires_rights_ack_and_rejects_non_wav_music(tmp_path: Path) -> None:
    fixture = ExportFixture(tmp_path)
    with pytest.raises(VideoExportError, match="Confirm input rights"):
        fixture.service.create(
            fixture.project.id,
            fixture.render_job.id,
            options=VideoExportOptions(),
        )
    with pytest.raises(VideoExportError, match="PCM .wav"):
        fixture.service.create(
            fixture.project.id,
            fixture.render_job.id,
            options=VideoExportOptions(),
            music_filename="track.mp3",
            music_wav_bytes=b"not a wave",
            rights_acknowledged=True,
        )
    with pytest.raises(VideoExportError, match="RIFF/WAVE"):
        fixture.service.create(
            fixture.project.id,
            fixture.render_job.id,
            options=VideoExportOptions(),
            music_filename="track.wav",
            music_wav_bytes=b"RIFF" + b"\0" * 40,
            rights_acknowledged=True,
        )


def test_completed_mp4_corruption_is_detected_and_repaired(tmp_path: Path) -> None:
    fixture = ExportFixture(tmp_path)
    PlanAwareFakeFFmpegRunner.plan = {
        "duration": 1.0,
        "fps": 12,
        "frame_count": 12,
        "resolution": "480x270",
    }
    job = fixture.service.create(
        fixture.project.id,
        fixture.render_job.id,
        options=VideoExportOptions(),
        rights_acknowledged=True,
    )
    first = fixture.service.run(fixture.project.id, job.id, trusted_tools_acknowledged=True)
    first.path.write_bytes(_mp4_boxes() + b"tamper")
    assert fixture.service.get(fixture.project.id, job.id).status == "interrupted"
    second = fixture.service.run(fixture.project.id, job.id, trusted_tools_acknowledged=True)
    assert second.job.status == "completed"
    assert second.path.read_bytes() == _mp4_boxes()


def test_mp4_container_parser_rejects_missing_required_boxes(tmp_path: Path) -> None:
    path = tmp_path / "invalid.mp4"
    path.write_bytes(b"not an mp4" * 8)
    with pytest.raises(VideoExportError, match="invalid box size"):
        validate_mp4_container(path)


def test_ffprobe_parser_extracts_h264_aac_and_finite_metadata() -> None:
    document = {
        "format": {
            "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
            "duration": "1.000000",
            "size": "12345",
        },
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 480,
                "height": 270,
                "avg_frame_rate": "12/1",
                "r_frame_rate": "12/1",
                "nb_frames": "12",
            },
            {
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "48000",
                "channels": 2,
            },
        ],
    }
    parsed = parse_ffprobe_json(json.dumps(document).encode())
    assert parsed.frame_count == 12
    document["format"]["duration"] = "NaN"
    with pytest.raises(VideoExportError, match="non-finite"):
        parse_ffprobe_json(json.dumps(document).encode())


def test_ffprobe_parser_rejects_duplicate_json_keys() -> None:
    duplicate = (
        b'{"format":{"format_name":"mp4","duration":"1","size":"100"},"format":{},"streams":[]}'
    )
    with pytest.raises(VideoExportError, match="strict UTF-8 JSON"):
        parse_ffprobe_json(duplicate)


def test_ffprobe_parser_rejects_fractional_integer_metadata() -> None:
    document = {
        "format": {
            "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
            "duration": "1.000000",
            "size": "12345",
        },
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 480.5,
                "height": 270,
                "avg_frame_rate": "12/1",
                "nb_frames": "12",
            },
            {
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "48000",
                "channels": 2,
            },
        ],
    }
    with pytest.raises(VideoExportError, match="invalid video width"):
        parse_ffprobe_json(json.dumps(document).encode())


def test_export_rejects_probe_that_does_not_match_fixed_codecs(tmp_path: Path) -> None:
    class WrongCodecRunner(PlanAwareFakeFFmpegRunner):
        def probe(self, workdir: Path, output_path: Path) -> MP4ProbeInfo:
            probe = super().probe(workdir, output_path)
            return probe.model_copy(update={"audio_codec": "mp3"})

    fixture = ExportFixture(tmp_path)
    WrongCodecRunner.plan = {
        "duration": 1.0,
        "fps": 12,
        "frame_count": 12,
        "resolution": "480x270",
    }
    fixture.service.runner_factory = WrongCodecRunner
    job = fixture.service.create(
        fixture.project.id,
        fixture.render_job.id,
        options=VideoExportOptions(),
        rights_acknowledged=True,
    )
    with pytest.raises(VideoExportError, match="video and AAC audio streams"):
        fixture.service.run(fixture.project.id, job.id, trusted_tools_acknowledged=True)
    assert fixture.service.store.load(fixture.project.id, job.id).status == "failed"
    assert not fixture.service.store.output_path(fixture.project.id, job.id).exists()
