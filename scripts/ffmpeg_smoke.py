#!/usr/bin/env python3
# ruff: noqa: E402
"""Real, non-mocked FFmpeg/ffprobe smoke test for a 10-second MP4.

Example (after installing FFmpeg/ffprobe):
  python scripts/ffmpeg_smoke.py --data-dir /content/ffmpeg-smoke-data \
      --ffmpeg /usr/bin/ffmpeg --ffprobe /usr/bin/ffprobe \
      --output /content/phase8_ffmpeg_smoke.mp4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.smoke_assets import sine_wav_bytes, write_test_pattern_png
from studio_core.config import Settings
from studio_core.video_export import (
    MAX_EXPORT_MP4_BYTES,
    FFmpegRunner,
    VideoExportError,
    resolve_video_codec,
    validate_mp4_container,
)

DURATION_SECONDS = 10.0
FPS = 12
FRAME_COUNT = 120
RESOLUTION = "480x270"
EXPECTED_AUDIO_CODEC = "aac"


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _commit_smoke_output(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise VideoExportError(f"Smoke-test output path already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    size = 0
    digest = hashlib.sha256()
    try:
        with source.open("rb") as input_file, temporary.open("xb") as output_file:
            while True:
                chunk = input_file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_EXPORT_MP4_BYTES:
                    raise VideoExportError("Smoke-test output exceeds the MP4 size limit.")
                digest.update(chunk)
                output_file.write(chunk)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    if not destination.is_file() or _hash_file(destination) != digest.hexdigest():
        raise VideoExportError("Copied smoke-test MP4 failed its SHA-256 check.")


def run_smoke(
    *,
    data_dir: Path,
    output_path: Path,
    ffmpeg_executable: str = "ffmpeg",
    ffprobe_executable: str | None = None,
    requested_video_codec: str = "libx264",
) -> dict[str, Any]:
    """Run real FFmpeg and ffprobe over synthetic PNG/WAV inputs using FFmpegRunner."""
    if requested_video_codec not in {"libx264", "libvpx-vp9", "libsvtav1"}:
        raise VideoExportError("Choose libx264, libvpx-vp9, or libsvtav1 for the smoke test.")
    settings = Settings(data_dir)
    settings.initialise()
    runner = FFmpegRunner(
        settings.cache_dir,
        ffmpeg_executable=ffmpeg_executable,
        ffprobe_executable=ffprobe_executable,
    )
    with tempfile.TemporaryDirectory(
        prefix=".phase8-real-ffmpeg-smoke-", dir=settings.cache_dir
    ) as temp:
        workdir = Path(temp)
        tool_info = runner.preflight(workdir)
        selected_codec = resolve_video_codec(
            requested_video_codec, tool_info.available_video_encoders
        )

        width, height = (int(part) for part in RESOLUTION.split("x"))
        for frame_number in range(1, FRAME_COUNT + 1):
            write_test_pattern_png(
                workdir / f"frame_{frame_number:06d}.png", width, height, frame_number
            )
        (workdir / "dialogue.wav").write_bytes(sine_wav_bytes(DURATION_SECONDS))

        encoded = runner.encode(
            workdir,
            frame_count=FRAME_COUNT,
            fps=FPS,
            resolution=RESOLUTION,
            duration_seconds=DURATION_SECONDS,
            music_gain=0.0,
            has_music=False,
            video_codec=selected_codec,
        )
        validate_mp4_container(encoded)
        probe = runner.probe(workdir, encoded)
        expected_probe_codec = {
            "libx264": "h264",
            "libvpx-vp9": "vp9",
            "libsvtav1": "av1",
        }[selected_codec]
        if "mp4" not in {name.strip() for name in probe.format_name.split(",")}:
            raise VideoExportError("Real ffprobe did not identify the MP4 container.")
        if probe.video_codec != expected_probe_codec:
            raise VideoExportError(
                f"Real ffprobe reports {probe.video_codec}, expected {expected_probe_codec}."
            )
        if probe.audio_codec != EXPECTED_AUDIO_CODEC:
            raise VideoExportError(
                f"Real ffprobe reports audio codec {probe.audio_codec}, expected AAC."
            )
        if (probe.width, probe.height) != (width, height):
            raise VideoExportError(
                f"Real ffprobe reports {probe.width}x{probe.height}, expected {RESOLUTION}."
            )
        if abs(probe.frame_rate - FPS) > 0.01:
            raise VideoExportError(
                f"Real ffprobe reports {probe.frame_rate:g} FPS, expected {FPS}."
            )
        if probe.frame_count is not None and probe.frame_count != FRAME_COUNT:
            raise VideoExportError(
                f"Real ffprobe reports {probe.frame_count} frames, expected {FRAME_COUNT}."
            )
        if abs(probe.duration_seconds - DURATION_SECONDS) > max(0.15, 1.0 / FPS):
            raise VideoExportError(
                f"Real ffprobe reports {probe.duration_seconds:.3f}s, expected 10s."
            )
        if probe.sample_rate != 48000 or probe.channels != 2:
            raise VideoExportError(
                "Real ffprobe did not find the expected 48 kHz stereo AAC stream."
            )

        _commit_smoke_output(encoded, output_path)
        final_size = output_path.stat().st_size
        report = {
            "status": "PASS",
            "ffmpeg_version": tool_info.ffmpeg_version,
            "ffprobe_version": tool_info.ffprobe_version,
            "available_video_encoders": tool_info.available_video_encoders,
            "requested_video_encoder": requested_video_codec,
            "selected_video_encoder": selected_codec,
            "video_codec": probe.video_codec,
            "audio_codec": probe.audio_codec,
            "duration_seconds": round(probe.duration_seconds, 3),
            "resolution": f"{probe.width}x{probe.height}",
            "fps": round(probe.frame_rate, 3),
            "frame_count": probe.frame_count,
            "audio_sample_rate": probe.sample_rate,
            "audio_channels": probe.channels,
            "size_bytes": final_size,
            "sha256": _hash_file(output_path),
            "output": str(output_path.resolve()),
        }
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Absolute temporary DATA_DIR for smoke inputs."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New path for the validated MP4."
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable name or path.")
    parser.add_argument("--ffprobe", default=None, help="ffprobe path (auto-detected if omitted).")
    parser.add_argument(
        "--video-codec",
        default="libx264",
        choices=("libx264", "libvpx-vp9", "libsvtav1"),
        help="Requested video encoder; default libx264 falls back to VP9/AV1 if unavailable.",
    )
    args = parser.parse_args()
    try:
        if not args.data_dir.is_absolute():
            raise VideoExportError("--data-dir must be an absolute path.")
        report = run_smoke(
            data_dir=args.data_dir,
            output_path=args.output,
            ffmpeg_executable=args.ffmpeg,
            ffprobe_executable=args.ffprobe,
            requested_video_codec=args.video_codec,
        )
        print(
            "PASS: real FFmpeg/ffprobe produced and validated a 10-second "
            f"{report['video_codec']}/AAC MP4 at {report['resolution']} ({report['size_bytes']} bytes)."
        )
        print("FFMPEG_SMOKE_REPORT=" + json.dumps(report, sort_keys=True))
        return 0
    except Exception as exc:
        report = {"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)[:1000]}
        print(f"FAIL: real FFmpeg/ffprobe smoke test: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("FFMPEG_SMOKE_REPORT=" + json.dumps(report, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
