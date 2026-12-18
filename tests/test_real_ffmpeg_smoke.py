from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from scripts.ffmpeg_smoke import run_smoke

pytestmark = pytest.mark.real_tool_smoke


def test_real_ffmpeg_and_ffprobe_smoke(tmp_path: Path) -> None:
    if os.environ.get("AI_CARTO_RUN_REAL_FFMPEG_SMOKE") != "1":
        pytest.skip("Set AI_CARTO_RUN_REAL_FFMPEG_SMOKE=1 to run real FFmpeg/ffprobe.")
    ffmpeg = os.environ.get("AI_CARTO_FFMPEG", "ffmpeg")
    ffprobe = os.environ.get("AI_CARTO_FFPROBE", "ffprobe")
    if not (Path(ffmpeg).is_file() if "/" in ffmpeg else shutil.which(ffmpeg)):
        pytest.skip("Real FFmpeg executable was not found.")
    if not (Path(ffprobe).is_file() if "/" in ffprobe else shutil.which(ffprobe)):
        pytest.skip("Real ffprobe executable was not found.")
    report = run_smoke(
        data_dir=tmp_path / "data",
        output_path=tmp_path / "real-ffmpeg-smoke.mp4",
        ffmpeg_executable=ffmpeg,
        ffprobe_executable=ffprobe,
    )
    assert report["status"] == "PASS"
    assert report["duration_seconds"] == pytest.approx(10.0, abs=0.15)
    assert report["resolution"] == "480x270"
    assert report["audio_codec"] == "aac"
