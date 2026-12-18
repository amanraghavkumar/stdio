from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

import scripts.blender_smoke as blender_smoke
from scripts.smoke_assets import write_test_pattern_png
from studio_core.render_jobs import BlenderPreflightResult, BlenderWorkerResult


class FakeBlenderRunner:
    """Mock Blender only for testing smoke-test setup; never counts as real acceptance."""

    def __init__(self, settings_root: Path, executable: str, timeout_seconds: float = 300):
        self.settings_root = settings_root
        self.executable = executable
        self.timeout_seconds = timeout_seconds

    def preflight(self, device: str) -> BlenderPreflightResult:
        assert device == "cpu"
        return BlenderPreflightResult("5.3.1", "CPU")

    def version(self) -> str:
        return "5.3.1"

    def render_chunk(self, request: dict[str, object], *, workdir: Path) -> BlenderWorkerResult:
        output = Path(request["output_dir"])
        width, height = request["resolution"]
        for frame in range(request["frame_start"], request["frame_end"] + 1):
            write_test_pattern_png(output / f"frame_{frame:06d}.png", width, height, frame)
        return BlenderWorkerResult(
            mode="render",
            status="completed",
            blender_version="5.3.1",
            blender_version_tuple=(5, 3, 1),
            device_used="CPU",
            frame_start=request["frame_start"],
            frame_end=request["frame_end"],
            frames_rendered=request["frame_end"] - request["frame_start"] + 1,
        )


def test_blender_smoke_fixture_and_job_setup_with_mock_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This setup test is mocked and is not real Blender acceptance."""
    monkeypatch.setattr(blender_smoke, "BlenderRunner", FakeBlenderRunner)
    report = blender_smoke.run_smoke(
        blender_executable="mock-blender-not-real",
        data_dir=tmp_path / "smoke-data",
    )
    assert report["status"] == "PASS"
    assert report["blender_version"] == "5.3.1"
    assert report["duration_seconds"] == pytest.approx(2.0)
    assert report["resolution"] == "480x270"
    assert report["frame_count"] == 24
    assert report["speech_source"].startswith("synthetic 440 Hz")


@pytest.mark.real_tool_smoke
def test_real_blender_smoke_on_explicit_opt_in(tmp_path: Path) -> None:
    if os.environ.get("AI_CARTO_RUN_REAL_BLENDER_SMOKE") != "1":
        pytest.skip("Set AI_CARTO_RUN_REAL_BLENDER_SMOKE=1 to run real Blender 5.3.x.")
    blender = os.environ.get("AI_CARTO_BLENDER", "blender")
    if not (Path(blender).is_file() if "/" in blender else shutil.which(blender)):
        pytest.skip("Real Blender executable was not found.")
    report = blender_smoke.run_smoke(
        blender_executable=blender,
        data_dir=tmp_path / "real-blender-data",
    )
    assert report["status"] == "PASS"
    assert report["duration_seconds"] == pytest.approx(2.0)
    assert report["resolution"] == "480x270"
    assert report["frame_count"] == 24
    assert report["device"] == "CPU"
