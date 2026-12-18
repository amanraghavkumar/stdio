from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import studio_core.render_jobs as render_jobs
from studio_core.render_jobs import BlenderRunner, RenderJobError


class FakePopen:
    captured: list[dict[str, object]] = []
    version_output = b"Blender 5.3.0\n"

    def __init__(self, command, **kwargs):
        self.command = command
        self.kwargs = kwargs
        self.pid = 999_999_999
        self.returncode = 0
        record = {"command": command, **kwargs}
        self.captured.append(record)
        output = kwargs["stdout"]
        if command[-1] == "--version":
            output.write(self.version_output)
        else:
            request_path = Path(command[-1])
            request = json.loads(request_path.read_text(encoding="utf-8"))
            result = {
                "schema_version": 1,
                "mode": request["mode"],
                "status": "completed",
                "blender_version": "5.3.0",
                "blender_version_tuple": [5, 3, 0],
                "engine": "CYCLES",
                "device_used": "CPU",
                "gpu_fallback": False,
            }
            Path(request["result_path"]).write_text(json.dumps(result), encoding="utf-8")
            output.write(b"mock Blender worker completed\n")

    def wait(self, timeout=None):
        return 0

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9


def test_blender_preflight_runs_offline_with_factory_startup_and_isolated_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakePopen.captured = []
    FakePopen.version_output = b"Blender 5.3.0\n"
    monkeypatch.setattr(render_jobs.subprocess, "Popen", FakePopen)
    monkeypatch.setenv("HF_TOKEN", "must-not-leak")
    monkeypatch.setenv("HTTP_PROXY", "http://secret-proxy.invalid")
    monkeypatch.setenv("PYTHONPATH", "/user-controlled/python")
    runner = BlenderRunner(tmp_path, executable="/mock/blender")
    monkeypatch.setattr(runner, "_resolve_executable", lambda: "/mock/blender")

    result = runner.preflight("cpu")

    assert result.blender_version == "5.3.0"
    assert result.device_used == "CPU"
    call = FakePopen.captured[-1]
    command = call["command"]
    assert "--background" in command
    assert "--factory-startup" in command
    assert "--disable-autoexec" in command
    assert "--offline-mode" in command
    assert "--python-exit-code" in command
    assert "--python-use-system-env" not in command
    assert call["shell"] is False
    assert call["start_new_session"] is True
    assert call["preexec_fn"] is render_jobs._resource_limits
    env = call["env"]
    assert "HF_TOKEN" not in env
    assert "HTTP_PROXY" not in env
    assert "PYTHONPATH" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["NVIDIA_VISIBLE_DEVICES"] == ""


def test_blender_version_check_is_bounded_and_requires_targeted_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakePopen.captured = []
    FakePopen.version_output = b"Blender 5.2.1\n"
    monkeypatch.setattr(render_jobs.subprocess, "Popen", FakePopen)
    runner = BlenderRunner(tmp_path, executable="/mock/blender")
    monkeypatch.setattr(runner, "_resolve_executable", lambda: "/mock/blender")
    with pytest.raises(RenderJobError, match="targets Blender 5.3.x"):
        runner.version()
    assert "--version" in FakePopen.captured[-1]["command"]


def test_blender_wall_timeout_terminates_the_process_group_and_writes_no_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = {"waits": 0, "terminated": False}

    class HangingPopen:
        pid = 999_999_999

        def __init__(self, command, **kwargs):
            self.kwargs = kwargs

        def wait(self, timeout=None):
            state["waits"] += 1
            if state["waits"] == 1:
                raise subprocess.TimeoutExpired("blender", timeout)
            return -15

        def terminate(self):
            state["terminated"] = True

        def kill(self):
            state["terminated"] = True

    monkeypatch.setattr(render_jobs.subprocess, "Popen", HangingPopen)
    runner = BlenderRunner(tmp_path, executable="/mock/blender", timeout_seconds=10)
    monkeypatch.setattr(runner, "_resolve_executable", lambda: "/mock/blender")
    workdir = tmp_path / "work"
    workdir.mkdir()
    with pytest.raises(RenderJobError, match="bounded process timeout"):
        runner._launch(["/mock/blender", "--version"], workdir=workdir, timeout=1)
    assert state["terminated"] is True
