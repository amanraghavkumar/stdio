from __future__ import annotations

import json
import struct
import threading
import time
import wave
import zlib
from io import BytesIO
from pathlib import Path

import ui_notebook.app as notebook_app
from studio_core.config import Settings
from studio_core.models import VoiceProfile
from studio_core.render_jobs import (
    BlenderPreflightResult,
    BlenderWorkerResult,
    SceneRenderService,
)
from studio_core.scripts import ScriptService
from studio_core.speech_jobs import SpeechJobService
from studio_core.storage import ProjectStore
from studio_core.characters import CharacterStore
from studio_core.tts import TTSService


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


def _wav() -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24000)
        wav_file.writeframes(b"\0\0" * 24000)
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


class FakeBackend:
    engine_id = "mock-notebook-render"
    model_id = "tests/mock-render"
    model_revision = "notebook-render-v1"
    cache_identity = "notebook-render-v1"

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        return _wav()


class FakeBlenderRunner:
    events: list[str] = []

    def __init__(self, settings_root: Path, executable: str, timeout_seconds: float = 300):
        self.settings_root = settings_root
        self.executable = executable

    def preflight(self, device):
        self.events.append("preflight")
        return BlenderPreflightResult("5.3.0", "CPU")

    def version(self):
        self.events.append("version")
        return "5.3.0"

    def render_chunk(self, request, *, workdir):
        self.events.append("render")
        output = Path(request["output_dir"])
        width, height = request["resolution"]
        first, last = request["frame_start"], request["frame_end"]
        for frame in range(first, last + 1):
            (output / f"frame_{frame:06d}.png").write_bytes(_png(width, height))
        return BlenderWorkerResult(
            mode="render",
            status="completed",
            blender_version="5.3.0",
            blender_version_tuple=(5, 3, 0),
            device_used="CPU",
            frame_start=first,
            frame_end=last,
            frames_rendered=last - first + 1,
        )


def _find_widget(root, description: str):
    pending = [root]
    while pending:
        widget = pending.pop()
        actual = getattr(widget, "description", None)
        if actual == description or (
            isinstance(actual, str) and description and description in actual
        ):
            return widget
        pending.extend(getattr(widget, "children", ()))
    raise AssertionError(f"No widget found with description {description!r}")


def _find_value_widget(root, snippet: str):
    pending = [root]
    while pending:
        widget = pending.pop()
        value = getattr(widget, "value", None)
        if isinstance(value, str) and snippet in value:
            return widget
        pending.extend(getattr(widget, "children", ()))
    raise AssertionError(f"No widget found with value containing {snippet!r}")


def test_notebook_queues_and_renders_one_mocked_scene_chunk(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(tmp_path / "data")
    projects = ProjectStore(settings)
    characters = CharacterStore(settings, projects)
    project = projects.create("Notebook scene render")
    character = characters.add_character(name="Hero", upload_name="hero.glb", content=_tiny_glb())
    project = characters.attach(project.id, character.id)
    backend = FakeBackend()
    tts = TTSService(settings, characters, backend)
    tts.save_voice(
        character.id,
        VoiceProfile(
            engine=backend.engine_id,
            language="en-IN",
            description="Mock character voice.",
            speaker_name="Mock Hero",
            seed=7,
            settings={"temperature": 1.0},
            model_revision=backend.model_revision,
        ),
    )
    ScriptService(projects, characters).save(project.id, "Hero: hello scene")
    speech_jobs = SpeechJobService(projects, characters, tts)
    speech_job = speech_jobs.create(project.id)
    assert speech_jobs.run(project.id, speech_job.id).status == "completed"

    FakeBlenderRunner.events = []
    displayed = []
    render_done = threading.Event()
    monkeypatch.setattr(notebook_app, "display", displayed.append)
    monkeypatch.setattr(notebook_app, "clear_output", lambda **_: None)
    monkeypatch.setattr(notebook_app, "BlenderRunner", FakeBlenderRunner)
    original_run = SceneRenderService.run_next_chunk

    def signal_rendered(self, *args, **kwargs):
        try:
            return original_run(self, *args, **kwargs)
        finally:
            render_done.set()

    monkeypatch.setattr(SceneRenderService, "run_next_chunk", signal_rendered)
    notebook_app.launch(settings)
    root = displayed[0]
    root.children[4].children[0].value = str(project.id)
    root.children[4].children[1].click()

    assert _find_widget(root, "Speech job:").value == str(speech_job.id)
    assert _find_widget(root, "Completed clip:").value == "1:1"
    ack = _find_widget(root, "I own/have rights to this GLB")
    create_button = _find_widget(root, "Queue scene render")
    run_button = _find_widget(root, "Preflight / render next chunk")

    create_button.click()
    assert "Confirm asset rights" in _find_value_widget(root, "Confirm asset rights").value
    ack.value = True
    create_button.click()
    render_picker = _find_widget(root, "Render job:")
    assert render_picker.value
    assert "Queued" in _find_value_widget(root, "Queued").value

    run_button.click()
    assert render_done.wait(5), "mocked Blender worker did not finish"
    deadline = time.monotonic() + 5
    status_widget = None
    while time.monotonic() < deadline:
        try:
            candidate = _find_value_widget(root, "Render ")
        except AssertionError:
            time.sleep(0.01)
            continue
        if "completed" in candidate.value:
            status_widget = candidate
            break
        time.sleep(0.01)
    assert status_widget is not None and "completed" in status_widget.value
    assert FakeBlenderRunner.events == ["preflight", "render"]
    service = SceneRenderService(
        projects, characters, speech_jobs, runner_factory=FakeBlenderRunner
    )
    job = service.get(project.id, render_picker.value)
    assert job.status == "completed"
    frames = service.list_verified_frames(project.id, job.id)
    assert len(frames) == 12
    link_deadline = time.monotonic() + 5
    while time.monotonic() < link_deadline and not any(
        hasattr(widget, "path") and Path(widget.path).is_file() for widget in displayed[1:]
    ):
        time.sleep(0.01)
    assert any(hasattr(widget, "path") and Path(widget.path).is_file() for widget in displayed[1:])
