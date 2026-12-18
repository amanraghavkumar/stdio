from __future__ import annotations

import json
import struct
import threading
import time
import wave
from io import BytesIO
from pathlib import Path

import pytest

import studio_core.lipsync as lipsync_core
import ui_notebook.app as notebook_app
from studio_core.characters import CharacterStore
from studio_core.config import Settings
from studio_core.lipsync import RhubarbRunResult
from studio_core.models import VoiceProfile
from studio_core.scripts import ScriptService
from studio_core.speech_jobs import SpeechJobService
from studio_core.storage import ProjectStore
from studio_core.tts import TTSService


def _tiny_glb() -> bytes:
    document = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    document += b" " * (-len(document) % 4)
    chunk = struct.pack("<II", len(document), 0x4E4F534A) + document
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk


def _wav() -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24000)
        wav_file.writeframes(b"\x00\x00" * 2400)
    return output.getvalue()


def _rhubarb_json() -> bytes:
    return json.dumps(
        {
            "metadata": {"soundFile": "mock.wav", "duration": 0.1},
            "mouthCues": [
                {"start": 0.0, "end": 0.05, "value": "X"},
                {"start": 0.05, "end": 0.1, "value": "D"},
            ],
        }
    ).encode("utf-8")


class FakeBackend:
    engine_id = "mock-notebook-speech"
    model_id = "tests/mock-notebook-speech"
    model_revision = "notebook-mock-rev"
    cache_identity = "notebook-mock-runtime-v1"

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        return _wav()


class FakeRhubarbRunner:
    def __init__(self, settings_root: Path, executable: str, timeout_seconds: float = 180):
        self.settings_root = settings_root
        self.executable = executable

    def analyze(self, audio_path, *, recognizer, dialog_text=None):
        return RhubarbRunResult("Mock Rhubarb Lip Sync 1.14.0", _rhubarb_json())


def _create_completed_job(tmp_path: Path):
    settings = Settings(tmp_path / "data")
    projects = ProjectStore(settings)
    characters = CharacterStore(settings, projects)
    project = projects.create("Notebook lip-sync")
    character = characters.add_character(name="Hero", upload_name="hero.glb", content=_tiny_glb())
    project = characters.attach(project.id, character.id)
    backend = FakeBackend()
    tts = TTSService(settings, characters, backend)
    tts.save_voice(
        character.id,
        VoiceProfile(
            engine=backend.engine_id,
            language="en-IN",
            description="Synthetic mock voice.",
            speaker_name="Mock Hero",
            seed=7,
            settings={"temperature": 1.0},
            model_revision=backend.model_revision,
        ),
    )
    ScriptService(projects, characters).save(project.id, "Hero: hello")
    jobs = SpeechJobService(projects, characters, tts)
    job = jobs.create(project.id)
    assert jobs.run(project.id, job.id).status == "completed"
    return settings, project, job


def _find_widget(root, description: str):
    pending = [root]
    while pending:
        widget = pending.pop()
        if getattr(widget, "description", None) == description:
            return widget
        pending.extend(getattr(widget, "children", ()))
    raise AssertionError(f"No widget found with description {description!r}")


def test_notebook_loads_saves_mapping_and_analyzes_one_completed_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, project, job = _create_completed_job(tmp_path)
    displayed = []
    analysis_saved = threading.Event()
    monkeypatch.setattr(notebook_app, "display", displayed.append)
    monkeypatch.setattr(notebook_app, "clear_output", lambda **_: None)
    monkeypatch.setattr(notebook_app, "RhubarbRunner", FakeRhubarbRunner)
    original_analyze = lipsync_core.LipSyncService.analyze_unit

    def signal_after_save(self, *args, **kwargs):
        try:
            return original_analyze(self, *args, **kwargs)
        finally:
            analysis_saved.set()

    monkeypatch.setattr(lipsync_core.LipSyncService, "analyze_unit", signal_after_save)
    notebook_app.launch(settings)
    root = displayed[0]
    root.children[4].children[0].value = str(project.id)
    root.children[4].children[1].click()

    speech_picker = _find_widget(root, "Speech job:")
    clip_picker = _find_widget(root, "Completed clip:")
    assert speech_picker.value == str(job.id)
    assert clip_picker.value == "1:1"

    rig_mode = _find_widget(root, "Rig mode:")
    jaw_target = _find_widget(root, "Jaw control:")
    save_mapping = _find_widget(root, "Save mapping")
    rig_mode.value = "jaw"
    jaw_target.value = "Jaw_Open"
    save_mapping.click()
    assert "Saved jaw mapping" in next(
        widget.value
        for widget in root.children[5].children
        if getattr(widget, "description", None) == ""
        and getattr(widget, "value", "").find("Saved jaw mapping") >= 0
    )

    analyze = _find_widget(root, "Analyze selected WAV")
    analyze.click()
    assert analysis_saved.wait(5), "lip-sync worker did not complete"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        html_widgets = [
            widget
            for widget in root.children[5].children
            if getattr(widget, "description", None) == "" and hasattr(widget, "value")
        ]
        saved_status = next(
            (widget.value for widget in html_widgets if "Saved 2 cue(s)" in widget.value), None
        )
        if saved_status is not None:
            break
        time.sleep(0.01)
    assert saved_status is not None
    link_deadline = time.monotonic() + 5
    while time.monotonic() < link_deadline:
        if any(Path(widget.path).is_file() for widget in displayed[1:] if hasattr(widget, "path")):
            break
        time.sleep(0.01)
    assert any(Path(widget.path).is_file() for widget in displayed[1:] if hasattr(widget, "path"))
    result_path = settings.data_dir / "projects" / str(project.id) / "jobs" / str(job.id)
    outputs = list((result_path / "lipsync").glob("*.json"))
    assert len(outputs) == 1
    document = json.loads(outputs[0].read_text(encoding="utf-8"))
    assert document["rig_mode"] == "jaw"
    assert all(cue["action"] == "jaw_open" for cue in document["cues"])
