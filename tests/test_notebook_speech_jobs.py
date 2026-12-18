from __future__ import annotations

import json
import struct
import threading
import wave
from io import BytesIO
from pathlib import Path

import pytest

import ui_notebook.app as notebook_app
from studio_core.characters import CharacterStore
from studio_core.config import Settings
from studio_core.models import VoiceProfile
from studio_core.speech_jobs import SpeechJobStore, SpeechJobService
from studio_core.storage import ProjectStore
from studio_core.tts import INDIC_PARLER_ENGINE, INDIC_PARLER_REVISION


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


class FakeBackend:
    engine_id = INDIC_PARLER_ENGINE
    model_id = "tests/mock-parler"
    model_revision = INDIC_PARLER_REVISION
    cache_identity = "notebook-mock-parler-runtime-v1"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        self.calls.append(text)
        return _wav()


def test_notebook_queues_runs_and_persists_a_speech_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(tmp_path / "drive-data")
    fake_backend = FakeBackend()
    worker_done = threading.Event()
    displayed = []
    monkeypatch.setattr(notebook_app, "display", displayed.append)
    monkeypatch.setattr(notebook_app, "clear_output", lambda **_: None)
    monkeypatch.setattr(notebook_app, "IndicParlerBackend", lambda **_: fake_backend)
    monkeypatch.setattr(notebook_app, "_uploaded_payload", lambda _: ("hero.glb", _tiny_glb()))

    original_run = SpeechJobService.run

    def signal_when_done(self, *args, **kwargs):
        try:
            return original_run(self, *args, **kwargs)
        finally:
            worker_done.set()

    monkeypatch.setattr(SpeechJobService, "run", signal_when_done)

    notebook_app.launch(settings)
    root = displayed[0]
    root.children[2].value = "Notebook speech jobs"
    root.children[3].click()
    panel = root.children[5]
    panel.children[6].value = "Hero"
    panel.children[10].click()

    character = CharacterStore(settings).list_characters()[0]
    profile = VoiceProfile(
        engine=INDIC_PARLER_ENGINE,
        language="hi",
        description="A clear, close Hindi voice.",
        speaker_name="Rohit",
        seed=42,
        settings={"temperature": 1.0, "max_new_tokens": 1024},
        model_revision=INDIC_PARLER_REVISION,
    )
    CharacterStore(settings).save_voice_profile(character.id, profile)

    script_editor = panel.children[13]
    script_editor.value = "Hero: नमस्ते, कहानी शुरू होती है।"
    panel.children[15].children[1].click()

    job_picker = next(
        child for child in panel.children if getattr(child, "description", "") == "Speech job:"
    )
    queue_button = next(
        child
        for row in panel.children
        if hasattr(row, "children")
        for child in row.children
        if getattr(child, "description", "") == "Queue saved script"
    )
    actions = next(
        row
        for row in panel.children
        if hasattr(row, "children")
        and any(getattr(child, "description", "") == "Start / resume" for child in row.children)
    )
    run_button = actions.children[0]
    rights_ack = panel.children[23]

    queue_button.click()
    assert job_picker.value
    projects = ProjectStore(settings)
    project = projects.list_projects()[0]
    queued = SpeechJobStore(projects).load(project.id, job_picker.value)
    assert queued.status == "pending"
    assert queued.total_units == 1

    assert not run_button.disabled
    rights_ack.value = True
    run_button.click()
    assert worker_done.wait(5), "speech worker did not finish"

    completed = SpeechJobStore(projects).load(project.id, job_picker.value)
    assert completed.status == "completed"
    assert completed.completed_units == 1
    assert fake_backend.calls == ["नमस्ते, कहानी शुरू होती है।"]
