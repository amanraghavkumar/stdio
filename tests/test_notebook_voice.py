from __future__ import annotations

import json
import struct
import wave
from io import BytesIO
from pathlib import Path

import pytest

import ui_notebook.app as notebook_app
from studio_core.characters import CharacterStore
from studio_core.config import Settings
from studio_core.tts import INDIC_PARLER_ENGINE, INDIC_PARLER_MODEL_ID, INDIC_PARLER_REVISION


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
    model_id = INDIC_PARLER_MODEL_ID
    model_revision = INDIC_PARLER_REVISION
    cache_identity = "fake-parler-test"

    def __init__(self) -> None:
        self.calls = []

    def synthesize_wav(self, text, profile):
        self.calls.append((text, profile))
        return _wav()


def test_notebook_voice_flow_requires_audition_then_saves_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(tmp_path / "drive-data")
    fake_backend = FakeBackend()
    displayed = []
    audio_requests = []
    monkeypatch.setattr(notebook_app, "display", displayed.append)
    monkeypatch.setattr(notebook_app, "clear_output", lambda **_: None)
    monkeypatch.setattr(notebook_app, "Audio", lambda **kwargs: audio_requests.append(kwargs))
    monkeypatch.setattr(notebook_app, "IndicParlerBackend", lambda **_: fake_backend)
    monkeypatch.setattr(
        notebook_app,
        "_uploaded_payload",
        lambda _: ("hero.glb", _tiny_glb()),
    )

    notebook_app.launch(settings)
    root = displayed[0]
    root.children[2].value = "Voice test"
    root.children[3].click()
    panel = root.children[5]
    panel.children[6].value = "Hero"
    panel.children[10].click()

    candidate_picker = panel.children[21]
    voice_sample = panel.children[22]
    rights_ack = panel.children[23]
    audition, save = panel.children[24].children

    voice_sample.value = "नमस्ते, यह एक छोटा परीक्षण है।"
    audition.click()
    assert fake_backend.calls == []
    assert "Review the model gate" in panel.children[26].value

    rights_ack.value = True
    save.click()
    character = CharacterStore(settings).list_characters()[0]
    assert CharacterStore(settings).load(character.id).voice is None
    assert "Audition the currently selected voice" in panel.children[26].value

    audition.click()
    assert len(fake_backend.calls) == 1
    assert fake_backend.calls[0][0] == voice_sample.value
    assert fake_backend.calls[0][1].speaker_name == "Rohit"
    assert audio_requests and Path(audio_requests[0]["filename"]).is_file()
    assert "Audition ready" in panel.children[26].value

    audition_text = voice_sample.value
    voice_sample.value += "!"
    assert "Sample changed" in panel.children[26].value
    save.click()
    assert CharacterStore(settings).load(character.id).voice is None
    voice_sample.value = audition_text
    audition.click()
    assert len(fake_backend.calls) == 1  # Exact sample/profile reused from the Drive cache.
    assert len(audio_requests) == 2

    rights_ack.value = False
    save.click()
    assert CharacterStore(settings).load(character.id).voice is None
    assert "Review the model gate" in panel.children[26].value

    rights_ack.value = True
    save.click()
    saved = CharacterStore(settings).load(character.id).voice
    assert saved is not None
    assert saved.speaker_name == "Rohit"
    assert saved.language == "hi"
    assert saved.seed == 42
    assert "Saved Rohit" in panel.children[26].value

    # Changing the candidate invalidates the audition; saving another preset needs its own sample.
    candidate_picker.value = 1
    save.click()
    assert CharacterStore(settings).load(character.id).voice == saved
    assert "Audition the currently selected voice" in panel.children[26].value
