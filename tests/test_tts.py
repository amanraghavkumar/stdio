import json
import struct
import wave
from io import BytesIO
from pathlib import Path

import pytest

from studio_core.characters import CharacterStore
from studio_core.config import Settings
from studio_core.models import VoiceProfile
from studio_core.tts import (
    INDIC_PARLER_REVISION,
    TTSService,
    TTSError,
    voice_candidates,
)


def _minimal_glb() -> bytes:
    document = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    document += b" " * (-len(document) % 4)
    chunk = struct.pack("<II", len(document), 0x4E4F534A) + document
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk


def _wav(seconds: int = 1) -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24000)
        wav_file.writeframes(b"\x00\x00" * 24000 * seconds)
    return output.getvalue()


class FakeBackend:
    engine_id = "mock-tts"
    model_id = "test/mock"
    model_revision = "test-rev-1"
    cache_identity = "mock-tts/test-rev-1"

    def __init__(self, output: bytes | None = None) -> None:
        self.output = output or _wav()
        self.calls: list[tuple[str, VoiceProfile]] = []

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        self.calls.append((text, profile))
        return self.output


def _profile(**overrides: object) -> VoiceProfile:
    values: dict[str, object] = {
        "engine": "mock-tts",
        "language": "hi",
        "description": "A clear, close Hindi voice.",
        "speaker_name": "Test speaker",
        "seed": 42,
        "settings": {"temperature": 1.0},
        "model_revision": "test-rev-1",
    }
    values.update(overrides)
    return VoiceProfile(**values)


def _setup(tmp_path: Path, backend: FakeBackend | None = None):
    settings = Settings(tmp_path / "drive")
    characters = CharacterStore(settings)
    character = characters.add_character(
        name="Actor", upload_name="actor.glb", content=_minimal_glb()
    )
    backend = backend or FakeBackend()
    service = TTSService(settings, characters, backend)
    return settings, characters, character, backend, service


def test_model_card_voice_catalog_has_three_variants_per_language() -> None:
    hindi = voice_candidates("hi", seed=17)
    hinglish = voice_candidates("hinglish", seed=17)
    english = voice_candidates("en-IN", seed=17)
    assert [item.profile.speaker_name for item in hindi] == ["Rohit", "Divya", "Aman"]
    assert [item.profile.speaker_name for item in english] == ["Thoma", "Mary", "Swapna"]
    assert all(item.profile.language == "hinglish" for item in hinglish)
    assert [item.recommended for item in hindi] == [True, True, False]
    assert all(item.profile.model_revision == INDIC_PARLER_REVISION for item in hindi)
    with pytest.raises(TTSError):
        voice_candidates("unknown")


def test_voice_profile_is_saved_in_character_manifest(tmp_path: Path) -> None:
    settings, characters, character, backend, service = _setup(tmp_path)
    profile = _profile()
    service.save_voice(str(character.id), profile)
    reopened = CharacterStore(settings).load(character.id)
    assert reopened.voice == profile
    assert backend.calls == []  # Selecting a profile doesn't generate new audio.
    assert (settings.characters_dir / str(character.id) / "manifest.json").is_file()


def test_tts_audio_is_cached_on_data_dir_and_profile_is_resumable(tmp_path: Path) -> None:
    settings, characters, character, backend, service = _setup(tmp_path)
    profile = _profile()
    first = service.synthesize(character.id, " नमस्ते ", profile)
    second = service.synthesize(character.id, "नमस्ते", profile)
    assert first.cache_key == second.cache_key
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert first.path == second.path
    assert first.path.is_relative_to(settings.data_dir)
    assert first.path.read_bytes().startswith(b"RIFF")
    assert first.sample_rate == 24000
    assert first.duration_seconds == pytest.approx(1.0)
    assert len(backend.calls) == 1

    changed = service.synthesize(character.id, "नमस्ते!", _profile(seed=43))
    assert changed.cache_key != first.cache_key
    assert len(backend.calls) == 2

    other_backend = FakeBackend()
    other_backend.cache_identity = "mock-tts/test-rev-2"
    other_service = TTSService(settings, characters, other_backend)
    different_runtime = other_service.synthesize(character.id, "नमस्ते", profile)
    assert different_runtime.cache_key != first.cache_key
    assert len(other_backend.calls) == 1

    service.save_voice(character.id, profile)
    selected = service.synthesize_selected(character.id, "आज की कहानी")
    assert selected.path.is_file()


def test_corrupt_cached_audio_is_removed_and_recreated(tmp_path: Path) -> None:
    _, _, character, backend, service = _setup(tmp_path)
    profile = _profile()
    first = service.synthesize(character.id, "hello", profile)
    first.path.write_bytes(b"broken")
    repaired = service.synthesize(character.id, "hello", profile)
    assert repaired.cache_hit is False
    assert repaired.path.read_bytes().startswith(b"RIFF")
    assert len(backend.calls) == 2


def test_invalid_audio_is_not_written_and_voice_revision_is_enforced(tmp_path: Path) -> None:
    _, _, character, backend, service = _setup(tmp_path, FakeBackend(output=b"not a wav"))
    with pytest.raises(TTSError, match="valid PCM WAV"):
        service.synthesize(character.id, "hello", _profile())
    assert len(list(service.settings.cache_dir.rglob("*.wav"))) == 0
    with pytest.raises(TTSError, match="revision differs"):
        service.synthesize(character.id, "hello", _profile(model_revision="another-rev"))


def test_tts_rejects_empty_long_and_missing_selected_voice(tmp_path: Path) -> None:
    _, _, character, _, service = _setup(tmp_path)
    with pytest.raises(TTSError, match="Enter text"):
        service.synthesize(character.id, "  ", _profile())
    with pytest.raises(TTSError, match="1500 characters"):
        service.synthesize(character.id, "x" * 1501, _profile())
    with pytest.raises(TTSError, match="save a voice"):
        service.synthesize_selected(character.id, "hello")


def test_tts_cache_refuses_symlinked_cache_directory(tmp_path: Path) -> None:
    settings = Settings(tmp_path / "drive")
    characters = CharacterStore(settings)
    character = characters.add_character(
        name="Actor", upload_name="actor.glb", content=_minimal_glb()
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    (settings.cache_dir / "tts").symlink_to(outside, target_is_directory=True)
    with pytest.raises(TTSError, match="symbolic link"):
        TTSService(settings, characters, FakeBackend()).synthesize(
            character.id, "hello", _profile()
        )
