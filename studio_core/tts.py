"""UI-independent text-to-speech contracts, voice presets, and Drive-backed WAV cache."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import wave
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Protocol
from uuid import UUID

from studio_core.characters import CharacterError, CharacterStore
from studio_core.config import Settings
from studio_core.limits import MAX_TTS_TEXT_CHARS
from studio_core.models import VoiceProfile
from studio_core.storage import StorageError

logger = logging.getLogger(__name__)

INDIC_PARLER_ENGINE = "indic-parler-tts"
INDIC_PARLER_MODEL_ID = "ai4bharat/indic-parler-tts"
# Prototype pin from the model-card review; the remote config was not fetched here.
INDIC_PARLER_REVISION = "7b527af5ee8ed1f9a28d80b19703ed9bb8ba10ca"
MAX_TTS_WAV_BYTES = 50 * 1024 * 1024
MAX_TTS_SECONDS = 120.0

DEFAULT_AUDITION_TEXT: dict[str, str] = {
    "hi": "नमस्ते! आज हम एक छोटी कहानी सुनेंगे। चलिए शुरू करते हैं।",
    "hinglish": "Namaste! Aaj hum ek chhoti story sunenge. Chaliye shuru karte hain.",
    "en-IN": "Hello! Today, we are going to hear a short story. Let's begin.",
}


class TTSError(StorageError):
    """A TTS, audio-cache, or selected voice operation failed."""


class TTSBackend(Protocol):
    """Small backend contract; core services do not import a model framework."""

    engine_id: str
    model_id: str
    model_revision: str
    cache_identity: str

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        """Generate one bounded PCM WAV clip using the provided profile."""


@dataclass(frozen=True)
class VoiceCandidate:
    """One selectable model-card speaker preset."""

    profile: VoiceProfile
    recommended: bool


@dataclass(frozen=True)
class AudioArtifact:
    """A validated WAV clip committed to the content-addressed Drive cache."""

    path: Path
    cache_key: str
    sample_rate: int
    duration_seconds: float
    cache_hit: bool


def voice_candidates(language: str, seed: int = 42) -> tuple[VoiceCandidate, ...]:
    """Return three named-speaker profiles from the current Indic Parler model card."""
    if language in {"hi", "hinglish"}:
        speakers = (("Rohit", True), ("Divya", True), ("Aman", False))
    elif language == "en-IN":
        speakers = (("Thoma", True), ("Mary", True), ("Swapna", False))
    else:
        raise TTSError("Choose Hindi, Hinglish, or Indian English.")
    if type(seed) is not int or seed < 0 or seed > 2**63 - 1:
        raise TTSError("Voice seed must be an integer from 0 to 2^63-1.")

    results: list[VoiceCandidate] = []
    for speaker, recommended in speakers:
        if speaker == "Divya":
            description = (
                "Divya's voice is monotone yet slightly fast in delivery, with a very close "
                "recording that almost has no background noise."
            )
        else:
            language_description = "Indian English" if language == "en-IN" else "Hindi"
            description = (
                f"{speaker}'s voice speaks {language_description} at a clear, moderate pace. "
                "The recording is very clear and close, with no background noise."
            )
        results.append(
            VoiceCandidate(
                profile=VoiceProfile(
                    engine=INDIC_PARLER_ENGINE,
                    language=language,  # type: ignore[arg-type] -- guarded by the choices above.
                    description=description,
                    speaker_name=speaker,
                    seed=seed,
                    settings={"temperature": 1.0, "max_new_tokens": 1024},
                    model_revision=INDIC_PARLER_REVISION,
                ),
                recommended=recommended,
            )
        )
    return tuple(results)


def _wav_metadata(content: bytes) -> tuple[int, float]:
    if not isinstance(content, bytes) or not content or len(content) > MAX_TTS_WAV_BYTES:
        raise TTSError("TTS backend returned an empty or oversized audio file.")
    try:
        with wave.open(BytesIO(content), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
    except (wave.Error, EOFError, OSError) as exc:
        raise TTSError("TTS backend did not return a valid PCM WAV file.") from exc
    if channels not in (1, 2) or sample_width not in (1, 2, 3, 4):
        raise TTSError("TTS backend returned an unsupported WAV channel count or sample width.")
    if sample_rate < 8000 or sample_rate > 192000 or frame_count <= 0:
        raise TTSError("TTS backend returned invalid WAV sample metadata.")
    duration = frame_count / sample_rate
    if duration > MAX_TTS_SECONDS:
        raise TTSError(f"The generated WAV exceeds the {MAX_TTS_SECONDS:g}-second limit.")
    return sample_rate, duration


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    temporary_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=".tmp-audio-", delete=False
        ) as output:
            temporary_path = Path(output.name)
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    except OSError as exc:
        raise TTSError(f"Could not save audio cache file {path.name}: {exc}") from exc
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove temporary audio file %s", temporary_path)


class TTSService:
    """Run short clips, save voice choices, and cache exact outputs on DATA_DIR."""

    def __init__(
        self,
        settings: Settings,
        characters: CharacterStore,
        backend: TTSBackend,
    ) -> None:
        self.settings = settings
        self.characters = characters
        self.backend = backend
        try:
            settings.initialise()
        except OSError as exc:
            raise TTSError(f"Could not initialise TTS cache storage: {exc}") from exc

    @property
    def cache_identity(self) -> str:
        """Stable identity used to prevent one persistent job mixing runtimes."""
        identity = self.backend.cache_identity
        if not isinstance(identity, str) or not identity or len(identity) > 2000:
            raise TTSError("The TTS backend returned an invalid cache identity.")
        return identity

    def validate_profile(self, profile: VoiceProfile) -> None:
        """Check a saved profile against the active backend without loading model weights."""
        self._validate_profile(profile)

    def validate_runtime_dependencies(self) -> None:
        """Run a backend's lightweight dependency preflight without loading model weights."""
        checker = getattr(self.backend, "validate_runtime_dependencies", None)
        if callable(checker):
            checker()

    def _validate_profile(self, profile: VoiceProfile) -> None:
        if profile.engine != self.backend.engine_id:
            raise TTSError(
                f"Voice uses '{profile.engine}', but the selected backend is "
                f"'{self.backend.engine_id}'."
            )
        if profile.model_revision != self.backend.model_revision:
            raise TTSError(
                "Voice profile model revision differs from this backend. Re-audition and "
                "select a profile for the active model revision."
            )

    def save_voice(self, character_id: UUID | str, profile: VoiceProfile) -> None:
        """Persist an explicitly selected candidate; audition alone never changes it."""
        self.characters.load(character_id)
        self._validate_profile(profile)
        try:
            self.characters.save_voice_profile(character_id, profile)
        except CharacterError as exc:
            raise TTSError(f"Could not save the character voice: {exc}") from exc

    def _cache_path(self, cache_key: str) -> Path:
        if (
            not isinstance(cache_key, str)
            or len(cache_key) != 64
            or any(character not in "0123456789abcdef" for character in cache_key)
        ):
            raise TTSError("Invalid TTS cache key.")
        root = self.settings.cache_dir
        try:
            if root.is_symlink():
                raise TTSError("TTS cache directory must not be a symbolic link.")
            root_real = root.resolve(strict=True)
            current = root
            for segment in ("tts", "audio", cache_key[:2]):
                current = current / segment
                if current.is_symlink():
                    raise TTSError("TTS cache path must not contain symbolic links.")
                current.mkdir(parents=False, exist_ok=True)
                current.resolve(strict=True).relative_to(root_real)
        except TTSError:
            raise
        except (OSError, ValueError) as exc:
            raise TTSError("Could not create a safe TTS cache directory under DATA_DIR.") from exc
        return current / f"{cache_key}.wav"

    def discard_cached_artifact(self, cache_key: str) -> None:
        """Remove one validated cache entry when a job's stored content hash disagrees."""
        path = self._cache_path(cache_key)
        if path.is_symlink():
            raise TTSError("TTS cache artifact must not be a symbolic link.")
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise TTSError("Could not discard an unverified cached audio artifact.") from exc

    def synthesize_selected(self, character_id: UUID | str, text: str) -> AudioArtifact:
        character = self.characters.load(character_id)
        if character.voice is None:
            raise TTSError("Choose and save a voice for this character first.")
        return self.synthesize(character_id, text, character.voice)

    def synthesize(
        self, character_id: UUID | str, text: str, profile: VoiceProfile
    ) -> AudioArtifact:
        """Generate (or reuse) one clip for a character, exact text, and saved profile."""
        self.characters.load(character_id)
        self._validate_profile(profile)
        if not isinstance(text, str):
            raise TTSError("Speech text must be a string.")
        text = text.strip()
        if not text:
            raise TTSError("Enter text to audition or synthesize.")
        if len(text) > MAX_TTS_TEXT_CHARS:
            raise TTSError(f"Keep each TTS request to {MAX_TTS_TEXT_CHARS} characters or fewer.")
        if "\x00" in text:
            raise TTSError("Speech text cannot contain a null character.")

        identity = {
            "schema": 1,
            "backend": self.backend.cache_identity,
            "model_id": self.backend.model_id,
            "model_revision": self.backend.model_revision,
            "profile": profile.model_dump(mode="json"),
            "text": text,
        }
        try:
            canonical = json.dumps(
                identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise TTSError("Voice settings cannot be represented in a stable cache key.") from exc
        cache_key = hashlib.sha256(canonical).hexdigest()
        audio_path = self._cache_path(cache_key)

        if audio_path.is_symlink():
            raise TTSError("TTS cache artifact must not be a symbolic link.")
        if audio_path.exists():
            try:
                if audio_path.stat().st_size > MAX_TTS_WAV_BYTES:
                    raise TTSError("Cached audio exceeds the allowed size.")
                cached = audio_path.read_bytes()
                sample_rate, duration = _wav_metadata(cached)
                return AudioArtifact(audio_path, cache_key, sample_rate, duration, True)
            except (OSError, TTSError) as exc:
                logger.warning("Discarding invalid cached TTS artifact %s: %s", audio_path, exc)
                try:
                    audio_path.unlink(missing_ok=True)
                except OSError as unlink_error:
                    raise TTSError(
                        "Could not remove a corrupt cached audio artifact."
                    ) from unlink_error

        try:
            generated = self.backend.synthesize_wav(text, profile)
        except TTSError:
            raise
        except Exception as exc:
            # Do not expose backend details or authentication material in notebook errors.
            raise TTSError(
                "The TTS backend failed. Check model access, runtime memory, and logs."
            ) from exc
        sample_rate, duration = _wav_metadata(generated)
        _atomic_write_bytes(audio_path, generated)
        return AudioArtifact(audio_path, cache_key, sample_rate, duration, False)
