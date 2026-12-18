"""Optional Rhubarb cue analysis and explicit, user-authored rig mapping.

This module emits a validated JSON timeline. It does not inspect a glTF rig,
apply an animation, or claim that Rhubarb's phonetic recognizer is accurate for
Hindi or Hinglish. The external CLI is never bundled or downloaded here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import Field, ValidationError, field_validator, model_validator

from studio_core.characters import CharacterStore
from studio_core.models import Character, StrictModel
from studio_core.speech_jobs import (
    SpeechJobError,
    SpeechJobService,
    SpeechJobStore,
    VerifiedSpeechAudio,
)
from studio_core.storage import ProjectStore, StorageError, atomic_write
from studio_core.tts import MAX_TTS_SECONDS, MAX_TTS_WAV_BYTES

RhubarbShape = Literal["A", "B", "C", "D", "E", "F", "G", "H", "X"]
RhubarbRecognizer = Literal["pocketSphinx", "phonetic"]
RigMode = Literal["morph_targets", "jaw", "static"]
LIPSYNC_SCHEMA_VERSION = 1
RIG_MAPPING_SCHEMA_VERSION = 1
MAX_RHUBARB_JSON_BYTES = 8 * 1024 * 1024
MAX_RHUBARB_CUES = 20_000
MAX_RIG_MAPPING_BYTES = 1024 * 1024
MAX_RIG_TARGETS = 9
MAX_TOOL_VERSION_BYTES = 4096
MAX_TOOL_ERROR_CHARS = 2000
MAX_RHUBARB_TIMEOUT_SECONDS = 300.0

# Heuristic jaw openness for an optional talking-head fallback. These are not
# model-derived values or validated animation curves; users may tune them.
DEFAULT_JAW_OPEN_BY_SHAPE: dict[str, float] = {
    "A": 0.04,
    "B": 0.12,
    "C": 0.38,
    "D": 0.82,
    "E": 0.24,
    "F": 0.14,
    "G": 0.22,
    "H": 0.40,
    "X": 0.0,
}


class LipSyncError(StorageError):
    """A Rhubarb analysis, timing document, or rig mapping is invalid."""


class NativeMouthCue(StrictModel):
    """One validated Rhubarb mouth-shape interval in seconds."""

    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    value: RhubarbShape

    @model_validator(mode="after")
    def positive_interval(self) -> NativeMouthCue:
        if self.end <= self.start:
            raise ValueError("Mouth-cue end must be after its start.")
        return self


class RhubarbAnalysis(StrictModel):
    """Rhubarb's native alphabetic cues plus tool and source-audio identity."""

    schema_version: Literal[1] = LIPSYNC_SCHEMA_VERSION
    source_audio_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    audio_duration_seconds: float = Field(gt=0, le=MAX_TTS_SECONDS, allow_inf_nan=False)
    rhubarb_duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    recognizer: RhubarbRecognizer
    tool_version: str = Field(min_length=1, max_length=MAX_TOOL_VERSION_BYTES)
    cues: list[NativeMouthCue] = Field(min_length=1, max_length=MAX_RHUBARB_CUES)

    @model_validator(mode="after")
    def cues_form_a_bounded_timeline(self) -> RhubarbAnalysis:
        if abs(self.rhubarb_duration_seconds - self.audio_duration_seconds) > 0.04:
            raise ValueError("Rhubarb duration does not match the selected WAV clip.")
        previous_end = 0.0
        for index, cue in enumerate(self.cues):
            if index == 0 and abs(cue.start) > 0.015:
                raise ValueError("Rhubarb cue timeline must start at zero seconds.")
            if index and abs(cue.start - previous_end) > 0.015:
                raise ValueError("Rhubarb cue intervals must be contiguous and non-overlapping.")
            if cue.end > self.audio_duration_seconds + 0.025:
                raise ValueError("Rhubarb cue extends beyond the selected WAV clip.")
            previous_end = cue.end
        if abs(previous_end - self.rhubarb_duration_seconds) > 0.015:
            raise ValueError("The final Rhubarb cue must end at the reported duration.")
        return self


class RigMapping(StrictModel):
    """A manual binding from Rhubarb shapes to one character's named controls."""

    schema_version: Literal[1] = RIG_MAPPING_SCHEMA_VERSION
    character_id: UUID
    asset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mode: RigMode
    morph_targets: dict[RhubarbShape, str] = Field(default_factory=dict)
    jaw_target: str | None = Field(default=None, max_length=200)
    jaw_open_by_shape: dict[RhubarbShape, float] = Field(
        default_factory=lambda: dict(DEFAULT_JAW_OPEN_BY_SHAPE)
    )

    @field_validator("morph_targets")
    @classmethod
    def clean_morph_target_names(cls, value: dict[str, str]) -> dict[str, str]:
        if len(value) > MAX_RIG_TARGETS:
            raise ValueError(f"At most {MAX_RIG_TARGETS} mouth-shape targets may be mapped.")
        result: dict[str, str] = {}
        for shape, target in value.items():
            target = target.strip()
            if not target or len(target) > 200 or any(ord(char) < 32 for char in target):
                raise ValueError(
                    "Morph-target names must be visible text of at most 200 characters."
                )
            result[shape] = target
        return result

    @field_validator("jaw_target")
    @classmethod
    def clean_jaw_target_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or any(ord(char) < 32 for char in value):
            raise ValueError("Jaw target must be a non-empty visible control name.")
        return value

    @field_validator("jaw_open_by_shape")
    @classmethod
    def validate_jaw_open_values(cls, value: dict[str, float]) -> dict[str, float]:
        for weight in value.values():
            if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
                raise ValueError("Jaw-open values must be finite numbers from 0.0 to 1.0.")
        return value

    @model_validator(mode="after")
    def fields_match_mapping_mode(self) -> RigMapping:
        if self.mode == "morph_targets":
            if not self.morph_targets:
                raise ValueError("Morph-target mode requires at least one explicit shape binding.")
            if self.jaw_target is not None:
                raise ValueError("Morph-target mode cannot also specify a jaw target.")
        elif self.mode == "jaw":
            if self.jaw_target is None:
                raise ValueError("Jaw mode requires the exact user-inspected jaw control name.")
            if self.morph_targets:
                raise ValueError("Jaw mode cannot also specify morph-target bindings.")
        else:
            if self.morph_targets or self.jaw_target is not None:
                raise ValueError("Static mode does not accept rig target bindings.")
        return self


class MappedMouthCue(StrictModel):
    """A downstream-friendly action; this is data only, not an applied animation."""

    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    rhubarb_shape: RhubarbShape
    action: Literal["morph_target", "jaw_open", "static"]
    target: str | None = Field(default=None, max_length=200)
    weight: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def action_fields_are_consistent(self) -> MappedMouthCue:
        if self.end <= self.start:
            raise ValueError("Mapped cue end must be after its start.")
        if self.action == "static" and (self.target is not None or self.weight is not None):
            raise ValueError("Static cues cannot carry a rig target or weight.")
        if self.action != "static" and (self.target is None or self.weight is None):
            raise ValueError("Animated cues require both a target and a weight.")
        return self


class LipSyncDocument(StrictModel):
    """Persisted timing-and-mapping JSON for a single generated speech segment."""

    schema_version: Literal[1] = LIPSYNC_SCHEMA_VERSION
    project_id: UUID
    job_id: UUID
    unit_id: str = Field(min_length=1, max_length=16)
    character_id: UUID
    character_name: str = Field(min_length=1, max_length=100)
    character_asset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_audio_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    audio_duration_seconds: float = Field(gt=0, le=MAX_TTS_SECONDS, allow_inf_nan=False)
    recognizer: RhubarbRecognizer
    rhubarb_version: str = Field(min_length=1, max_length=MAX_TOOL_VERSION_BYTES)
    rig_mode: RigMode
    rig_mapping_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    cues: list[MappedMouthCue] = Field(min_length=1, max_length=MAX_RHUBARB_CUES)
    static_fallback_cues: int = Field(ge=0, le=MAX_RHUBARB_CUES)

    @model_validator(mode="after")
    def unit_id_matches_coordinates(self) -> LipSyncDocument:
        if self.unit_id.count(":") != 1:
            raise ValueError("Lip-sync unit ID must contain line and segment coordinates.")
        line_number, segment_number = self.unit_id.split(":", maxsplit=1)
        if not line_number.isdecimal() or not segment_number.isdecimal():
            raise ValueError("Lip-sync unit ID must contain positive line and segment numbers.")
        if int(line_number) < 1 or int(segment_number) < 1:
            raise ValueError("Lip-sync unit coordinates must be positive.")
        return self


def _json_object_no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON contains a duplicate object key: {key!r}.")
        result[key] = value
    return result


def _reject_nonfinite_json(value: str) -> None:
    raise ValueError(f"JSON contains a non-finite number: {value}.")


def parse_json_object(raw: str, *, label: str) -> dict[str, object]:
    """Parse a bounded JSON object, rejecting duplicate keys and NaN/Infinity."""
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > MAX_RIG_MAPPING_BYTES:
        raise LipSyncError(f"{label} must fit within {MAX_RIG_MAPPING_BYTES:,} UTF-8 bytes.")
    try:
        result = json.loads(
            raw,
            object_pairs_hook=_json_object_no_duplicates,
            parse_constant=_reject_nonfinite_json,
        )
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise LipSyncError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(result, dict):
        raise LipSyncError(f"{label} must be a JSON object.")
    return result


def parse_rhubarb_json(
    content: bytes,
    *,
    audio_duration_seconds: float,
    source_audio_sha256: str,
    recognizer: RhubarbRecognizer,
    tool_version: str,
) -> RhubarbAnalysis:
    """Validate the documented Rhubarb JSON format and normalize cue timing."""
    if not isinstance(content, bytes) or not content or len(content) > MAX_RHUBARB_JSON_BYTES:
        raise LipSyncError("Rhubarb JSON is empty or exceeds the configured size limit.")
    try:
        text = content.decode("utf-8")
        data = json.loads(
            text,
            object_pairs_hook=_json_object_no_duplicates,
            parse_constant=_reject_nonfinite_json,
        )
    except (UnicodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise LipSyncError(f"Rhubarb did not return valid UTF-8 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LipSyncError("Rhubarb JSON root must be an object.")
    metadata = data.get("metadata")
    raw_cues = data.get("mouthCues")
    if not isinstance(metadata, dict) or not isinstance(raw_cues, list):
        raise LipSyncError("Rhubarb JSON must contain metadata and a mouthCues array.")
    if not raw_cues or len(raw_cues) > MAX_RHUBARB_CUES:
        raise LipSyncError(f"Rhubarb must return 1 to {MAX_RHUBARB_CUES:,} mouth cues.")
    rhubarb_duration = metadata.get("duration")
    if (
        isinstance(rhubarb_duration, bool)
        or not isinstance(rhubarb_duration, (int, float))
        or not math.isfinite(float(rhubarb_duration))
        or float(rhubarb_duration) <= 0
    ):
        raise LipSyncError("Rhubarb metadata contains an invalid audio duration.")
    native: list[NativeMouthCue] = []
    try:
        for raw_cue in raw_cues:
            if not isinstance(raw_cue, dict):
                raise LipSyncError("Every Rhubarb mouth cue must be a JSON object.")
            start, end, value = raw_cue.get("start"), raw_cue.get("end"), raw_cue.get("value")
            for label, number in (("start", start), ("end", end)):
                if (
                    isinstance(number, bool)
                    or not isinstance(number, (int, float))
                    or not math.isfinite(float(number))
                ):
                    raise LipSyncError(f"Rhubarb cue has an invalid {label} time.")
            native.append(NativeMouthCue(start=float(start), end=float(end), value=value))
        return RhubarbAnalysis(
            source_audio_sha256=source_audio_sha256,
            audio_duration_seconds=audio_duration_seconds,
            rhubarb_duration_seconds=float(rhubarb_duration),
            recognizer=recognizer,
            tool_version=tool_version,
            cues=native,
        )
    except LipSyncError:
        raise
    except ValidationError as exc:
        messages = "; ".join(error["msg"] for error in exc.errors(include_url=False))
        raise LipSyncError(f"Rhubarb cue timeline is invalid: {messages[:500]}") from exc
    except ValueError as exc:
        raise LipSyncError(f"Rhubarb cue timeline is invalid: {exc}") from exc


@dataclass(frozen=True)
class RhubarbRunResult:
    """Validated process output before cue JSON parsing."""

    tool_version: str
    json_bytes: bytes


class RhubarbRunner:
    """Invoke a separately installed, user-trusted Rhubarb CLI without a shell."""

    def __init__(self, settings_root: Path, executable: str, timeout_seconds: float = 180.0):
        if not isinstance(executable, str) or not executable.strip() or "\x00" in executable:
            raise LipSyncError("Enter a Rhubarb executable name or absolute path.")
        if (
            not math.isfinite(timeout_seconds)
            or not 1.0 <= timeout_seconds <= MAX_RHUBARB_TIMEOUT_SECONDS
        ):
            raise LipSyncError(
                f"Rhubarb timeout must be from 1 to {MAX_RHUBARB_TIMEOUT_SECONDS:g} seconds."
            )
        self.settings_root = Path(settings_root)
        self.executable = executable.strip()
        self.timeout_seconds = timeout_seconds

    def _resolve_executable(self) -> str:
        executable_path: str | None
        if os.sep in self.executable or (os.altsep and os.altsep in self.executable):
            candidate = Path(self.executable).expanduser()
            try:
                resolved = candidate.resolve(strict=True)
            except OSError as exc:
                raise LipSyncError("Rhubarb executable was not found at the entered path.") from exc
            executable_path = str(resolved)
        else:
            executable_path = shutil.which(self.executable)
        if executable_path is None:
            raise LipSyncError(
                "Rhubarb was not found. Install a trusted Rhubarb Lip Sync release and enter its "
                "executable name or full path."
            )
        candidate_path = Path(executable_path)
        if not candidate_path.is_file() or not os.access(candidate_path, os.X_OK):
            raise LipSyncError("The selected Rhubarb path is not an executable file.")
        return str(candidate_path)

    @staticmethod
    def _run_command(
        command: list[str], *, timeout: float, label: str, cwd: Path
    ) -> subprocess.CompletedProcess[bytes]:
        try:
            result = subprocess.run(
                command,
                cwd=cwd,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                shell=False,
            )
        except FileNotFoundError as exc:
            raise LipSyncError("Rhubarb executable disappeared before it could run.") from exc
        except PermissionError as exc:
            raise LipSyncError("The selected Rhubarb executable could not be launched.") from exc
        except subprocess.TimeoutExpired as exc:
            raise LipSyncError(f"Rhubarb exceeded the {timeout:g}-second {label} timeout.") from exc
        except OSError as exc:
            raise LipSyncError(f"Could not start Rhubarb: {exc}") from exc
        if (
            len(result.stdout) > MAX_RHUBARB_JSON_BYTES
            or len(result.stderr) > MAX_TOOL_VERSION_BYTES
        ):
            raise LipSyncError("Rhubarb emitted more console output than the configured limit.")
        return result

    def analyze(
        self,
        audio_path: Path,
        *,
        recognizer: RhubarbRecognizer,
        dialog_text: str | None = None,
    ) -> RhubarbRunResult:
        """Run the CLI with bounded paths/timeout; JSON goes to a private temp file."""
        if recognizer not in {"pocketSphinx", "phonetic"}:
            raise LipSyncError(
                "Choose the English PocketSphinx or language-independent phonetic recognizer."
            )
        if dialog_text is not None and (
            not isinstance(dialog_text, str) or len(dialog_text) > 1500 or "\x00" in dialog_text
        ):
            raise LipSyncError("Optional dialog hint must be at most 1,500 characters.")
        root = self.settings_root
        try:
            if root.is_symlink():
                raise LipSyncError("Rhubarb temporary storage must not be a symbolic link.")
            root.mkdir(parents=True, exist_ok=True)
            resolved_root = root.resolve(strict=True)
            if not resolved_root.is_dir():
                raise LipSyncError("Rhubarb temporary storage must be a directory.")
        except LipSyncError:
            raise
        except OSError as exc:
            raise LipSyncError("Could not prepare temporary Rhubarb storage.") from exc

        executable = self._resolve_executable()
        with tempfile.TemporaryDirectory(prefix=".rhubarb-", dir=resolved_root) as temporary:
            working_dir = Path(temporary)
            version_result = self._run_command(
                [executable, "--version"],
                timeout=min(10.0, self.timeout_seconds),
                label="version-check",
                cwd=working_dir,
            )
            version_bytes = version_result.stdout + version_result.stderr
            if version_result.returncode != 0 or not version_bytes.strip():
                raise LipSyncError("Rhubarb version check failed; verify the selected executable.")
            if len(version_bytes) > MAX_TOOL_VERSION_BYTES:
                raise LipSyncError("Rhubarb version output exceeds the configured limit.")
            version = version_bytes.decode("utf-8", errors="replace").strip()

            output_path = working_dir / "rhubarb-output.json"
            command = [
                executable,
                "--quiet",
                "--exportFormat",
                "json",
                "--recognizer",
                recognizer,
                "--output",
                str(output_path),
            ]
            if dialog_text is not None:
                dialog_path = working_dir / "dialog.txt"
                dialog_path.write_text(dialog_text, encoding="utf-8")
                command.extend(["--dialogFile", str(dialog_path)])
            command.append(str(Path(audio_path).resolve(strict=True)))
            result = self._run_command(
                command,
                timeout=self.timeout_seconds,
                label="analysis",
                cwd=working_dir,
            )
            if result.returncode != 0:
                detail = result.stderr.decode("utf-8", errors="replace").strip()
                if not detail:
                    detail = f"process exited with code {result.returncode}"
                raise LipSyncError(f"Rhubarb analysis failed: {detail[:MAX_TOOL_ERROR_CHARS]}")
            try:
                if output_path.is_symlink() or not output_path.is_file():
                    raise LipSyncError("Rhubarb did not create a regular JSON output file.")
                if output_path.stat().st_size > MAX_RHUBARB_JSON_BYTES:
                    raise LipSyncError("Rhubarb JSON output exceeds the configured size limit.")
                json_bytes = output_path.read_bytes()
            except LipSyncError:
                raise
            except OSError as exc:
                raise LipSyncError("Could not read Rhubarb's JSON output.") from exc
            return RhubarbRunResult(tool_version=version, json_bytes=json_bytes)


@dataclass(frozen=True)
class SavedLipSyncArtifact:
    """Persisted cue document returned to the notebook."""

    path: Path
    document: LipSyncDocument


class RigMappingStore:
    """Versioned, per-character explicit rig mappings beside the character manifest."""

    def __init__(self, characters: CharacterStore):
        self.characters = characters
        self.settings = characters.settings

    def _path(self, character_id: UUID | str, *, create: bool) -> tuple[Character, Path]:
        character = self.characters.load(character_id)
        library = self.settings.characters_dir
        character_dir = self.characters.character_dir(character.id)
        try:
            if library.is_symlink() or character_dir.is_symlink():
                raise LipSyncError("Character rig-mapping paths must not contain symbolic links.")
            library_root = library.resolve(strict=True)
            character_root = character_dir.resolve(strict=True)
            character_root.relative_to(library_root)
            mapping_dir = character_dir / "lipsync"
            if mapping_dir.is_symlink():
                raise LipSyncError(
                    "Character lip-sync mapping directory must not be a symbolic link."
                )
            if create:
                mapping_dir.mkdir(parents=False, exist_ok=True)
            elif not mapping_dir.exists():
                return character, mapping_dir / "rig-map.json"
            mapping_dir.resolve(strict=True).relative_to(character_root)
            path = mapping_dir / "rig-map.json"
            if path.is_symlink():
                raise LipSyncError("Character rig-map file must not be a symbolic link.")
            return character, path
        except LipSyncError:
            raise
        except (OSError, ValueError) as exc:
            raise LipSyncError("Could not access the character rig mapping safely.") from exc

    def load(self, character_id: UUID | str) -> RigMapping | None:
        character, path = self._path(character_id, create=False)
        try:
            if not path.exists():
                return None
            if path.stat().st_size > MAX_RIG_MAPPING_BYTES:
                raise LipSyncError("Character rig mapping exceeds the configured size limit.")
            data = parse_json_object(
                path.read_text(encoding="utf-8"), label="Character rig mapping"
            )
            mapping = RigMapping.model_validate(data)
        except LipSyncError:
            raise
        except (OSError, UnicodeError, ValidationError, RecursionError) as exc:
            raise LipSyncError("Character rig mapping is invalid or unreadable.") from exc
        if mapping.character_id != character.id or mapping.asset_sha256 != character.asset_sha256:
            raise LipSyncError(
                "Rig mapping does not match this character asset. Inspect and save a fresh mapping."
            )
        return mapping

    def save(self, mapping: RigMapping) -> RigMapping:
        character, path = self._path(mapping.character_id, create=True)
        if mapping.asset_sha256 != character.asset_sha256:
            raise LipSyncError("Rig mapping asset hash differs from the selected character asset.")
        try:
            atomic_write(path, mapping.model_dump_json(indent=2) + "\n")
        except StorageError as exc:
            raise LipSyncError(f"Could not save character rig mapping: {exc}") from exc
        return mapping


class LipSyncDocumentStore:
    """Persist one validated JSON cue document below its speech job directory."""

    def __init__(self, projects: ProjectStore, jobs: SpeechJobStore):
        self.projects = projects
        self.jobs = jobs

    def save(self, document: LipSyncDocument) -> Path:
        job_dir = self.jobs.job_directory(document.project_id, document.job_id)
        plan = self.jobs.load_plan(document.project_id, document.job_id)
        matching_units = [unit for unit in plan.units if unit.unit_id == document.unit_id]
        if len(matching_units) != 1 or matching_units[0].character_id != document.character_id:
            raise LipSyncError("Lip-sync document does not match the immutable speech-job plan.")
        directory = job_dir / "lipsync"
        try:
            if directory.is_symlink():
                raise LipSyncError("Speech-job lip-sync directory must not be a symbolic link.")
            directory.mkdir(parents=False, exist_ok=True)
            directory.resolve(strict=True).relative_to(job_dir.resolve(strict=True))
            unit = matching_units[0]
            destination = directory / f"line-{unit.line_number}-segment-{unit.segment_number}.json"
            if destination.is_symlink():
                raise LipSyncError("Speech-job lip-sync output must not be a symbolic link.")
            atomic_write(destination, document.model_dump_json(indent=2) + "\n")
            return destination
        except LipSyncError:
            raise
        except (OSError, ValueError, StorageError) as exc:
            raise LipSyncError("Could not save lip-sync cues below the speech job.") from exc


def _validate_audio_file(path: Path, data_root: Path) -> tuple[float, str]:
    """Require a bounded PCM WAV that resolves to a regular file under DATA_DIR."""
    root = Path(data_root)
    candidate = Path(path)
    try:
        if root.is_symlink():
            raise LipSyncError("DATA_DIR must not be a symbolic link during lip-sync analysis.")
        root_abs = Path(os.path.abspath(root))
        candidate_abs = Path(os.path.abspath(candidate.expanduser()))
        relative = candidate_abs.relative_to(root_abs)
        current = root_abs
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise LipSyncError("Speech audio path must not contain symbolic links.")
        root_real = root.resolve(strict=True)
        candidate_real = candidate_abs.resolve(strict=True)
        candidate_real.relative_to(root_real)
        if not candidate_real.is_file() or candidate_real.stat().st_size > MAX_TTS_WAV_BYTES:
            raise LipSyncError(
                "Speech WAV is missing, not a regular file, or exceeds the size limit."
            )
        with wave.open(str(candidate_real), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            frame_count = wav_file.getnframes()
        if channels not in {1, 2} or sample_width not in {1, 2, 3, 4}:
            raise LipSyncError(
                "Selected speech WAV uses an unsupported channel count or sample width."
            )
        if not 8000 <= sample_rate <= 192000 or frame_count <= 0:
            raise LipSyncError("Selected speech WAV has invalid PCM sample metadata.")
        duration = frame_count / sample_rate
        if duration > MAX_TTS_SECONDS:
            raise LipSyncError(f"Selected speech WAV exceeds the {MAX_TTS_SECONDS:g}-second limit.")
        digest = hashlib.sha256()
        with candidate_real.open("rb") as audio_file:
            for chunk in iter(lambda: audio_file.read(1024 * 1024), b""):
                digest.update(chunk)
        return duration, digest.hexdigest()
    except LipSyncError:
        raise
    except (OSError, ValueError, wave.Error, EOFError) as exc:
        raise LipSyncError("Selected speech audio is not a safe, valid PCM WAV file.") from exc


def _mapped_cues(
    analysis: RhubarbAnalysis, mapping: RigMapping
) -> tuple[list[MappedMouthCue], int]:
    result: list[MappedMouthCue] = []
    static_count = 0
    for cue in analysis.cues:
        if mapping.mode == "morph_targets":
            target = mapping.morph_targets.get(cue.value)
            if target is None:
                action, weight = "static", None
                static_count += 1
            else:
                action, weight = "morph_target", 1.0
        elif mapping.mode == "jaw":
            action = "jaw_open"
            target = mapping.jaw_target
            weight = mapping.jaw_open_by_shape.get(cue.value, DEFAULT_JAW_OPEN_BY_SHAPE[cue.value])
        else:
            action, target, weight = "static", None, None
            static_count += 1
        result.append(
            MappedMouthCue(
                start=cue.start,
                end=cue.end,
                rhubarb_shape=cue.value,
                action=action,
                target=target,
                weight=weight,
            )
        )
    return result, static_count


class LipSyncService:
    """Analyze a completed speech-job WAV, map cues, and persist an interchange JSON."""

    def __init__(
        self,
        projects: ProjectStore,
        characters: CharacterStore,
        speech_jobs: SpeechJobService,
        *,
        runner_factory: Callable[..., RhubarbRunner] = RhubarbRunner,
    ) -> None:
        self.projects = projects
        self.characters = characters
        self.speech_jobs = speech_jobs
        self.settings = projects.settings
        self.mapping_store = RigMappingStore(characters)
        self.document_store = LipSyncDocumentStore(projects, speech_jobs.store)
        self.runner_factory = runner_factory

    def _selected_unit(
        self, project_id: UUID | str, job_id: UUID | str, unit_id: str
    ) -> VerifiedSpeechAudio:
        try:
            return self.speech_jobs.get_verified_completed_audio(project_id, job_id, unit_id)
        except SpeechJobError as exc:
            raise LipSyncError(
                f"Could not load the selected completed speech segment: {exc}"
            ) from exc

    def load_mapping(self, character_id: UUID | str) -> RigMapping | None:
        return self.mapping_store.load(character_id)

    def save_mapping(self, mapping: RigMapping) -> RigMapping:
        return self.mapping_store.save(mapping)

    def analyze_unit(
        self,
        project_id: UUID | str,
        job_id: UUID | str,
        unit_id: str,
        *,
        executable: str = "rhubarb",
        recognizer: RhubarbRecognizer = "phonetic",
        use_dialog_hint: bool = False,
    ) -> SavedLipSyncArtifact:
        """Generate a cue file for one completed WAV clip; no rig is modified."""
        if recognizer not in {"pocketSphinx", "phonetic"}:
            raise LipSyncError(
                "Choose the English PocketSphinx or language-independent phonetic recognizer."
            )
        audio = self._selected_unit(project_id, job_id, unit_id)
        unit = audio.unit
        character = self.characters.load(unit.character_id)
        if character.id != unit.character_id:
            raise LipSyncError("Speech segment character does not match the character library.")
        duration, audio_hash = _validate_audio_file(audio.path, self.settings.data_dir)
        if audio.checkpoint.artifact_sha256 != audio_hash:
            raise LipSyncError("Speech audio hash differs from the completed job checkpoint.")
        mapping = self.mapping_store.load(character.id)
        mapping_was_saved = mapping is not None
        if mapping is None:
            mapping = RigMapping(
                character_id=character.id,
                asset_sha256=character.asset_sha256,
                mode="static",
            )
        if self.settings.cache_dir.is_symlink():
            raise LipSyncError("Rhubarb temporary storage must not be a symbolic link.")
        runner = self.runner_factory(
            self.settings.cache_dir,
            executable=executable,
        )
        try:
            with tempfile.TemporaryDirectory(
                prefix=".lipsync-input-", dir=self.settings.cache_dir
            ) as temporary:
                audio_snapshot = Path(temporary) / "speech.wav"
                shutil.copyfile(audio.path, audio_snapshot)
                snapshot_duration, snapshot_hash = _validate_audio_file(
                    audio_snapshot, self.settings.data_dir
                )
                if snapshot_hash != audio_hash or abs(snapshot_duration - duration) > 1e-9:
                    raise LipSyncError(
                        "Speech WAV changed while preparing the Rhubarb input snapshot."
                    )
                run = runner.analyze(
                    audio_snapshot,
                    recognizer=recognizer,
                    dialog_text=unit.text if use_dialog_hint else None,
                )
                _, post_analysis_hash = _validate_audio_file(audio_snapshot, self.settings.data_dir)
                if post_analysis_hash != audio_hash:
                    raise LipSyncError(
                        "Speech WAV changed during Rhubarb analysis; cues discarded."
                    )
        except LipSyncError:
            raise
        except OSError as exc:
            raise LipSyncError(
                "Could not create or clean up a private speech-audio snapshot."
            ) from exc
        analysis = parse_rhubarb_json(
            run.json_bytes,
            audio_duration_seconds=duration,
            source_audio_sha256=audio_hash,
            recognizer=recognizer,
            tool_version=run.tool_version,
        )
        mapped, static_count = _mapped_cues(analysis, mapping)
        mapping_json = mapping.model_dump_json(exclude={"character_id"})
        mapping_hash = hashlib.sha256(mapping_json.encode("utf-8")).hexdigest()
        document = LipSyncDocument(
            project_id=UUID(str(project_id)),
            job_id=UUID(str(job_id)),
            unit_id=unit.unit_id,
            character_id=character.id,
            character_name=character.name,
            character_asset_sha256=character.asset_sha256,
            source_audio_sha256=audio_hash,
            audio_duration_seconds=duration,
            recognizer=recognizer,
            rhubarb_version=analysis.tool_version,
            rig_mode=mapping.mode,
            rig_mapping_sha256=mapping_hash if mapping_was_saved else None,
            cues=mapped,
            static_fallback_cues=static_count,
        )
        output_path = self.document_store.save(document)
        return SavedLipSyncArtifact(path=output_path, document=document)
