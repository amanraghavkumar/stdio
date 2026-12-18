"""Persistent, checkpointed TTS jobs for saved project scripts.

Jobs synthesize one bounded speech segment at a time. The project script and
selected character voices are snapshotted at queue time; generated WAVs remain
in the existing content-addressed TTS cache, while an append-only per-job
manifest makes completion recoverable after a runtime interruption.
"""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Literal
from uuid import UUID, uuid4

from pydantic import Field, ValidationError, model_validator

from studio_core.characters import CharacterStore
from studio_core.limits import MAX_SPEECH_JOB_UNITS, MAX_SPEECH_SEGMENT_CHARS
from studio_core.models import Job, StrictModel, VoiceProfile, utcnow
from studio_core.scripts import validate_script
from studio_core.storage import ProjectStore, StorageError, atomic_write
from studio_core.tts import (
    MAX_TTS_SECONDS,
    MAX_TTS_WAV_BYTES,
    AudioArtifact,
    TTSService,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - Colab/Linux uses fcntl; process lock remains as fallback.
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)
JOB_PLAN_SCHEMA_VERSION = 1
MAX_JOB_DOCUMENT_BYTES = 64 * 1024 * 1024
MAX_JOB_MANIFEST_BYTES = 64 * 1024 * 1024


class SpeechJobError(StorageError):
    """A speech job cannot be created, loaded, or executed safely."""


class SpeechJobNotFound(SpeechJobError):
    """The requested job does not exist in the selected project."""


class JobBusyError(SpeechJobError):
    """Another speech job writer currently owns the DATA_DIR job lock."""


class SpeechUnitPlan(StrictModel):
    """One immutable, bounded TTS request in a queued script snapshot."""

    unit_id: str = Field(min_length=1, max_length=16)
    line_number: int = Field(ge=1)
    segment_number: int = Field(ge=1)
    character_id: UUID
    text: str = Field(min_length=1, max_length=MAX_SPEECH_SEGMENT_CHARS)

    @model_validator(mode="after")
    def unit_id_matches_coordinates(self) -> SpeechUnitPlan:
        if self.unit_id != f"{self.line_number}:{self.segment_number}":
            raise ValueError("Speech unit ID must match its source line and segment.")
        return self


class SpeechJobPlan(StrictModel):
    """Immutable inputs needed to resume a job without reading mutable project state."""

    schema_version: Literal[1] = JOB_PLAN_SCHEMA_VERSION
    job_id: UUID
    project_id: UUID
    script_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    backend_cache_identity: str = Field(min_length=1, max_length=2000)
    units: list[SpeechUnitPlan] = Field(min_length=1, max_length=MAX_SPEECH_JOB_UNITS)
    voice_profiles: dict[str, VoiceProfile]
    character_names: dict[str, str]

    @model_validator(mode="after")
    def plan_references_are_consistent(self) -> SpeechJobPlan:
        unit_ids = [unit.unit_id for unit in self.units]
        if len(unit_ids) != len(set(unit_ids)):
            raise ValueError("Speech job unit IDs must be unique.")
        for unit in self.units:
            character_key = str(unit.character_id)
            if character_key not in self.voice_profiles:
                raise ValueError("Every speech unit must have a snapshotted character voice.")
            if character_key not in self.character_names:
                raise ValueError("Every speech unit must have a snapshotted character name.")
        return self


class SpeechJobCheckpoint(StrictModel):
    """Latest durable outcome for a single segment; entries append to audio_manifest.jsonl."""

    job_id: UUID
    unit_id: str = Field(min_length=1, max_length=16)
    line_number: int = Field(ge=1)
    segment_number: int = Field(ge=1)
    character_id: UUID
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal["completed", "failed"]
    attempt: int = Field(ge=1)
    recorded_at: datetime = Field(default_factory=utcnow)
    cache_key: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    artifact_path: str | None = Field(default=None, max_length=2000)
    artifact_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    sample_rate: int | None = Field(default=None, ge=8000, le=192000)
    duration_seconds: float | None = Field(default=None, gt=0, le=MAX_TTS_SECONDS)
    cache_hit: bool | None = None
    error: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def checkpoint_fields_match_status(self) -> SpeechJobCheckpoint:
        if self.unit_id != f"{self.line_number}:{self.segment_number}":
            raise ValueError("Checkpoint unit ID must match its source line and segment.")
        if self.status == "completed":
            if any(
                value is None
                for value in (
                    self.cache_key,
                    self.artifact_path,
                    self.artifact_sha256,
                    self.sample_rate,
                    self.duration_seconds,
                    self.cache_hit,
                )
            ):
                raise ValueError("Completed speech checkpoints require a complete audio manifest.")
            _validate_relative_artifact_path(self.artifact_path or "")
            if self.error is not None:
                raise ValueError("Completed speech checkpoints cannot include an error.")
        else:
            if not self.error:
                raise ValueError("Failed speech checkpoints require an error message.")
            if any(
                value is not None
                for value in (
                    self.cache_key,
                    self.artifact_path,
                    self.artifact_sha256,
                    self.sample_rate,
                    self.duration_seconds,
                    self.cache_hit,
                )
            ):
                raise ValueError("Failed speech checkpoints cannot reference a completed artifact.")
        return self


@dataclass(frozen=True)
class SpeechAudioUnit:
    """A completed segment reference; the WAV hash is checked when requested."""

    unit: SpeechUnitPlan
    checkpoint: SpeechJobCheckpoint


@dataclass(frozen=True)
class VerifiedSpeechAudio:
    """One completed WAV returned only after its artifact hash and path are checked."""

    unit: SpeechUnitPlan
    checkpoint: SpeechJobCheckpoint
    path: Path


def _validate_relative_artifact_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    raw_parts = value.split("/")
    if (
        not value
        or "\\" in value
        or "\x00" in value
        or ":" in value
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in raw_parts)
    ):
        raise ValueError("Audio manifest paths must be safe DATA_DIR-relative paths.")
    return path


def _parse_uuid(value: UUID | str, message: str) -> UUID:
    try:
        return UUID(str(value))
    except (ValueError, TypeError, AttributeError) as exc:
        raise SpeechJobError(message) from exc


_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()
_FLOCK_WARNING_EMITTED = False


def _thread_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve(strict=False))
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.Lock())


class SpeechJobStore:
    """Atomic job metadata plus an append-only, per-segment audio manifest."""

    def __init__(self, projects: ProjectStore):
        self.projects = projects
        self.settings = projects.settings
        try:
            self.settings.initialise()
        except OSError as exc:
            raise SpeechJobError(f"Could not initialise speech-job storage: {exc}") from exc

    def _project_jobs_dir(self, project_id: UUID | str, *, create: bool) -> Path:
        project_uuid = _parse_uuid(project_id, "Invalid project ID.")
        self.projects.load(project_uuid)
        project_dir = self.projects.project_path(project_uuid)
        if project_dir.is_symlink():
            raise SpeechJobError("Project directory must not be a symbolic link.")
        try:
            project_root = project_dir.resolve(strict=True)
            project_root.relative_to(self.settings.projects_dir.resolve(strict=True))
            jobs_dir = project_dir / "jobs"
            if jobs_dir.is_symlink():
                raise SpeechJobError("Project speech-jobs directory must not be a symbolic link.")
            if create:
                jobs_dir.mkdir(parents=False, exist_ok=True)
            elif not jobs_dir.exists():
                return jobs_dir
            jobs_dir.resolve(strict=True).relative_to(project_root)
            return jobs_dir
        except SpeechJobError:
            raise
        except (OSError, ValueError) as exc:
            raise SpeechJobError(
                "Could not access the project's speech-job directory safely."
            ) from exc

    def _job_dir(
        self,
        project_id: UUID | str,
        job_id: UUID | str,
        *,
        create: bool = False,
    ) -> Path:
        project_uuid = _parse_uuid(project_id, "Invalid project ID.")
        job_uuid = _parse_uuid(job_id, "Invalid speech job ID.")
        jobs_dir = self._project_jobs_dir(project_uuid, create=create)
        job_dir = jobs_dir / str(job_uuid)
        if job_dir.is_symlink():
            raise SpeechJobError("Speech-job directory must not be a symbolic link.")
        try:
            if create:
                job_dir.mkdir(parents=False, exist_ok=False)
            elif not job_dir.is_dir():
                raise SpeechJobNotFound("Speech job not found in this project.")
            job_dir.resolve(strict=True).relative_to(jobs_dir.resolve(strict=True))
        except SpeechJobNotFound:
            raise
        except FileExistsError as exc:
            raise SpeechJobError("Speech job ID already exists.") from exc
        except (OSError, ValueError) as exc:
            raise SpeechJobError("Could not access the speech-job directory safely.") from exc
        return job_dir

    def job_directory(self, project_id: UUID | str, job_id: UUID | str) -> Path:
        """Return an existing, verified speech-job directory for adjacent artifacts."""
        return self._job_dir(project_id, job_id)

    @staticmethod
    def _read_model(path: Path, model_type: type[Job] | type[SpeechJobPlan], label: str):
        if path.is_symlink():
            raise SpeechJobError(f"{label} must not be a symbolic link.")
        try:
            if path.stat().st_size > MAX_JOB_DOCUMENT_BYTES:
                raise SpeechJobError(f"{label} exceeds the allowed size.")
            content = path.read_text(encoding="utf-8")
        except SpeechJobError:
            raise
        except FileNotFoundError as exc:
            raise SpeechJobNotFound(
                f"{label} is missing; this job cannot be resumed safely."
            ) from exc
        except (OSError, UnicodeError) as exc:
            raise SpeechJobError(f"Could not read {label}: {exc}") from exc
        try:
            return model_type.model_validate_json(content)
        except ValidationError as exc:
            raise SpeechJobError(f"Invalid {label}: {exc}") from exc

    def create(self, job: Job, plan: SpeechJobPlan) -> Job:
        if job.status != "pending" or job.completed_units or job.failed_units:
            raise SpeechJobError("New speech jobs must start in the pending state.")
        if (
            job.id != plan.job_id
            or job.project_id != plan.project_id
            or job.total_units != len(plan.units)
            or job.script_sha256 != plan.script_sha256
            or job.backend_cache_identity != plan.backend_cache_identity
        ):
            raise SpeechJobError("Speech job metadata does not match its immutable plan.")
        job_dir = self._job_dir(job.project_id, job.id, create=True)
        created_files: list[Path] = []
        try:
            plan_path = job_dir / "plan.json"
            atomic_write(plan_path, plan.model_dump_json(indent=2) + "\n")
            created_files.append(plan_path)
            manifest_path = job_dir / "audio_manifest.jsonl"
            atomic_write(manifest_path, "")
            created_files.append(manifest_path)
            job_path = job_dir / "job.json"
            atomic_write(job_path, job.model_dump_json(indent=2) + "\n")
            created_files.append(job_path)
        except Exception:
            for path in created_files:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not clean incomplete speech-job file %s", path)
            try:
                job_dir.rmdir()
            except OSError:
                logger.warning("Could not remove incomplete speech-job directory %s", job_dir)
            raise
        return job

    def load(self, project_id: UUID | str, job_id: UUID | str) -> Job:
        project_uuid = _parse_uuid(project_id, "Invalid project ID.")
        job_uuid = _parse_uuid(job_id, "Invalid speech job ID.")
        job_dir = self._job_dir(project_uuid, job_uuid)
        job = self._read_model(job_dir / "job.json", Job, "speech-job metadata")
        if job.id != job_uuid or job.project_id != project_uuid:
            raise SpeechJobError("Speech-job IDs do not match their directory.")
        return job

    def load_plan(self, project_id: UUID | str, job_id: UUID | str) -> SpeechJobPlan:
        job_dir = self._job_dir(project_id, job_id)
        plan = self._read_model(job_dir / "plan.json", SpeechJobPlan, "speech-job plan")
        if str(plan.project_id) != str(project_id) or str(plan.job_id) != str(job_id):
            raise SpeechJobError("Speech-job plan IDs do not match their directory.")
        return plan

    def save(self, job: Job) -> Job:
        job_dir = self._job_dir(job.project_id, job.id)
        job_path = job_dir / "job.json"
        if job_path.is_symlink():
            raise SpeechJobError("Speech-job metadata must not be a symbolic link.")
        validated = Job.model_validate(job.model_copy(update={"updated_at": utcnow()}).model_dump())
        atomic_write(job_path, validated.model_dump_json(indent=2) + "\n")
        return validated

    def list(self, project_id: UUID | str) -> list[Job]:
        jobs_dir = self._project_jobs_dir(project_id, create=False)
        if not jobs_dir.exists():
            return []
        result: list[Job] = []
        try:
            entries = sorted(jobs_dir.iterdir())
        except OSError as exc:
            raise SpeechJobError(f"Could not list speech jobs: {exc}") from exc
        for entry in entries:
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            try:
                result.append(self.load(project_id, entry.name))
            except SpeechJobError as exc:
                logger.warning("Skipping unreadable speech job %s: %s", entry, exc)
        return sorted(result, key=lambda item: (item.created_at, str(item.id)))

    def _manifest_path(self, project_id: UUID | str, job_id: UUID | str) -> Path:
        return self._job_dir(project_id, job_id) / "audio_manifest.jsonl"

    def read_checkpoints(
        self, project_id: UUID | str, job_id: UUID | str
    ) -> dict[str, SpeechJobCheckpoint]:
        path = self._manifest_path(project_id, job_id)
        if path.is_symlink():
            raise SpeechJobError("Audio manifest must not be a symbolic link.")
        try:
            if not path.exists():
                raise SpeechJobNotFound(
                    "Audio manifest is missing; this job cannot be resumed safely."
                )
            if path.stat().st_size > MAX_JOB_MANIFEST_BYTES:
                raise SpeechJobError("Audio manifest exceeds the allowed size.")
            content = path.read_bytes()
        except SpeechJobError:
            raise
        except OSError as exc:
            raise SpeechJobError(f"Could not read the audio manifest: {exc}") from exc

        checkpoints: dict[str, SpeechJobCheckpoint] = {}
        lines = content.splitlines()
        for index, raw_line in enumerate(lines):
            try:
                checkpoint = SpeechJobCheckpoint.model_validate_json(raw_line)
            except ValidationError as exc:
                if index == len(lines) - 1:
                    # A kernel stop during append can leave only the last record partial.
                    logger.warning(
                        "Ignoring an incomplete trailing audio-manifest record in %s", path
                    )
                    break
                raise SpeechJobError(
                    f"Audio manifest record {index + 1} is invalid; the job cannot be resumed safely."
                ) from exc
            if str(checkpoint.job_id) != str(job_id):
                raise SpeechJobError("Audio manifest contains a record for a different job.")
            checkpoints[checkpoint.unit_id] = checkpoint
        return checkpoints

    def append_checkpoint(self, project_id: UUID | str, checkpoint: SpeechJobCheckpoint) -> None:
        path = self._manifest_path(project_id, checkpoint.job_id)
        if path.is_symlink():
            raise SpeechJobError("Audio manifest must not be a symbolic link.")
        payload = (checkpoint.model_dump_json() + "\n").encode("utf-8")
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        try:
            if path.exists() and path.stat().st_size + len(payload) > MAX_JOB_MANIFEST_BYTES:
                raise SpeechJobError("Audio manifest reached the configured size limit.")
            fd = os.open(path, flags, 0o600)
            try:
                view = memoryview(payload)
                while view:
                    written = os.write(fd, view)
                    if written <= 0:
                        raise OSError("Short write to the audio manifest.")
                    view = view[written:]
                os.fsync(fd)
            finally:
                os.close(fd)
        except SpeechJobError:
            raise
        except OSError as exc:
            raise SpeechJobError(f"Could not checkpoint generated audio: {exc}") from exc

    def _cancel_path(self, project_id: UUID | str, job_id: UUID | str) -> Path:
        return self._job_dir(project_id, job_id) / "cancel.request"

    def request_cancel(self, project_id: UUID | str, job_id: UUID | str) -> None:
        path = self._cancel_path(project_id, job_id)
        if path.is_symlink():
            raise SpeechJobError("Speech-job cancellation marker must not be a symbolic link.")
        atomic_write(path, "cancel\n")

    def is_cancel_requested(self, project_id: UUID | str, job_id: UUID | str) -> bool:
        path = self._cancel_path(project_id, job_id)
        if path.is_symlink():
            raise SpeechJobError("Speech-job cancellation marker must not be a symbolic link.")
        return path.is_file()

    def clear_cancel_request(self, project_id: UUID | str, job_id: UUID | str) -> None:
        path = self._cancel_path(project_id, job_id)
        if path.is_symlink():
            raise SpeechJobError("Speech-job cancellation marker must not be a symbolic link.")
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise SpeechJobError("Could not clear the speech-job cancellation request.") from exc

    @contextmanager
    def writer_lock(self) -> Iterator[None]:
        """Allow one speech-job writer per DATA_DIR, with an OS lock where supported."""
        global _FLOCK_WARNING_EMITTED
        lock_path = self.settings.data_dir / ".speech-jobs.lock"
        if lock_path.is_symlink():
            raise SpeechJobError("Speech-job lock file must not be a symbolic link.")
        thread_lock = _thread_lock_for(lock_path)
        if not thread_lock.acquire(blocking=False):
            raise JobBusyError(
                "Another speech job is active in this notebook. Let it finish or cancel it first."
            )
        fd: int | None = None
        flock_acquired = False
        try:
            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            try:
                fd = os.open(lock_path, flags, 0o600)
            except OSError as exc:
                raise SpeechJobError("Could not open the DATA_DIR speech-job lock.") from exc
            if fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    flock_acquired = True
                except OSError as exc:
                    if exc.errno in {errno.EACCES, errno.EAGAIN}:
                        raise JobBusyError(
                            "Another notebook/runtime is writing speech jobs in this DATA_DIR. "
                            "Use one runtime for this Drive folder."
                        ) from exc
                    unsupported = {
                        errno.ENOSYS,
                        errno.ENOTSUP,
                        errno.EOPNOTSUPP,
                        errno.ENOLCK,
                        errno.EINVAL,
                    }
                    if exc.errno not in unsupported:
                        raise SpeechJobError(
                            "Could not acquire the DATA_DIR speech-job lock."
                        ) from exc
                    if not _FLOCK_WARNING_EMITTED:
                        logger.warning(
                            "Filesystem does not support flock for speech jobs; only the "
                            "current Python process is protected. Do not use multiple runtimes."
                        )
                        _FLOCK_WARNING_EMITTED = True
            yield
        finally:
            if fd is not None:
                if flock_acquired and fcntl is not None:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        logger.warning("Could not release the speech-job OS lock cleanly.")
                try:
                    os.close(fd)
                except OSError:
                    logger.warning("Could not close the speech-job lock file cleanly.")
            thread_lock.release()


class SpeechJobService:
    """Create, run, cancel and recover notebook-first speech jobs."""

    def __init__(
        self,
        projects: ProjectStore,
        characters: CharacterStore,
        tts_provider: TTSService | Callable[[], TTSService],
    ) -> None:
        self.projects = projects
        self.characters = characters
        self.store = SpeechJobStore(projects)
        self._tts_provider = tts_provider
        self._tts_instance: TTSService | None = None

    def _tts(self) -> TTSService:
        if self._tts_instance is not None:
            return self._tts_instance
        if isinstance(self._tts_provider, TTSService):
            self._tts_instance = self._tts_provider
        else:
            self._tts_instance = self._tts_provider()
        return self._tts_instance

    @staticmethod
    def _script_hash(source: str) -> str:
        return hashlib.sha256(source.encode("utf-8")).hexdigest()

    def create(self, project_id: UUID | str) -> Job:
        """Queue a snapshot of a valid saved script and every speaker's saved voice."""
        project = self.projects.load(project_id)
        attached = self.characters.list_project_characters(project.id)
        validation = validate_script(project.script, attached)
        if not validation.valid or list(validation.lines) != project.script_lines:
            raise SpeechJobError(
                "Save a valid script against the project's current attached characters before "
                "queueing speech."
            )
        if not project.script_lines:
            raise SpeechJobError("Save at least one dialogue line before queueing speech.")

        tts = self._tts()
        tts.validate_runtime_dependencies()
        backend_identity = tts.cache_identity
        characters_by_id = {str(character.id): character for character in attached}
        voice_profiles: dict[str, VoiceProfile] = {}
        character_names: dict[str, str] = {}
        units: list[SpeechUnitPlan] = []
        for line in project.script_lines:
            character_key = str(line.character_id)
            character = characters_by_id.get(character_key)
            if character is None:
                raise SpeechJobError(
                    f"Script line {line.line_number} refers to a character no longer attached."
                )
            if character.voice is None:
                raise SpeechJobError(
                    f"Save a selected voice for {character.name} before queueing speech."
                )
            tts.validate_profile(character.voice)
            voice_profiles[character_key] = character.voice.model_copy(deep=True)
            character_names[character_key] = character.name
            for segment in line.segments:
                unit_id = f"{line.line_number}:{segment.segment_number}"
                units.append(
                    SpeechUnitPlan(
                        unit_id=unit_id,
                        line_number=line.line_number,
                        segment_number=segment.segment_number,
                        character_id=line.character_id,
                        text=segment.text,
                    )
                )
        if not units or len(units) > MAX_SPEECH_JOB_UNITS:
            raise SpeechJobError(
                f"Speech job must contain between 1 and {MAX_SPEECH_JOB_UNITS:,} bounded clips."
            )

        job_id = uuid4()
        script_sha256 = self._script_hash(project.script)
        plan = SpeechJobPlan(
            job_id=job_id,
            project_id=project.id,
            script_sha256=script_sha256,
            backend_cache_identity=backend_identity,
            units=units,
            voice_profiles=voice_profiles,
            character_names=character_names,
        )
        job = Job(
            id=job_id,
            project_id=project.id,
            status="pending",
            stage="queued",
            completed_units=0,
            failed_units=0,
            total_units=len(units),
            script_sha256=script_sha256,
            backend_cache_identity=backend_identity,
        )
        return self.store.create(job, plan)

    def _load_plan_and_events(
        self, project_id: UUID | str, job_id: UUID | str
    ) -> tuple[Job, SpeechJobPlan, dict[str, SpeechJobCheckpoint]]:
        job = self.store.load(project_id, job_id)
        plan = self.store.load_plan(project_id, job_id)
        if (
            plan.job_id != job.id
            or plan.project_id != job.project_id
            or plan.script_sha256 != job.script_sha256
            or plan.backend_cache_identity != job.backend_cache_identity
            or job.total_units != len(plan.units)
        ):
            raise SpeechJobError("Speech-job metadata no longer matches its immutable plan.")
        checkpoints = self.store.read_checkpoints(project_id, job_id)
        known_units = {unit.unit_id: unit for unit in plan.units}
        for unit_id, checkpoint in checkpoints.items():
            unit = known_units.get(unit_id)
            if unit is None or (
                checkpoint.line_number != unit.line_number
                or checkpoint.segment_number != unit.segment_number
                or checkpoint.character_id != unit.character_id
                or checkpoint.text_sha256 != self._script_hash(unit.text)
            ):
                raise SpeechJobError("Audio manifest records do not match the immutable job plan.")
        return job, plan, checkpoints

    def _artifact_path(self, relative_path: str) -> Path:
        relative = _validate_relative_artifact_path(relative_path)
        root = self.store.settings.data_dir.resolve(strict=True)
        path = root.joinpath(*relative.parts)
        current = root
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise SpeechJobError("Audio manifest artifact path contains a symbolic link.")
        resolved = path.resolve(strict=True)
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise SpeechJobError("Audio manifest artifact escaped DATA_DIR.") from exc
        return resolved

    @staticmethod
    def _hash_file(path: Path) -> str | None:
        try:
            size = path.stat().st_size
            if size <= 0 or size > MAX_TTS_WAV_BYTES:
                return None
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
        except OSError:
            return None

    def _checkpoint_is_valid(self, checkpoint: SpeechJobCheckpoint) -> bool:
        if checkpoint.status != "completed" or not checkpoint.artifact_path:
            return False
        try:
            artifact_path = self._artifact_path(checkpoint.artifact_path)
        except (SpeechJobError, OSError, ValueError):
            return False
        return self._hash_file(artifact_path) == checkpoint.artifact_sha256

    def _counts(
        self,
        plan: SpeechJobPlan,
        checkpoints: dict[str, SpeechJobCheckpoint],
    ) -> tuple[set[str], set[str]]:
        completed: set[str] = set()
        failed: set[str] = set()
        for unit in plan.units:
            checkpoint = checkpoints.get(unit.unit_id)
            if checkpoint is None:
                continue
            if checkpoint.status == "completed" and self._checkpoint_is_valid(checkpoint):
                completed.add(unit.unit_id)
            elif checkpoint.status == "failed":
                failed.add(unit.unit_id)
        return completed, failed

    def get(self, project_id: UUID | str, job_id: UUID | str) -> Job:
        """Load the small persisted progress record; recovery reconciles stale counters."""
        return self.store.load(project_id, job_id)

    def list(self, project_id: UUID | str) -> list[Job]:
        """List job metadata without re-hashing every cached audio artifact."""
        return self.store.list(project_id)

    def list_completed_audio_units(
        self, project_id: UUID | str, job_id: UUID | str
    ) -> list[SpeechAudioUnit]:
        """List completed checkpoint references without hashing every WAV in a large job."""
        _, plan, checkpoints = self._load_plan_and_events(project_id, job_id)
        return [
            SpeechAudioUnit(unit=unit, checkpoint=checkpoints[unit.unit_id])
            for unit in plan.units
            if unit.unit_id in checkpoints and checkpoints[unit.unit_id].status == "completed"
        ]

    def get_verified_completed_audio(
        self, project_id: UUID | str, job_id: UUID | str, unit_id: str
    ) -> VerifiedSpeechAudio:
        """Return one completed WAV only after rechecking its manifest hash and path."""
        _, plan, checkpoints = self._load_plan_and_events(project_id, job_id)
        unit = next((item for item in plan.units if item.unit_id == unit_id), None)
        if unit is None:
            raise SpeechJobError("Selected segment is not part of this speech job.")
        checkpoint = checkpoints.get(unit_id)
        if checkpoint is None or checkpoint.status != "completed" or not checkpoint.artifact_path:
            raise SpeechJobError("Selected segment does not have a completed audio checkpoint.")
        if not self._checkpoint_is_valid(checkpoint):
            raise SpeechJobError(
                "Selected speech audio is missing or failed its checkpoint hash check."
            )
        return VerifiedSpeechAudio(
            unit=unit,
            checkpoint=checkpoint,
            path=self._artifact_path(checkpoint.artifact_path),
        )

    def get_completed_audio_path(
        self, project_id: UUID | str, job_id: UUID | str, unit_id: str
    ) -> Path:
        """Convenience wrapper returning the checked WAV path for one completed segment."""
        return self.get_verified_completed_audio(project_id, job_id, unit_id).path

    def _notify(self, callback: Callable[[Job], None] | None, job: Job) -> None:
        if callback is None:
            return
        try:
            callback(job)
        except Exception:
            logger.exception("Speech-job progress callback failed; synthesis will continue.")

    def _mark_interrupted_locked(self, job: Job, plan: SpeechJobPlan) -> Job:
        checkpoints = self.store.read_checkpoints(job.project_id, job.id)
        completed, failed = self._counts(plan, checkpoints)
        interrupted = job.model_copy(
            update={
                "status": "interrupted",
                "stage": "interrupted; saved clips are checkpointed",
                "completed_units": len(completed),
                "failed_units": len(failed),
                "error": "The previous runtime stopped before this job finished. Resume to continue "
                "from the audio manifest.",
                "updated_at": utcnow(),
            }
        )
        return self.store.save(interrupted)

    def recover_interrupted(self, project_id: UUID | str | None = None) -> list[Job]:
        """Convert stale `running` records to `interrupted` after acquiring the writer lock."""
        recovered: list[Job] = []
        try:
            with self.store.writer_lock():
                projects = (
                    [self.projects.load(project_id)]
                    if project_id is not None
                    else self.projects.list_projects()
                )
                for project in projects:
                    for job in self.store.list(project.id):
                        if job.status != "running":
                            continue
                        try:
                            _, plan, _ = self._load_plan_and_events(project.id, job.id)
                            recovered.append(self._mark_interrupted_locked(job, plan))
                        except SpeechJobError as exc:
                            logger.warning("Could not recover speech job %s: %s", job.id, exc)
        except JobBusyError:
            return []
        return recovered

    def _set_cancelled(
        self,
        job: Job,
        plan: SpeechJobPlan,
        checkpoints: dict[str, SpeechJobCheckpoint],
        completed: set[str] | None = None,
        failed: set[str] | None = None,
    ) -> Job:
        if completed is None or failed is None:
            completed, failed = self._counts(plan, checkpoints)
        cancelled = job.model_copy(
            update={
                "status": "cancelled",
                "stage": "cancelled between speech segments",
                "completed_units": len(completed),
                "failed_units": len(failed),
                "error": None,
                "updated_at": utcnow(),
            }
        )
        saved = self.store.save(cancelled)
        self.store.clear_cancel_request(job.project_id, job.id)
        return saved

    def cancel(self, project_id: UUID | str, job_id: UUID | str) -> Job:
        """Request cancellation; active synthesis stops safely at the next segment boundary."""
        job = self.store.load(project_id, job_id)
        if job.status in {"completed", "failed"}:
            return self.get(project_id, job_id)
        self.store.request_cancel(project_id, job_id)
        try:
            with self.store.writer_lock():
                job, plan, checkpoints = self._load_plan_and_events(project_id, job_id)
                if job.status in {"completed", "failed"}:
                    self.store.clear_cancel_request(project_id, job_id)
                    return self.get(project_id, job_id)
                return self._set_cancelled(job, plan, checkpoints)
        except JobBusyError:
            # The running worker owns the lock and will persist cancellation at its next checkpoint.
            return self.store.load(project_id, job_id)

    def _completed_checkpoint(
        self,
        job: Job,
        unit: SpeechUnitPlan,
        attempt: int,
        artifact: AudioArtifact,
    ) -> SpeechJobCheckpoint:
        data_root = self.store.settings.data_dir.resolve(strict=True)
        if artifact.path.is_symlink():
            raise SpeechJobError("Generated TTS artifact must not be a symbolic link.")
        try:
            artifact_path = artifact.path.resolve(strict=True)
            artifact_path.relative_to(data_root)
        except (OSError, ValueError) as exc:
            raise SpeechJobError("Generated TTS artifact must be stored beneath DATA_DIR.") from exc
        digest = self._hash_file(artifact_path)
        if digest is None:
            raise SpeechJobError(
                "Generated TTS artifact is missing, empty, or too large to checkpoint."
            )
        relative = artifact_path.relative_to(data_root).as_posix()
        return SpeechJobCheckpoint(
            job_id=job.id,
            unit_id=unit.unit_id,
            line_number=unit.line_number,
            segment_number=unit.segment_number,
            character_id=unit.character_id,
            text_sha256=self._script_hash(unit.text),
            status="completed",
            attempt=attempt,
            cache_key=artifact.cache_key,
            artifact_path=relative,
            artifact_sha256=digest,
            sample_rate=artifact.sample_rate,
            duration_seconds=artifact.duration_seconds,
            cache_hit=artifact.cache_hit,
        )

    @staticmethod
    def _failure_message(error: Exception) -> str:
        if isinstance(error, StorageError):
            message = str(error).strip()
            if message:
                return message[:1000]
        return (
            "The TTS clip could not be generated or verified. Check model access, runtime memory, "
            "and DATA_DIR storage, then retry."
        )

    def _execute(
        self,
        project_id: UUID | str,
        job_id: UUID | str,
        *,
        mode: Literal["start", "resume", "retry"],
        progress: Callable[[Job], None] | None = None,
    ) -> Job:
        with self.store.writer_lock():
            job, plan, checkpoints = self._load_plan_and_events(project_id, job_id)
            if job.status == "running":
                job = self._mark_interrupted_locked(job, plan)
                if mode != "resume":
                    raise SpeechJobError("This job was interrupted; use Resume to continue it.")
            if mode == "start" and job.status != "pending":
                raise SpeechJobError("Only a pending speech job can be started.")
            if mode == "resume" and job.status not in {"pending", "cancelled", "interrupted"}:
                raise SpeechJobError(
                    "Only a pending, cancelled, or interrupted job can be resumed."
                )
            if mode == "retry" and job.status != "failed":
                raise SpeechJobError("Retry is available only for a failed speech job.")

            tts = self._tts()
            if tts.cache_identity != plan.backend_cache_identity:
                raise SpeechJobError(
                    "The active TTS runtime identity differs from this job's snapshot. Resume with "
                    "the same pinned runtime; outputs from different runtimes will not be mixed."
                )
            self.store.clear_cancel_request(project_id, job_id)
            completed, failed = self._counts(plan, checkpoints)
            job = self.store.save(
                job.model_copy(
                    update={
                        "status": "running",
                        "stage": "starting speech segments",
                        "completed_units": len(completed),
                        "failed_units": len(failed),
                        "error": None,
                        "updated_at": utcnow(),
                    }
                )
            )
            self._notify(progress, job)

            for unit in plan.units:
                if self.store.is_cancel_requested(project_id, job_id):
                    return self._set_cancelled(job, plan, checkpoints, completed, failed)
                previous = checkpoints.get(unit.unit_id)
                if previous is not None and previous.status == "completed":
                    if self._checkpoint_is_valid(previous):
                        continue
                attempt = (previous.attempt if previous is not None else 0) + 1
                stage = f"generating line {unit.line_number}, segment {unit.segment_number}"
                job = self.store.save(
                    job.model_copy(update={"stage": stage, "updated_at": utcnow()})
                )
                self._notify(progress, job)
                profile = plan.voice_profiles[str(unit.character_id)]
                try:
                    artifact = tts.synthesize(unit.character_id, unit.text, profile)
                    if (
                        previous is not None
                        and previous.status == "completed"
                        and previous.cache_key == artifact.cache_key
                        and artifact.cache_hit
                        and self._hash_file(artifact.path) != previous.artifact_sha256
                    ):
                        # TTSService validates WAV structure, but a validly encoded file could
                        # still have changed since the job checkpoint. Never bless that mutation.
                        tts.discard_cached_artifact(artifact.cache_key)
                        artifact = tts.synthesize(unit.character_id, unit.text, profile)
                    checkpoint = self._completed_checkpoint(job, unit, attempt, artifact)
                except Exception as exc:
                    error = self._failure_message(exc)
                    failure = SpeechJobCheckpoint(
                        job_id=job.id,
                        unit_id=unit.unit_id,
                        line_number=unit.line_number,
                        segment_number=unit.segment_number,
                        character_id=unit.character_id,
                        text_sha256=self._script_hash(unit.text),
                        status="failed",
                        attempt=attempt,
                        error=error,
                    )
                    self.store.append_checkpoint(project_id, failure)
                    checkpoints[unit.unit_id] = failure
                    completed.discard(unit.unit_id)
                    failed.add(unit.unit_id)
                    job = self.store.save(
                        job.model_copy(
                            update={
                                "status": "failed",
                                "stage": f"failed at line {unit.line_number}, segment "
                                f"{unit.segment_number}",
                                "completed_units": len(completed),
                                "failed_units": len(failed),
                                "error": error,
                                "updated_at": utcnow(),
                            }
                        )
                    )
                    self.store.clear_cancel_request(project_id, job_id)
                    self._notify(progress, job)
                    return job

                # TTS cache write precedes this fsynced event. If interrupted in between,
                # resume reuses the exact cache key and then repairs the missing manifest row.
                self.store.append_checkpoint(project_id, checkpoint)
                checkpoints[unit.unit_id] = checkpoint
                completed.add(unit.unit_id)
                failed.discard(unit.unit_id)
                job = self.store.save(
                    job.model_copy(
                        update={
                            "completed_units": len(completed),
                            "failed_units": len(failed),
                            "stage": f"saved line {unit.line_number}, segment "
                            f"{unit.segment_number}",
                            "updated_at": utcnow(),
                        }
                    )
                )
                self._notify(progress, job)

            job = self.store.save(
                job.model_copy(
                    update={
                        "status": "completed",
                        "stage": "completed",
                        "completed_units": len(completed),
                        "failed_units": len(failed),
                        "error": None,
                        "updated_at": utcnow(),
                    }
                )
            )
            self.store.clear_cancel_request(project_id, job_id)
            self._notify(progress, job)
            return job

    def run(
        self,
        project_id: UUID | str,
        job_id: UUID | str,
        *,
        progress: Callable[[Job], None] | None = None,
    ) -> Job:
        """Start a pending job synchronously; notebook adapters may run this in a worker thread."""
        return self._execute(project_id, job_id, mode="start", progress=progress)

    def resume(
        self,
        project_id: UUID | str,
        job_id: UUID | str,
        *,
        progress: Callable[[Job], None] | None = None,
    ) -> Job:
        """Continue a cancelled/interrupted job from its last valid manifest checkpoints."""
        return self._execute(project_id, job_id, mode="resume", progress=progress)

    def retry(
        self,
        project_id: UUID | str,
        job_id: UUID | str,
        *,
        progress: Callable[[Job], None] | None = None,
    ) -> Job:
        """Retry the failed segment of a job while retaining completed segment artifacts."""
        return self._execute(project_id, job_id, mode="retry", progress=progress)
