from __future__ import annotations

import hashlib
import json
import struct
import wave
from io import BytesIO
from pathlib import Path

import pytest

from studio_core.characters import CharacterStore
from studio_core.config import Settings
from studio_core.models import Job, VoiceProfile
from studio_core.scripts import ScriptService
from studio_core.speech_jobs import (
    JobBusyError,
    SpeechJobError,
    SpeechJobService,
)
from studio_core.storage import ProjectStore
from studio_core.tts import TTSService, TTSError


def _minimal_glb() -> bytes:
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
    engine_id = "mock-speech"
    model_id = "tests/mock-speech"
    model_revision = "test-rev-1"
    cache_identity = "mock-speech/python-test-runtime-v1"

    def __init__(self) -> None:
        self.calls: list[tuple[str, VoiceProfile]] = []
        self.fail_text_once: set[str] = set()

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        self.calls.append((text, profile))
        if text in self.fail_text_once:
            self.fail_text_once.remove(text)
            raise RuntimeError("mock transient generation error")
        return _wav()


def _setup(tmp_path: Path, script: str = "Actor: hello"):
    settings = Settings(tmp_path / "drive-data")
    projects = ProjectStore(settings)
    characters = CharacterStore(settings, projects)
    project = projects.create("Speech job test")
    character = characters.add_character(
        name="Actor", upload_name="actor.glb", content=_minimal_glb()
    )
    project = characters.attach(project.id, character.id)
    backend = FakeBackend()
    tts = TTSService(settings, characters, backend)
    profile = VoiceProfile(
        engine=backend.engine_id,
        language="hi",
        description="A clear, close Hindi voice.",
        speaker_name="Mock actor",
        seed=42,
        settings={"temperature": 1.0},
        model_revision=backend.model_revision,
    )
    tts.save_voice(character.id, profile)
    ScriptService(projects, characters).save(project.id, script)
    service = SpeechJobService(projects, characters, tts)
    return settings, projects, characters, project, character, backend, tts, service, profile


def _long_script() -> str:
    long_dialogue = "hello world. " * 130
    return f"Actor: {long_dialogue}\nActor: second line."


def test_job_creation_snapshots_segments_and_selected_voice(tmp_path: Path) -> None:
    (
        _,
        projects,
        characters,
        project,
        character,
        _,
        _,
        service,
        profile,
    ) = _setup(tmp_path, _long_script())
    job = service.create(project.id)
    plan = service.store.load_plan(project.id, job.id)

    assert job.status == "pending"
    assert job.completed_units == 0
    assert job.total_units == len(plan.units) == 3
    assert {unit.character_id for unit in plan.units} == {character.id}
    assert all(len(unit.text) <= 1500 for unit in plan.units)
    assert plan.voice_profiles[str(character.id)] == profile
    assert plan.script_sha256 == job.script_sha256
    assert plan.backend_cache_identity == job.backend_cache_identity
    assert plan.character_names[str(character.id)] == "Actor"

    # A queued plan is immutable even if the project or selected voice later changes.
    characters.save_voice_profile(
        character.id,
        profile.model_copy(update={"seed": 99}),
    )
    updated = projects.load(project.id)
    updated.script = "Actor: later edit"
    ScriptService(projects, characters).save(project.id, updated.script)
    reopened_plan = service.store.load_plan(project.id, job.id)
    assert reopened_plan.units == plan.units
    assert reopened_plan.voice_profiles[str(character.id)].seed == 42
    current_script = projects.load(project.id).script
    assert reopened_plan.script_sha256 != hashlib.sha256(current_script.encode("utf-8")).hexdigest()


def test_job_generates_one_cached_wav_per_segment_and_checkpoints_progress(
    tmp_path: Path,
) -> None:
    settings, _, _, project, _, backend, _, service, _ = _setup(tmp_path, _long_script())
    job = service.create(project.id)
    progress: list[Job] = []

    completed = service.run(project.id, job.id, progress=progress.append)
    checkpoints = service.store.read_checkpoints(project.id, job.id)

    assert completed.status == "completed"
    assert completed.completed_units == completed.total_units == 3
    assert completed.failed_units == 0
    assert len(backend.calls) == 3
    assert progress[0].status == "running"
    assert progress[-1].status == "completed"
    assert len(checkpoints) == 3
    for checkpoint in checkpoints.values():
        assert checkpoint.status == "completed"
        assert checkpoint.cache_key is not None
        assert checkpoint.artifact_path is not None
        path = settings.data_dir / checkpoint.artifact_path
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checkpoint.artifact_sha256
        assert path.read_bytes().startswith(b"RIFF")

    # A second job with identical inputs reuses the same TTS cache without model calls.
    second = service.create(project.id)
    second_done = service.run(project.id, second.id)
    assert second_done.status == "completed"
    assert len(backend.calls) == 3
    assert all(
        checkpoint.cache_hit
        for checkpoint in service.store.read_checkpoints(project.id, second.id).values()
    )


def test_failed_job_retries_only_the_unfinished_segment(tmp_path: Path) -> None:
    script = "Actor: first clip\nActor: fail once"
    _, _, _, project, _, backend, _, service, _ = _setup(tmp_path, script)
    backend.fail_text_once.add("fail once")
    job = service.create(project.id)

    failed = service.run(project.id, job.id)
    assert failed.status == "failed"
    assert failed.completed_units == 1
    assert failed.failed_units == 1
    assert len(backend.calls) == 2

    retried = service.retry(project.id, job.id)
    assert retried.status == "completed"
    assert retried.completed_units == 2
    assert retried.failed_units == 0
    assert len(backend.calls) == 3
    assert [text for text, _ in backend.calls] == ["first clip", "fail once", "fail once"]
    latest = service.store.read_checkpoints(project.id, job.id)
    assert {item.status for item in latest.values()} == {"completed"}
    assert latest["1:1"].attempt == 1
    assert latest["2:1"].attempt == 2


def test_cancel_stops_between_segments_and_resume_continues(tmp_path: Path) -> None:
    _, _, _, project, _, backend, _, service, _ = _setup(tmp_path, _long_script())
    job = service.create(project.id)
    requested = False

    def cancel_after_one_clip(progress: Job) -> None:
        nonlocal requested
        if progress.status == "running" and progress.completed_units == 1 and not requested:
            requested = True
            service.cancel(project.id, job.id)

    cancelled = service.run(project.id, job.id, progress=cancel_after_one_clip)
    assert cancelled.status == "cancelled"
    assert cancelled.completed_units == 1
    assert len(backend.calls) == 1
    assert not service.store.is_cancel_requested(project.id, job.id)

    resumed = service.resume(project.id, job.id)
    assert resumed.status == "completed"
    assert resumed.completed_units == 3
    assert len(backend.calls) == 3


def test_interruption_recovery_marks_job_and_resume_uses_checkpoints(tmp_path: Path) -> None:
    script = "Actor: first clip\nActor: fail once"
    _, _, _, project, _, backend, _, service, _ = _setup(tmp_path, script)
    backend.fail_text_once.add("fail once")
    job = service.create(project.id)
    failed = service.run(project.id, job.id)
    assert failed.status == "failed"

    # Model a runtime that disappeared after a checkpoint but before updating job.json.
    stale_running = Job.model_validate(
        failed.model_copy(
            update={
                "status": "running",
                "stage": "generating line 2, segment 1",
                "error": None,
            }
        ).model_dump()
    )
    service.store.save(stale_running)
    recovered = service.recover_interrupted(project.id)
    assert len(recovered) == 1
    assert recovered[0].status == "interrupted"
    assert recovered[0].completed_units == 1
    assert "Resume" in recovered[0].error

    resumed = service.resume(project.id, job.id)
    assert resumed.status == "completed"
    assert len(backend.calls) == 3  # The first clip is not regenerated.


def test_cache_write_before_manifest_survives_interruption_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, project, _, backend, _, service, _ = _setup(tmp_path, "Actor: cached clip")
    job = service.create(project.id)
    append = service.store.append_checkpoint

    def interrupt_after_tts(project_id, checkpoint):
        if checkpoint.status == "completed":
            raise KeyboardInterrupt("simulated kernel stop before manifest append")
        append(project_id, checkpoint)

    monkeypatch.setattr(service.store, "append_checkpoint", interrupt_after_tts)
    with pytest.raises(KeyboardInterrupt):
        service.run(project.id, job.id)
    assert len(backend.calls) == 1
    assert service.store.load(project.id, job.id).status == "running"
    assert service.store.read_checkpoints(project.id, job.id) == {}

    monkeypatch.setattr(service.store, "append_checkpoint", append)
    recovered = service.recover_interrupted(project.id)
    assert recovered[0].status == "interrupted"
    completed = service.resume(project.id, job.id)
    assert completed.status == "completed"
    assert len(backend.calls) == 1
    record = service.store.read_checkpoints(project.id, job.id)["1:1"]
    assert record.cache_hit is True


def test_job_preflight_rejects_unsaved_or_unvoiced_scripts(tmp_path: Path) -> None:
    settings = Settings(tmp_path / "drive-data")
    projects = ProjectStore(settings)
    characters = CharacterStore(settings, projects)
    project = projects.create("Needs voice")
    character = characters.add_character(
        name="Actor", upload_name="actor.glb", content=_minimal_glb()
    )
    project = characters.attach(project.id, character.id)
    backend = FakeBackend()
    service = SpeechJobService(
        projects,
        characters,
        TTSService(settings, characters, backend),
    )
    ScriptService(projects, characters).save(project.id, "Actor: hello")
    with pytest.raises(SpeechJobError, match="selected voice"):
        service.create(project.id)

    voice = VoiceProfile(
        engine=backend.engine_id,
        language="hi",
        description="A clear voice.",
        speaker_name="Actor",
        seed=42,
        model_revision=backend.model_revision,
    )
    characters.save_voice_profile(character.id, voice)
    stored = projects.load(project.id)
    stored.script_lines = []
    projects.save(stored)
    with pytest.raises(SpeechJobError, match="valid script"):
        service.create(project.id)


def test_queue_runs_lightweight_dependency_preflight_before_persisting(tmp_path: Path) -> None:
    _, _, _, project, _, backend, _, service, _ = _setup(tmp_path)

    def missing_dependencies() -> None:
        raise TTSError("Install the pinned optional TTS packages first.")

    backend.validate_runtime_dependencies = missing_dependencies  # type: ignore[attr-defined]
    with pytest.raises(TTSError, match="Install the pinned optional TTS packages"):
        service.create(project.id)
    assert service.store.list(project.id) == []


def test_runtime_identity_mismatch_and_single_writer_are_rejected(tmp_path: Path) -> None:
    _, _, _, project, _, backend, _, service, _ = _setup(tmp_path)
    job = service.create(project.id)
    backend.cache_identity = "different-runtime"
    with pytest.raises(SpeechJobError, match="identity differs"):
        service.run(project.id, job.id)
    assert service.store.load(project.id, job.id).status == "pending"

    backend.cache_identity = job.backend_cache_identity
    with service.store.writer_lock():
        with pytest.raises(JobBusyError):
            service.run(project.id, job.id)


def test_resume_regenerates_a_valid_wav_whose_checkpoint_hash_changed(tmp_path: Path) -> None:
    settings, _, _, project, _, backend, _, service, _ = _setup(tmp_path, "Actor: tamper check")
    job = service.create(project.id)
    completed = service.run(project.id, job.id)
    assert completed.status == "completed"
    first = service.store.read_checkpoints(project.id, job.id)["1:1"]
    artifact_path = settings.data_dir / first.artifact_path

    tampered = bytearray(artifact_path.read_bytes())
    tampered[-1] = 1  # Still a structurally valid PCM WAV, but no longer the checkpointed bytes.
    artifact_path.write_bytes(tampered)
    stale_running = Job.model_validate(
        completed.model_copy(
            update={"status": "running", "stage": "interrupted after audio tampering"}
        ).model_dump()
    )
    service.store.save(stale_running)
    assert service.recover_interrupted(project.id)[0].status == "interrupted"

    resumed = service.resume(project.id, job.id)
    assert resumed.status == "completed"
    assert len(backend.calls) == 2  # The changed-but-valid WAV is discarded and regenerated.
    latest = service.store.read_checkpoints(project.id, job.id)["1:1"]
    assert latest.attempt == 2
    assert latest.cache_hit is False
    assert hashlib.sha256(artifact_path.read_bytes()).hexdigest() == latest.artifact_sha256


def test_incomplete_trailing_manifest_record_is_ignored_for_recovery(tmp_path: Path) -> None:
    _, _, _, project, _, _, _, service, _ = _setup(tmp_path)
    job = service.create(project.id)
    manifest = service.store._manifest_path(project.id, job.id)
    manifest.write_bytes(b'{"partial":')
    assert service.store.read_checkpoints(project.id, job.id) == {}
