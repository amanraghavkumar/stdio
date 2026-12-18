from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import wave
from io import BytesIO
from pathlib import Path

import pytest

import studio_core.lipsync as lipsync
from studio_core.characters import CharacterStore
from studio_core.config import Settings
from studio_core.lipsync import (
    LipSyncError,
    LipSyncService,
    RhubarbRunResult,
    RhubarbRunner,
    RigMapping,
    RigMappingStore,
    parse_rhubarb_json,
)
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


def _wav(duration_seconds: float = 0.1) -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24000)
        wav_file.writeframes(b"\x00\x00" * round(24000 * duration_seconds))
    return output.getvalue()


def _rhubarb_json(cues: list[dict] | None = None) -> bytes:
    return json.dumps(
        {
            "metadata": {"soundFile": "input.wav", "duration": 0.1},
            "mouthCues": cues
            or [
                {"start": 0.0, "end": 0.02, "value": "X"},
                {"start": 0.02, "end": 0.08, "value": "D"},
                {"start": 0.08, "end": 0.1, "value": "X"},
            ],
        }
    ).encode("utf-8")


class FakeBackend:
    engine_id = "mock-speech"
    model_id = "tests/mock-speech"
    model_revision = "mock-rev-1"
    cache_identity = "tests/mock-speech-runtime-v1"

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        return _wav()


def _completed_job(tmp_path: Path):
    settings = Settings(tmp_path / "drive-data")
    projects = ProjectStore(settings)
    characters = CharacterStore(settings, projects)
    project = projects.create("Lip-sync test")
    character = characters.add_character(name="Actor", upload_name="actor.glb", content=_tiny_glb())
    project = characters.attach(project.id, character.id)
    backend = FakeBackend()
    tts = TTSService(settings, characters, backend)
    tts.save_voice(
        character.id,
        VoiceProfile(
            engine=backend.engine_id,
            language="en-IN",
            description="A synthetic mock voice.",
            speaker_name="Mock actor",
            seed=1,
            settings={"temperature": 1.0},
            model_revision=backend.model_revision,
        ),
    )
    ScriptService(projects, characters).save(project.id, "Actor: hello")
    speech_jobs = SpeechJobService(projects, characters, tts)
    job = speech_jobs.create(project.id)
    assert speech_jobs.run(project.id, job.id).status == "completed"
    return settings, projects, characters, project, character, speech_jobs, job


class FakeRhubarbRunner:
    calls: list[tuple[Path, str, str | None]] = []
    json_bytes = _rhubarb_json()

    def __init__(self, settings_root: Path, executable: str, timeout_seconds: float = 180):
        self.settings_root = settings_root
        self.executable = executable

    def analyze(self, audio_path: Path, *, recognizer: str, dialog_text: str | None = None):
        assert audio_path.is_file()
        assert ".lipsync-input-" in str(audio_path)
        self.calls.append((audio_path, recognizer, dialog_text))
        return RhubarbRunResult("Mock Rhubarb Lip Sync 1.14.0", self.json_bytes)


def test_parse_rhubarb_json_validates_and_normalizes_cue_timeline() -> None:
    analysis = parse_rhubarb_json(
        _rhubarb_json(),
        audio_duration_seconds=0.1,
        source_audio_sha256="a" * 64,
        recognizer="phonetic",
        tool_version="Rhubarb Lip Sync 1.14.0",
    )

    assert analysis.source_audio_sha256 == "a" * 64
    assert analysis.recognizer == "phonetic"
    assert [cue.value for cue in analysis.cues] == ["X", "D", "X"]
    assert analysis.cues[-1].end == 0.1


@pytest.mark.parametrize(
    "raw",
    [
        b'{"metadata":{"duration":0.1},"mouthCues":[]}',
        b'{"metadata":{"duration":0.1},"mouthCues":[{"start":0,"end":0.1,"value":"Q"}]}',
        b'{"metadata":{"duration":NaN},"mouthCues":[{"start":0,"end":0.1,"value":"X"}]}',
        b'{"metadata":{"duration":0.1,"duration":0.1},"mouthCues":[{"start":0,"end":0.1,"value":"X"}]}',
    ],
)
def test_parse_rhubarb_json_rejects_malformed_or_unsupported_data(raw: bytes) -> None:
    with pytest.raises(LipSyncError):
        parse_rhubarb_json(
            raw,
            audio_duration_seconds=0.1,
            source_audio_sha256="a" * 64,
            recognizer="phonetic",
            tool_version="mock",
        )


def test_parse_rhubarb_json_rejects_gaps_overlaps_and_duration_mismatch() -> None:
    gap = _rhubarb_json(
        [
            {"start": 0.0, "end": 0.04, "value": "X"},
            {"start": 0.06, "end": 0.1, "value": "D"},
        ]
    )
    with pytest.raises(LipSyncError, match="contiguous"):
        parse_rhubarb_json(
            gap,
            audio_duration_seconds=0.1,
            source_audio_sha256="a" * 64,
            recognizer="phonetic",
            tool_version="mock",
        )
    with pytest.raises(LipSyncError, match="duration"):
        parse_rhubarb_json(
            _rhubarb_json(),
            audio_duration_seconds=0.3,
            source_audio_sha256="a" * 64,
            recognizer="phonetic",
            tool_version="mock",
        )


def test_rhubarb_runner_uses_argv_no_shell_and_private_temp_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "trusted rhubarb"
    executable.write_text("test executable placeholder", encoding="utf-8")
    executable.chmod(0o700)
    audio = tmp_path / "speech clip.wav"
    audio.write_bytes(_wav())
    calls: list[tuple[list[str], dict]] = []
    output_contents: list[bytes] = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[-1] == "--version":
            return subprocess.CompletedProcess(command, 0, b"Rhubarb Lip Sync 1.14.0\n", b"")
        output_path = Path(command[command.index("--output") + 1])
        output_contents.append(_rhubarb_json())
        output_path.write_bytes(output_contents[-1])
        dialog_path = Path(command[command.index("--dialogFile") + 1])
        assert dialog_path.read_text(encoding="utf-8") == "Hello there."
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(lipsync.subprocess, "run", fake_run)
    runner = RhubarbRunner(tmp_path / "cache", str(executable))
    result = runner.analyze(audio, recognizer="pocketSphinx", dialog_text="Hello there.")

    assert result.tool_version == "Rhubarb Lip Sync 1.14.0"
    assert result.json_bytes == output_contents[0]
    assert len(calls) == 2
    assert all(call_kwargs["shell"] is False for _, call_kwargs in calls)
    assert calls[1][0][calls[1][0].index("--recognizer") + 1] == "pocketSphinx"
    assert str(audio.resolve()) == calls[1][0][-1]
    assert not Path(calls[1][0][calls[1][0].index("--output") + 1]).exists()


def test_rhubarb_runner_reports_timeout_and_missing_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "rhubarb"
    executable.write_text("stub", encoding="utf-8")
    executable.chmod(0o700)
    monkeypatch.setattr(lipsync.shutil, "which", lambda _: str(executable))

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(lipsync.subprocess, "run", timeout)
    audio = tmp_path / "speech.wav"
    audio.write_bytes(_wav())
    runner = RhubarbRunner(tmp_path / "cache", "rhubarb")
    with pytest.raises(LipSyncError, match="timeout"):
        runner.analyze(audio, recognizer="phonetic")

    monkeypatch.setattr(lipsync.shutil, "which", lambda _: None)
    with pytest.raises(LipSyncError, match="not found"):
        runner.analyze(audio, recognizer="phonetic")


def test_rig_mapping_store_roundtrip_and_asset_binding(tmp_path: Path) -> None:
    settings = Settings(tmp_path / "data")
    characters = CharacterStore(settings)
    character = characters.add_character(
        name="Mapping actor", upload_name="actor.glb", content=_tiny_glb()
    )
    store = RigMappingStore(characters)
    mapping = RigMapping(
        character_id=character.id,
        asset_sha256=character.asset_sha256,
        mode="morph_targets",
        morph_targets={"X": "Mouth_Rest", "D": "Mouth_Open"},
    )

    store.save(mapping)
    assert store.load(character.id) == mapping
    path = characters.character_dir(character.id) / "lipsync" / "rig-map.json"
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["asset_sha256"] = "b" * 64
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(LipSyncError, match="does not match"):
        store.load(character.id)


def test_rig_mapping_rejects_empty_or_invalid_targets() -> None:
    with pytest.raises(ValueError, match="at least one"):
        RigMapping(
            character_id="11111111-1111-4111-8111-111111111111",
            asset_sha256="a" * 64,
            mode="morph_targets",
            morph_targets={},
        )
    with pytest.raises(ValueError, match="Jaw mode requires"):
        RigMapping(
            character_id="11111111-1111-4111-8111-111111111111",
            asset_sha256="a" * 64,
            mode="jaw",
        )
    with pytest.raises(ValueError, match="0.0 to 1.0"):
        RigMapping(
            character_id="11111111-1111-4111-8111-111111111111",
            asset_sha256="a" * 64,
            mode="jaw",
            jaw_target="Jaw_Open",
            jaw_open_by_shape={"D": 2.0},
        )


def test_lipsync_service_saves_mapped_timeline_with_static_fallbacks(
    tmp_path: Path,
) -> None:
    _, projects, characters, project, character, speech_jobs, job = _completed_job(tmp_path)
    FakeRhubarbRunner.calls = []
    service = LipSyncService(projects, characters, speech_jobs, runner_factory=FakeRhubarbRunner)
    service.save_mapping(
        RigMapping(
            character_id=character.id,
            asset_sha256=character.asset_sha256,
            mode="morph_targets",
            morph_targets={"X": "Mouth_Rest", "D": "Mouth_Open"},
        )
    )

    artifact = service.analyze_unit(
        project.id,
        job.id,
        "1:1",
        executable="trusted-rhubarb",
        recognizer="phonetic",
        use_dialog_hint=False,
    )
    result = json.loads(artifact.path.read_text(encoding="utf-8"))

    assert artifact.path.is_file()
    assert artifact.path.parent == speech_jobs.store.job_directory(project.id, job.id) / "lipsync"
    assert result["rig_mode"] == "morph_targets"
    assert result["recognizer"] == "phonetic"
    assert result["static_fallback_cues"] == 0
    assert [cue["action"] for cue in result["cues"]] == [
        "morph_target",
        "morph_target",
        "morph_target",
    ]
    assert [cue["target"] for cue in result["cues"]] == [
        "Mouth_Rest",
        "Mouth_Open",
        "Mouth_Rest",
    ]
    assert (
        result["source_audio_sha256"]
        == hashlib.sha256(
            speech_jobs.get_completed_audio_path(project.id, job.id, "1:1").read_bytes()
        ).hexdigest()
    )
    assert FakeRhubarbRunner.calls[0][1:] == ("phonetic", None)


def test_missing_mapping_and_partial_mapping_use_static_fallback(tmp_path: Path) -> None:
    _, projects, characters, project, _, speech_jobs, job = _completed_job(tmp_path)
    service = LipSyncService(projects, characters, speech_jobs, runner_factory=FakeRhubarbRunner)
    FakeRhubarbRunner.calls = []

    no_map = service.analyze_unit(project.id, job.id, "1:1", recognizer="phonetic")
    assert no_map.document.rig_mode == "static"
    assert no_map.document.rig_mapping_sha256 is None
    assert no_map.document.static_fallback_cues == 3
    assert all(cue.action == "static" for cue in no_map.document.cues)

    character = characters.list_characters()[0]
    service.save_mapping(
        RigMapping(
            character_id=character.id,
            asset_sha256=character.asset_sha256,
            mode="morph_targets",
            morph_targets={"D": "Only_Open"},
        )
    )
    partial = service.analyze_unit(project.id, job.id, "1:1", recognizer="phonetic")
    assert partial.document.static_fallback_cues == 2
    assert [cue.action for cue in partial.document.cues] == ["static", "morph_target", "static"]


def test_lipsync_discards_cues_if_runner_changes_private_audio_snapshot(tmp_path: Path) -> None:
    _, projects, characters, project, _, speech_jobs, job = _completed_job(tmp_path)

    class MutatingRunner(FakeRhubarbRunner):
        def analyze(self, audio_path, *, recognizer, dialog_text=None):
            data = bytearray(audio_path.read_bytes())
            data[-1] ^= 1
            audio_path.write_bytes(data)
            return RhubarbRunResult("Mock Rhubarb Lip Sync 1.14.0", self.json_bytes)

    service = LipSyncService(projects, characters, speech_jobs, runner_factory=MutatingRunner)
    with pytest.raises(LipSyncError, match="changed during"):
        service.analyze_unit(project.id, job.id, "1:1", recognizer="phonetic")
    output_dir = speech_jobs.store.job_directory(project.id, job.id) / "lipsync"
    assert not output_dir.exists()


def test_lipsync_refuses_audio_whose_speech_job_hash_changed(tmp_path: Path) -> None:
    _, projects, characters, project, _, speech_jobs, job = _completed_job(tmp_path)
    FakeRhubarbRunner.calls = []
    audio_path = speech_jobs.get_completed_audio_path(project.id, job.id, "1:1")
    damaged = bytearray(audio_path.read_bytes())
    damaged[-1] ^= 1
    audio_path.write_bytes(damaged)
    service = LipSyncService(projects, characters, speech_jobs, runner_factory=FakeRhubarbRunner)

    with pytest.raises(LipSyncError, match="hash check"):
        service.analyze_unit(project.id, job.id, "1:1", recognizer="phonetic")
    assert FakeRhubarbRunner.calls == []


def test_lipsync_rejects_symlinked_audio_under_data_dir(tmp_path: Path) -> None:
    settings = Settings(tmp_path / "data")
    settings.initialise()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(_wav())
    link = settings.data_dir / "linked.wav"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation is not available on this platform.")

    with pytest.raises(LipSyncError, match="symbolic link"):
        lipsync._validate_audio_file(link, settings.data_dir)


def test_parse_rig_json_rejects_duplicate_keys_and_non_object_values() -> None:
    with pytest.raises(LipSyncError, match="duplicate"):
        lipsync.parse_json_object('{"D":"Open","D":"Closed"}', label="Rig mapping")
    with pytest.raises(LipSyncError, match="object"):
        lipsync.parse_json_object('["not", "an object"]', label="Rig mapping")
