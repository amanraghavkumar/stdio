from __future__ import annotations

import hashlib
import json
import struct
import wave
import zlib
from io import BytesIO
from pathlib import Path
from typing import Literal

import pytest

from studio_core.characters import CharacterStore
from studio_core.config import Settings
from studio_core.lipsync import LipSyncDocument, MappedMouthCue
from studio_core.models import VoiceProfile
from studio_core.render_jobs import (
    BlenderPreflightResult,
    BlenderWorkerResult,
    RenderJobError,
    RenderOptions,
    SceneRenderService,
    validate_render_glb,
)
from studio_core.scripts import ScriptService
from studio_core.speech_jobs import SpeechJobService
from studio_core.storage import ProjectStore
from studio_core.tts import TTSService


def _tiny_glb(*, extra: dict | None = None) -> bytes:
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
    if extra:
        document.update(extra)
    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * (-len(json_chunk) % 4)
    binary = struct.pack("<9f", 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    json_part = struct.pack("<II", len(json_chunk), 0x4E4F534A) + json_chunk
    bin_part = struct.pack("<II", len(binary), 0x004E4942) + binary
    return (
        struct.pack("<4sII", b"glTF", 2, 12 + len(json_part) + len(bin_part)) + json_part + bin_part
    )


def _png(width: int, height: int, color: bytes = b"\x20\x40\x60\xff") -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    row = b"\x00" + color * width
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def _wav(duration_seconds: float = 1.0) -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24000)
        wav_file.writeframes(b"\0\0" * int(24000 * duration_seconds))
    return output.getvalue()


class FakeTTSBackend:
    engine_id = "mock-render-tts"
    model_id = "tests/mock-render"
    model_revision = "render-mock-v1"
    cache_identity = "render-mock-v1"

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        return _wav()


class FakeBlenderRunner:
    versions: list[str] = []

    def __init__(self, settings_root: Path, executable: str, timeout_seconds: float = 300):
        self.settings_root = settings_root
        self.executable = executable
        self.timeout_seconds = timeout_seconds
        self.calls: list[tuple[str, object]] = []

    def preflight(self, device: Literal["auto", "cpu", "gpu"]):
        self.calls.append(("preflight", device))
        version = self.versions[-1] if self.versions else "5.3.0"
        return BlenderPreflightResult(version, "CPU")

    def version(self) -> str:
        self.calls.append(("version", None))
        return self.versions[-1] if self.versions else "5.3.0"

    def render_chunk(self, request: dict[str, object], *, workdir: Path):
        self.calls.append(("render", request["frame_start"]))
        output_dir = Path(str(request["output_dir"]))
        width, height = request["resolution"]
        start, end = int(request["frame_start"]), int(request["frame_end"])
        for frame in range(start, end + 1):
            (output_dir / f"frame_{frame:06d}.png").write_bytes(_png(width, height))
        version = self.versions[-1] if self.versions else "5.3.0"
        return BlenderWorkerResult(
            mode="render",
            status="completed",
            blender_version=version,
            blender_version_tuple=(5, 3, 0),
            device_used="CPU",
            frame_start=start,
            frame_end=end,
            frames_rendered=end - start + 1,
        )


@pytest.fixture
def render_setup(tmp_path: Path):
    settings = Settings(tmp_path / "data")
    projects = ProjectStore(settings)
    characters = CharacterStore(settings, projects)
    project = projects.create("Render prototype")
    character = characters.add_character(name="Hero", upload_name="hero.glb", content=_tiny_glb())
    project = characters.attach(project.id, character.id)
    backend = FakeTTSBackend()
    tts = TTSService(settings, characters, backend)
    tts.save_voice(
        character.id,
        VoiceProfile(
            engine=backend.engine_id,
            language="en-IN",
            description="A synthetic test voice.",
            speaker_name="Test Hero",
            seed=1,
            settings={"temperature": 1.0},
            model_revision=backend.model_revision,
        ),
    )
    ScriptService(projects, characters).save(project.id, "Hero: a short test line")
    speech_jobs = SpeechJobService(projects, characters, tts)
    speech_job = speech_jobs.create(project.id)
    assert speech_jobs.run(project.id, speech_job.id).status == "completed"
    runner = FakeBlenderRunner(settings.cache_dir, executable="blender")

    def make_runner(*args, **kwargs):
        runner.executable = kwargs.get("executable", "blender")
        runner.timeout_seconds = kwargs.get("timeout_seconds", 300)
        return runner

    service = SceneRenderService(projects, characters, speech_jobs, runner_factory=make_runner)
    return (
        settings,
        projects,
        characters,
        project,
        character,
        speech_jobs,
        speech_job,
        service,
        [runner],
    )


def test_glb_preflight_accepts_only_bounded_embedded_static_meshes() -> None:
    document = validate_render_glb(_tiny_glb())
    assert document["asset"] == {"version": "2.0"}

    with pytest.raises(RenderJobError, match="extensions are not accepted"):
        validate_render_glb(_tiny_glb(extra={"extensionsUsed": ["KHR_lights_punctual"]}))
    with pytest.raises(RenderJobError, match="Animated GLBs"):
        validate_render_glb(_tiny_glb(extra={"animations": [{"channels": []}]}))
    with pytest.raises(RenderJobError, match="camera definitions"):
        validate_render_glb(_tiny_glb(extra={"cameras": [{"type": "perspective"}]}))
    with pytest.raises(RenderJobError, match="POSITION accessor"):
        validate_render_glb(
            _tiny_glb(extra={"meshes": [{"primitives": [{"attributes": {"NORMAL": 0}}]}]})
        )


def test_glb_preflight_rejects_duplicate_json_and_oversized_scene_arrays() -> None:
    duplicate_json = b'{"asset":{"version":"2.0"},"asset":{"version":"2.0"}}'
    duplicate_json += b" " * (-len(duplicate_json) % 4)
    chunk = struct.pack("<II", len(duplicate_json), 0x4E4F534A) + duplicate_json
    duplicate_glb = struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk
    with pytest.raises(RenderJobError, match="duplicate"):
        validate_render_glb(duplicate_glb)

    with pytest.raises(RenderJobError, match="nodes"):
        validate_render_glb(_tiny_glb(extra={"nodes": [{}] * 513}))


def test_create_requires_explicit_trust_and_hash_verified_attached_glb(render_setup) -> None:
    _, _, _, project, _, _, speech_job, service, _ = render_setup
    options = RenderOptions(duration_seconds=1, fps=12, chunk_frames=6)
    with pytest.raises(RenderJobError, match="Confirm that you own"):
        service.create(project.id, speech_job.id, "1:1", options=options)

    job = service.create(
        project.id,
        speech_job.id,
        "1:1",
        options=options,
        trusted_asset_acknowledged=True,
    )
    plan = service.store.load_plan(project.id, job.id)
    assert plan.frame_count == 12
    assert job.total_chunks == 2
    assert plan.lip_sync_document is None
    assert (
        job.plan_sha256
        == hashlib.sha256(
            (service.store.job_directory(project.id, job.id) / "plan.json").read_bytes()
        ).hexdigest()
    )


def test_chunked_render_preflight_resume_and_hash_verified_pngs(render_setup) -> None:
    _, _, _, project, _, _, speech_job, service, runners = render_setup
    job = service.create(
        project.id,
        speech_job.id,
        "1:1",
        options=RenderOptions(
            duration_seconds=1,
            fps=12,
            resolution="480x270",
            chunk_frames=6,
            camera_preset="close",
            background_color="#123456",
            device="auto",
        ),
        trusted_asset_acknowledged=True,
    )
    first = service.run_next_chunk(
        project.id, job.id, executable="blender", trusted_asset_acknowledged=True
    )
    assert first.job.status == "pending"
    assert first.job.completed_chunks == 1
    assert first.checkpoint.frame_start == 1 and first.checkpoint.frame_end == 6
    assert first.checkpoint.device_used == "CPU"
    assert [name for name, _ in runners[0].calls] == ["preflight", "render"]

    stale = first.job.model_copy(update={"status": "running", "stage": "worker stopped"})
    service.store.save(stale)
    recovered = service.recover_interrupted(project.id)
    assert recovered[0].status == "interrupted"

    second = service.run_next_chunk(
        project.id, job.id, executable="blender", trusted_asset_acknowledged=True
    )
    assert second.job.status == "completed"
    assert second.job.completed_chunks == 2
    assert second.checkpoint.frame_start == 7 and second.checkpoint.frame_end == 12
    assert [name for name, _ in runners[0].calls] == ["preflight", "render", "version", "render"]
    verified = service.list_verified_frames(project.id, job.id)
    assert len(verified) == 12
    assert all(path.is_file() for path in verified)
    assert service.get(project.id, job.id).status == "completed"


def test_tampered_frame_invalidates_only_its_chunk_and_retry_repairs_it(render_setup) -> None:
    _, _, _, project, _, _, speech_job, service, _ = render_setup
    job = service.create(
        project.id,
        speech_job.id,
        "1:1",
        options=RenderOptions(duration_seconds=1, fps=12, chunk_frames=6),
        trusted_asset_acknowledged=True,
    )
    service.run_next_chunk(project.id, job.id, trusted_asset_acknowledged=True)
    chunk_zero = service.store.output_frames_dir(project.id, job.id, 0, create=False)
    (chunk_zero / "frame_000001.png").write_bytes(_png(640, 360, b"\xff\x00\x00\xff"))
    assert len(service.list_verified_frames(project.id, job.id)) == 0

    repaired = service.run_next_chunk(project.id, job.id, trusted_asset_acknowledged=True)
    assert repaired.checkpoint.chunk_index == 0
    assert repaired.job.completed_chunks == 1
    assert repaired.job.status == "pending"
    assert len(service.list_verified_frames(project.id, job.id)) == 6


def test_changed_character_hash_blocks_scene_queue_and_resume(render_setup) -> None:
    _, _, characters, project, character, _, speech_job, service, _ = render_setup
    asset_path = characters.get_asset_path(character.id)
    asset_path.write_bytes(asset_path.read_bytes() + b"tampered")
    with pytest.raises(RenderJobError, match="hash differs"):
        service.create(
            project.id,
            speech_job.id,
            "1:1",
            options=RenderOptions(duration_seconds=1),
            trusted_asset_acknowledged=True,
        )


def test_saved_lipsync_document_is_snapshotted_and_hash_bound(render_setup) -> None:
    _, _, _, project, character, _, speech_job, service, _ = render_setup
    verified = service.speech_jobs.get_verified_completed_audio(project.id, speech_job.id, "1:1")
    document = LipSyncDocument(
        project_id=project.id,
        job_id=speech_job.id,
        unit_id="1:1",
        character_id=character.id,
        character_name=character.name,
        character_asset_sha256=character.asset_sha256,
        source_audio_sha256=verified.checkpoint.artifact_sha256,
        audio_duration_seconds=verified.checkpoint.duration_seconds,
        recognizer="phonetic",
        rhubarb_version="Mock 1.14.0",
        rig_mode="morph_targets",
        rig_mapping_sha256="0" * 64,
        cues=[
            MappedMouthCue(
                start=0,
                end=0.5,
                rhubarb_shape="D",
                action="morph_target",
                target="Mouth_Open",
                weight=1,
            ),
            MappedMouthCue(start=0.5, end=1, rhubarb_shape="X", action="static"),
        ],
        static_fallback_cues=1,
    )
    cue_path = service.speech_jobs.store.job_directory(project.id, speech_job.id) / "lipsync"
    cue_path.mkdir()
    (cue_path / "line-1-segment-1.json").write_text(document.model_dump_json(), encoding="utf-8")
    job = service.create(
        project.id,
        speech_job.id,
        "1:1",
        options=RenderOptions(duration_seconds=1, fps=12),
        use_lipsync=True,
        trusted_asset_acknowledged=True,
    )
    plan = service.store.load_plan(project.id, job.id)
    assert plan.lip_sync_document is not None
    assert plan.lip_sync_document.cues[0].target == "Mouth_Open"
    (cue_path / "line-1-segment-1.json").unlink()
    assert service.store.load_plan(project.id, job.id).lip_sync_document is not None


def test_changed_blender_version_is_rejected_before_a_second_chunk(render_setup) -> None:
    _, _, _, project, _, _, speech_job, service, runners = render_setup
    FakeBlenderRunner.versions = ["5.3.0"]
    try:
        job = service.create(
            project.id,
            speech_job.id,
            "1:1",
            options=RenderOptions(duration_seconds=1, fps=12, chunk_frames=6),
            trusted_asset_acknowledged=True,
        )
        service.run_next_chunk(project.id, job.id, trusted_asset_acknowledged=True)
        FakeBlenderRunner.versions.append("5.3.1")
        with pytest.raises(RenderJobError, match="differs from the immutable"):
            service.run_next_chunk(project.id, job.id, trusted_asset_acknowledged=True)
        assert service.get(project.id, job.id).status == "failed"
        assert len([entry for entry in runners[0].calls if entry[0] == "render"]) == 1
    finally:
        FakeBlenderRunner.versions = []


def test_rejects_gltf_and_unsupported_scene_options(render_setup) -> None:
    _, _, characters, _, _, _, _, service, _ = render_setup
    with pytest.raises(ValueError):
        RenderOptions(duration_seconds=1, resolution="1280x720")

    gltf = characters.add_character(
        name="Gltf character", upload_name="model.gltf", content=b'{"asset":{"version":"2.0"}}'
    )
    with pytest.raises(RenderJobError, match="only. External .gltf"):
        service._load_character_glb(gltf.id)


def test_corrupted_completed_render_becomes_repairable_and_rechecks_chunks(render_setup) -> None:
    _, _, _, project, _, _, speech_job, service, _ = render_setup
    job = service.create(
        project.id,
        speech_job.id,
        "1:1",
        options=RenderOptions(duration_seconds=1, fps=12, chunk_frames=6),
        trusted_asset_acknowledged=True,
    )
    service.run_next_chunk(project.id, job.id, trusted_asset_acknowledged=True)
    completed = service.run_next_chunk(project.id, job.id, trusted_asset_acknowledged=True)
    assert completed.job.status == "completed"
    damaged = service.store.output_frames_dir(project.id, job.id, 0, create=False)
    (damaged / "frame_000001.png").write_bytes(_png(640, 360, b"\x00\x00\x00\xff"))
    visible = service.get(project.id, job.id)
    assert visible.status == "interrupted"
    assert visible.completed_chunks == 1
    repaired = service.run_next_chunk(project.id, job.id, trusted_asset_acknowledged=True)
    assert repaired.job.status == "completed"
    assert repaired.job.completed_chunks == 2
    assert len(service.list_verified_frames(project.id, job.id)) == 12
