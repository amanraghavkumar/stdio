#!/usr/bin/env python3
# ruff: noqa: E402
"""Real Blender smoke test: generate a tiny GLB and render 2 seconds at 480x270.

Example (use an official/trusted Blender 5.3.x Linux executable):
  python scripts/blender_smoke.py --blender /content/blender-5.3.1-linux-x64/blender \
      --data-dir /content/phase8-blender-smoke-data

This uses a synthetic 2-second tone to satisfy the Phase 7 speech-job contract; it
never downloads TTS weights, accesses the network, or mocks Blender.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.smoke_assets import sine_wav_bytes, tiny_glb_bytes
from studio_core.characters import CharacterStore
from studio_core.config import Settings
from studio_core.models import VoiceProfile
from studio_core.render_jobs import BlenderRunner, RenderOptions, SceneRenderService
from studio_core.scripts import ScriptService
from studio_core.speech_jobs import SpeechJobService
from studio_core.storage import ProjectStore
from studio_core.tts import TTSService


class SmokeSpeechBackend:
    """Synthetic verified speech fixture; the smoke test exercises real Blender only."""

    engine_id = "phase8-real-blender-smoke"
    model_id = "tests/synthetic-tone"
    model_revision = "smoke-v1"
    cache_identity = "phase8-real-blender-smoke-v1"

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        return sine_wav_bytes(2.0)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_smoke(*, blender_executable: str, data_dir: Path) -> dict[str, Any]:
    settings = Settings(data_dir)
    settings.initialise()
    projects = ProjectStore(settings)
    characters = CharacterStore(settings, projects)
    project = projects.create("Real Blender smoke test · generated tiny GLB")
    character = characters.add_character(
        name="Smoke Triangle",
        upload_name="phase8_smoke_triangle.glb",
        content=tiny_glb_bytes(),
        description="Generated self-contained triangle fixture for a real Blender smoke render.",
    )
    project = characters.attach(project.id, character.id)

    backend = SmokeSpeechBackend()
    tts = TTSService(settings, characters, backend)
    tts.save_voice(
        character.id,
        VoiceProfile(
            engine=backend.engine_id,
            language="en-IN",
            description="Synthetic smoke-test tone; not human speech.",
            speaker_name="Smoke fixture",
            seed=1,
            settings={"temperature": 1.0},
            model_revision=backend.model_revision,
        ),
    )
    ScriptService(projects, characters).save(project.id, "Smoke Triangle: render smoke test")
    speech = SpeechJobService(projects, characters, tts)
    speech_job = speech.create(project.id)
    completed_speech = speech.run(project.id, speech_job.id)
    if completed_speech.status != "completed":
        raise RuntimeError(f"Synthetic prerequisite speech job ended as {completed_speech.status}.")
    speech_plan = speech.store.load_plan(project.id, speech_job.id)
    unit = speech_plan.units[0]

    scene = SceneRenderService(
        projects,
        characters,
        speech,
        runner_factory=BlenderRunner,
    )
    render_job = scene.create(
        project.id,
        speech_job.id,
        unit.unit_id,
        options=RenderOptions(
            duration_seconds=2.0,
            fps=12,
            resolution="480x270",
            samples=4,
            chunk_frames=24,
            camera_preset="medium",
            device="cpu",
            motion="static",
        ),
        use_lipsync=False,
        trusted_asset_acknowledged=True,
    )
    outcome = scene.run_next_chunk(
        project.id,
        render_job.id,
        executable=blender_executable,
        trusted_asset_acknowledged=True,
    )
    verified_job = scene.get(project.id, render_job.id)
    verified_frames = scene.list_verified_frames(project.id, render_job.id)
    if verified_job.status != "completed" or len(verified_frames) != 24:
        raise RuntimeError(
            f"Expected 24 verified PNG frames and a completed render; got "
            f"{len(verified_frames)} frame(s), status={verified_job.status}."
        )
    if outcome.job.status != "completed":
        raise RuntimeError(f"Render job ended as {outcome.job.status}: {outcome.job.error or ''}")

    plan = scene.store.load_plan(project.id, render_job.id)
    return {
        "status": "PASS",
        "blender_version": verified_job.blender_version,
        "device": verified_job.preflight_device,
        "render_job_id": str(render_job.id),
        "project_id": str(project.id),
        "asset": "generated self-contained triangle GLB",
        "asset_sha256": character.asset_sha256,
        "duration_seconds": plan.rendered_duration_seconds,
        "fps": plan.options.fps,
        "resolution": plan.options.resolution,
        "frame_count": len(verified_frames),
        "completed_chunks": verified_job.completed_chunks,
        "first_frame_sha256": _sha256_file(verified_frames[0]),
        "last_frame_sha256": _sha256_file(verified_frames[-1]),
        "frames_directory": str(verified_frames[0].parent),
        "data_dir": str(settings.data_dir),
        "speech_source": "synthetic 440 Hz PCM tone; no TTS model was run",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--blender", required=True, help="Trusted Blender 5.3.x executable name or path."
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="Absolute, preferably ephemeral smoke-test DATA_DIR.",
    )
    args = parser.parse_args()
    try:
        if not args.data_dir.is_absolute():
            raise ValueError("--data-dir must be an absolute path.")
        report = run_smoke(blender_executable=args.blender, data_dir=args.data_dir)
        print(
            "PASS: real Blender rendered 2.00 seconds at 480x270/12 FPS; "
            f"{report['frame_count']} checkpointed PNG frames passed hash/dimension validation "
            f"using Blender {report['blender_version']} on {report['device']}."
        )
        print("BLENDER_SMOKE_REPORT=" + json.dumps(report, sort_keys=True))
        return 0
    except Exception as exc:
        report = {"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)[:1000]}
        print(f"FAIL: real Blender smoke test: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("BLENDER_SMOKE_REPORT=" + json.dumps(report, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
