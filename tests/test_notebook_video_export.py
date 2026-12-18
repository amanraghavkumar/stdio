from __future__ import annotations

import json
import struct
import threading
import time
import wave
from io import BytesIO
from pathlib import Path

import ui_notebook.app as notebook_app
from studio_core.config import Settings
from studio_core.models import VoiceProfile
from studio_core.render_jobs import (
    BlenderPreflightResult,
    BlenderWorkerResult,
    RenderOptions,
    SceneRenderService,
)
from studio_core.scripts import ScriptService
from studio_core.speech_jobs import SpeechJobService
from studio_core.storage import ProjectStore
from studio_core.characters import CharacterStore
from studio_core.tts import TTSService
from studio_core.video_export import (
    FFmpegToolInfo,
    MP4ProbeInfo,
    VideoExportService,
)


def _tiny_glb() -> bytes:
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
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 4)
    binary = struct.pack("<9f", 0, 0, 0, 0, 0, 1, 1, 0, 0)
    json_part = struct.pack("<II", len(encoded), 0x4E4F534A) + encoded
    bin_part = struct.pack("<II", len(binary), 0x004E4942) + binary
    return (
        struct.pack("<4sII", b"glTF", 2, 12 + len(json_part) + len(bin_part)) + json_part + bin_part
    )


def _wav() -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24000)
        wav_file.writeframes(b"\0\0" * 24000)
    return output.getvalue()


def _png(width: int, height: int) -> bytes:
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    row = b"\x00" + b"\x30\x50\x70\xff" * width
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def _mp4_boxes() -> bytes:
    def box(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I4s", len(payload) + 8, kind) + payload

    return (
        box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2")
        + box(b"moov", b"mock metadata")
        + box(b"mdat", b"mock encoded packets")
    )


class FakeBackend:
    engine_id = "mock-notebook-video"
    model_id = "tests/mock-notebook-video"
    model_revision = "mock-v1"
    cache_identity = "mock-notebook-video-v1"

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        return _wav()


class FakeBlenderRunner:
    def __init__(self, settings_root: Path, executable: str, timeout_seconds: float = 300):
        self.settings_root = settings_root
        self.executable = executable

    def preflight(self, device):
        return BlenderPreflightResult("5.3.0", "CPU")

    def version(self):
        return "5.3.0"

    def render_chunk(self, request, *, workdir):
        output = Path(request["output_dir"])
        width, height = request["resolution"]
        for frame in range(request["frame_start"], request["frame_end"] + 1):
            (output / f"frame_{frame:06d}.png").write_bytes(_png(width, height))
        return BlenderWorkerResult(
            mode="render",
            status="completed",
            blender_version="5.3.0",
            blender_version_tuple=(5, 3, 0),
            device_used="CPU",
            frame_start=request["frame_start"],
            frame_end=request["frame_end"],
            frames_rendered=request["frame_end"] - request["frame_start"] + 1,
        )


class FakeFFmpegRunner:
    plan: dict[str, object] = {}

    def __init__(
        self,
        settings_root: Path,
        *,
        ffmpeg_executable: str = "ffmpeg",
        ffprobe_executable: str | None = None,
        timeout_seconds: float = 300,
    ):
        self.settings_root = settings_root
        self.ffmpeg_executable = ffmpeg_executable
        self.ffprobe_executable = ffprobe_executable
        self.timeout_seconds = timeout_seconds

    def preflight(self, workdir: Path) -> FFmpegToolInfo:
        width, height = (int(part) for part in self.plan["resolution"].split("x"))
        (workdir / "expectation.json").write_text(
            json.dumps(
                {
                    "duration": self.plan["duration"],
                    "width": width,
                    "height": height,
                    "fps": self.plan["fps"],
                    "frame_count": self.plan["frame_count"],
                }
            ),
            encoding="utf-8",
        )
        return FFmpegToolInfo(
            ffmpeg_version="ffmpeg version mock-7.1",
            ffprobe_version="ffprobe version mock-7.1",
            available_video_encoders=["libx264", "libvpx-vp9", "libsvtav1"],
        )

    def encode(self, workdir: Path, *, has_music: bool, **kwargs) -> Path:
        assert (workdir / "dialogue.wav").is_file()
        assert (workdir / "music.wav").is_file() is has_music
        expectation_path = workdir / "expectation.json"
        expectation = json.loads(expectation_path.read_text())
        expectation["video_codec"] = kwargs.get("video_codec", "libx264")
        expectation_path.write_text(json.dumps(expectation), encoding="utf-8")
        output = workdir / "encoded.mp4"
        output.write_bytes(_mp4_boxes())
        return output

    def probe(self, workdir: Path, output_path: Path) -> MP4ProbeInfo:
        plan = json.loads((workdir / "expectation.json").read_text())
        return MP4ProbeInfo(
            format_name="mov,mp4,m4a,3gp,3g2,mj2",
            duration_seconds=plan["duration"],
            size_bytes=output_path.stat().st_size,
            video_codec={
                "libx264": "h264",
                "libvpx-vp9": "vp9",
                "libsvtav1": "av1",
            }.get(plan.get("video_codec", "libx264"), "h264"),
            width=plan["width"],
            height=plan["height"],
            frame_rate=plan["fps"],
            frame_count=plan["frame_count"],
            audio_codec="aac",
            sample_rate=48000,
            channels=2,
        )


def _find_widget(root, description: str):
    pending = [root]
    while pending:
        widget = pending.pop()
        actual = getattr(widget, "description", None)
        if actual == description or (isinstance(actual, str) and description in actual):
            return widget
        pending.extend(getattr(widget, "children", ()))
    raise AssertionError(f"No widget found with description {description!r}")


def _find_value_widget(root, snippet: str):
    pending = [root]
    while pending:
        widget = pending.pop()
        value = getattr(widget, "value", None)
        if isinstance(value, str) and snippet in value:
            return widget
        pending.extend(getattr(widget, "children", ()))
    raise AssertionError(f"No widget found with value containing {snippet!r}")


def test_notebook_queues_builds_and_displays_a_mocked_mp4(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(tmp_path / "data")
    projects = ProjectStore(settings)
    characters = CharacterStore(settings, projects)
    project = projects.create("Notebook video export")
    character = characters.add_character(name="Hero", upload_name="hero.glb", content=_tiny_glb())
    project = characters.attach(project.id, character.id)
    backend = FakeBackend()
    tts = TTSService(settings, characters, backend)
    tts.save_voice(
        character.id,
        VoiceProfile(
            engine=backend.engine_id,
            language="en-IN",
            description="Notebook fake voice.",
            speaker_name="Mock Hero",
            seed=9,
            settings={"temperature": 1.0},
            model_revision=backend.model_revision,
        ),
    )
    ScriptService(projects, characters).save(project.id, "Hero: hello video")
    speech = SpeechJobService(projects, characters, tts)
    speech_job = speech.create(project.id)
    assert speech.run(project.id, speech_job.id).status == "completed"
    scene = SceneRenderService(projects, characters, speech, runner_factory=FakeBlenderRunner)
    render_job = scene.create(
        project.id,
        speech_job.id,
        "1:1",
        options=RenderOptions(
            duration_seconds=1,
            fps=12,
            resolution="480x270",
            samples=4,
            chunk_frames=12,
        ),
        trusted_asset_acknowledged=True,
    )
    assert (
        scene.run_next_chunk(
            project.id,
            render_job.id,
            executable="mock-blender",
            trusted_asset_acknowledged=True,
        ).job.status
        == "completed"
    )
    FakeFFmpegRunner.plan = {
        "duration": 1.0,
        "fps": 12,
        "frame_count": 12,
        "resolution": "480x270",
    }
    displayed = []
    export_done = threading.Event()
    monkeypatch.setattr(notebook_app, "display", displayed.append)
    monkeypatch.setattr(notebook_app, "clear_output", lambda **_: None)
    monkeypatch.setattr(notebook_app, "FFmpegRunner", FakeFFmpegRunner)
    original_run = VideoExportService.run

    def signal_exported(self, *args, **kwargs):
        try:
            return original_run(self, *args, **kwargs)
        finally:
            export_done.set()

    monkeypatch.setattr(VideoExportService, "run", signal_exported)
    notebook_app.launch(settings)
    root = displayed[0]
    root.children[4].children[0].value = str(project.id)
    root.children[4].children[1].click()

    render_picker = _find_widget(root, "Render job:")
    assert render_picker.value == str(render_job.id)
    rights_ack = _find_widget(root, "I have rights to the selected media")
    rights_ack.value = True
    queue_button = _find_widget(root, "Queue MP4 from selected render")
    queue_button.click()
    export_picker = _find_widget(root, "MP4 export:")
    assert export_picker.value
    assert "Queued 1.00s MP4 export" in _find_value_widget(root, "Queued 1.00s").value

    run_button = _find_widget(root, "Validate & build MP4")
    run_button.click()
    assert export_done.wait(5), "mocked FFmpeg worker did not finish"
    deadline = time.monotonic() + 5
    status = None
    while time.monotonic() < deadline:
        try:
            candidate = _find_value_widget(root, "completed")
        except AssertionError:
            time.sleep(0.01)
            continue
        status = candidate.value
        break
    assert status is not None
    assert any(hasattr(widget, "path") and Path(widget.path).is_file() for widget in displayed[1:])
    service = VideoExportService(projects, speech, scene, runner_factory=FakeFFmpegRunner)
    job = service.store.load(project.id, export_picker.value)
    assert job.status == "completed"
    assert service.get_verified_output(project.id, job.id).is_file()
