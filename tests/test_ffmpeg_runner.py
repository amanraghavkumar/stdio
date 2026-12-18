from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from studio_core.video_export import (
    FFmpegRunner,
    VideoExportError,
    resolve_video_codec,
    validate_mp4_container,
)


def _mp4_boxes() -> bytes:
    def box(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I4s", len(payload) + 8, kind) + payload

    return (
        box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2")
        + box(b"moov", b"metadata")
        + box(b"mdat", b"encoded packets")
    )


class FakePopen:
    calls: list[tuple[list[str], dict[str, object]]] = []
    wrapper_calls: list[list[str]] = []
    encoder_payload = (
        b" V....D libx264 H.264 encoder\n"
        b" V....D libvpx-vp9 VP9 encoder\n"
        b" V....D libsvtav1 AV1 encoder\n"
        b" A..... aac AAC encoder\n"
    )

    def __init__(self, command, **kwargs):
        wrapped_command = list(command)
        self.wrapper_calls.append(wrapped_command)
        if len(wrapped_command) > 4 and wrapped_command[1] == "-I":
            command = wrapped_command[wrapped_command.index("--") + 1 :]
        else:
            command = wrapped_command
        self.calls.append((command, kwargs))
        self.pid = os.getpid()
        self._returncode = 0
        cwd = Path(kwargs["cwd"])
        stdout = kwargs["stdout"]
        payload = b""
        executable = Path(command[0]).name
        if command[1:2] == ["-version"]:
            version = (
                "ffprobe version 7.1.1 mock\n"
                if executable == "ffprobe"
                else "ffmpeg version 7.1.1 mock\n"
            )
            payload = version.encode()
        elif "-encoders" in command:
            payload = self.encoder_payload
        elif executable == "ffprobe":
            mp4_path = Path(command[-1])
            payload = json.dumps(
                {
                    "format": {
                        "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
                        "duration": "1.000000",
                        "size": str(mp4_path.stat().st_size),
                    },
                    "streams": [
                        {
                            "codec_type": "video",
                            "codec_name": "h264",
                            "width": 480,
                            "height": 270,
                            "avg_frame_rate": "12/1",
                            "r_frame_rate": "12/1",
                            "nb_frames": "12",
                        },
                        {
                            "codec_type": "audio",
                            "codec_name": "aac",
                            "sample_rate": "48000",
                            "channels": 2,
                        },
                    ],
                }
            ).encode()
        elif "-f" in command and "mp4" in command:
            (cwd / "encoded.mp4").write_bytes(_mp4_boxes())
        if hasattr(stdout, "write"):
            stdout.write(payload)

    def wait(self, timeout=None):
        return self._returncode


def test_ffmpeg_preflight_encode_and_probe_use_fixed_shell_free_argv(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "cache"
    root.mkdir()
    workdir = root / "run"
    workdir.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ffmpeg = bin_dir / "ffmpeg"
    ffprobe = bin_dir / "ffprobe"
    ffmpeg.write_text("mock", encoding="utf-8")
    ffprobe.write_text("mock", encoding="utf-8")
    ffmpeg.chmod(0o755)
    ffprobe.chmod(0o755)
    monkeypatch.setenv("HF_TOKEN", "must-not-leak")
    monkeypatch.setenv("HTTPS_PROXY", "https://secret-proxy.invalid")
    FakePopen.calls = []
    FakePopen.wrapper_calls = []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)

    runner = FFmpegRunner(
        root,
        ffmpeg_executable=str(ffmpeg),
        ffprobe_executable=str(ffprobe),
        timeout_seconds=20,
    )
    tool_info = runner.preflight(workdir)
    assert tool_info.ffmpeg_version.startswith("ffmpeg version 7.1.1")
    assert tool_info.ffprobe_version.startswith("ffprobe version 7.1.1")
    assert tool_info.available_video_encoders == ["libx264", "libvpx-vp9", "libsvtav1"]

    for index in range(1, 13):
        (workdir / f"frame_{index:06d}.png").write_bytes(b"synthetic")
    (workdir / "dialogue.wav").write_bytes(b"synthetic-wav")
    (workdir / "music.wav").write_bytes(b"synthetic-music")
    encoded = runner.encode(
        workdir,
        frame_count=12,
        fps=12,
        resolution="480x270",
        duration_seconds=1.0,
        music_gain=0.12,
        has_music=True,
    )
    validate_mp4_container(encoded)
    probe = runner.probe(workdir, encoded)
    assert probe.video_codec == "h264"
    assert probe.audio_codec == "aac"
    assert probe.frame_count == 12

    for command, kwargs in FakePopen.calls:
        assert kwargs["shell"] is False
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["start_new_session"] is True
        assert "preexec_fn" not in kwargs
        environment = kwargs["env"]
        assert "HF_TOKEN" not in environment
        assert "HTTPS_PROXY" not in environment
        assert command[0] in {str(ffmpeg.resolve()), str(ffprobe.resolve())}
    for wrapped in FakePopen.wrapper_calls:
        assert wrapped[0] == sys.executable
        assert wrapped[1] == "-I"
        assert Path(wrapped[2]).name == "_resource_exec.py"
        assert wrapped[wrapped.index("--") + 1] in {
            str(ffmpeg.resolve()),
            str(ffprobe.resolve()),
        }
    encode_call = next(call for call in FakePopen.calls if "-filter_complex" in call[0])
    assert "-stream_loop" in encode_call[0]
    assert "amix=inputs=2" in encode_call[0][encode_call[0].index("-filter_complex") + 1]
    assert "https://" not in " ".join(encode_call[0])


def test_preflight_requires_encoder_rows_not_incidental_mentions(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "cache"
    root.mkdir()
    workdir = root / "run"
    workdir.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ffmpeg = bin_dir / "ffmpeg"
    ffprobe = bin_dir / "ffprobe"
    ffmpeg.write_text("mock", encoding="utf-8")
    ffprobe.write_text("mock", encoding="utf-8")
    ffmpeg.chmod(0o755)
    ffprobe.chmod(0o755)
    FakePopen.calls = []
    FakePopen.wrapper_calls = []
    monkeypatch.setattr(
        FakePopen,
        "encoder_payload",
        b"This build mentions libx264 but has no video encoder entry.\n A..... aac AAC encoder\n",
    )
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    runner = FFmpegRunner(
        root,
        ffmpeg_executable=str(ffmpeg),
        ffprobe_executable=str(ffprobe),
        timeout_seconds=20,
    )
    tool_info = runner.preflight(workdir)
    assert tool_info.available_video_encoders == []
    with pytest.raises(VideoExportError, match="does not expose libx264 or a supported fallback"):
        resolve_video_codec("libx264", tool_info.available_video_encoders)


@pytest.mark.parametrize(
    ("available", "expected"),
    [
        (["libx264", "libvpx-vp9", "libsvtav1"], "libx264"),
        (["libvpx-vp9", "libsvtav1"], "libvpx-vp9"),
        (["libsvtav1"], "libsvtav1"),
    ],
)
def test_default_encoder_selection_prefers_x264_then_detected_fallback(
    available: list[str], expected: str
) -> None:
    assert resolve_video_codec("libx264", available) == expected
