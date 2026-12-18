"""Small deterministic media fixtures used only by real-tool smoke tests."""

from __future__ import annotations

import json
import math
import struct
import wave
import zlib
from array import array
from io import BytesIO
from pathlib import Path


def _png_chunk(kind: bytes, content: bytes) -> bytes:
    return (
        struct.pack(">I", len(content))
        + kind
        + content
        + struct.pack(">I", zlib.crc32(kind + content) & 0xFFFFFFFF)
    )


def write_test_pattern_png(path: Path, width: int, height: int, frame_number: int) -> None:
    """Write one CRC-valid RGBA color-bar frame with a moving white marker."""
    colors = (
        (255, 255, 255),
        (255, 255, 0),
        (0, 255, 255),
        (0, 255, 0),
        (255, 0, 255),
        (255, 0, 0),
        (0, 0, 255),
        (0, 0, 0),
    )
    base_row = bytearray()
    for x in range(width):
        red, green, blue = colors[min(7, (x * 8) // width)]
        base_row.extend((red, green, blue, 255))

    marker_width = max(12, width // 12)
    marker_height = max(12, height // 8)
    marker_x = (frame_number * 5) % max(1, width - marker_width)
    marker_y = (height - marker_height) // 2
    rows: list[bytes] = []
    for y in range(height):
        row = bytearray(base_row)
        if marker_y <= y < marker_y + marker_height:
            start = marker_x * 4
            end = (marker_x + marker_width) * 4
            row[start:end] = b"\xff\xff\xff\xff" * marker_width
        rows.append(b"\x00" + row)
    raw = b"".join(rows)
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    content = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=1))
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(content)


def sine_wav_bytes(duration_seconds: float, *, sample_rate: int = 48000) -> bytes:
    """Return a 440 Hz, mono, 16-bit PCM tone for deterministic audio smoke inputs."""
    if duration_seconds <= 0 or sample_rate < 8000:
        raise ValueError("Tone duration and sample rate must be positive and bounded.")
    frame_count = round(duration_seconds * sample_rate)
    samples = array(
        "h",
        (
            round(8192 * math.sin(2 * math.pi * 440 * index / sample_rate))
            for index in range(frame_count)
        ),
    )
    if samples.itemsize != 2:
        raise RuntimeError("Smoke WAV generation requires 16-bit native PCM samples.")
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())
    return output.getvalue()


def tiny_glb_bytes() -> bytes:
    """Return a tiny self-contained glTF 2.0 triangle mesh for the Blender import smoke test."""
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
                "min": [-0.7, 0, 0],
                "max": [0.7, 0, 1.4],
            }
        ],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
        "buffers": [{"byteLength": 36}],
    }
    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * (-len(json_chunk) % 4)
    binary = struct.pack(
        "<9f",
        -0.7,
        0.0,
        0.0,
        0.0,
        0.0,
        1.4,
        0.7,
        0.0,
        0.0,
    )
    json_part = struct.pack("<II", len(json_chunk), 0x4E4F534A) + json_chunk
    binary_part = struct.pack("<II", len(binary), 0x004E4942) + binary
    total_length = 12 + len(json_part) + len(binary_part)
    return struct.pack("<4sII", b"glTF", 2, total_length) + json_part + binary_part
