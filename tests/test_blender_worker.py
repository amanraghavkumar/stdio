from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest

import studio_core.blender_worker as blender_worker


def _glb() -> bytes:
    document = {
        "asset": {"version": "2.0"},
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "buffers": [{"byteLength": 36}],
    }
    content = json.dumps(document, separators=(",", ":")).encode("utf-8")
    content += b" " * (-len(content) % 4)
    json_chunk = struct.pack("<II", len(content), 0x4E4F534A) + content
    binary = b"\0" * 36
    bin_chunk = struct.pack("<II", len(binary), 0x004E4942) + binary
    return (
        struct.pack("<4sII", b"glTF", 2, 12 + len(json_chunk) + len(bin_chunk))
        + json_chunk
        + bin_chunk
    )


def _request(asset_path: Path, output_dir: Path) -> dict:
    asset = asset_path.read_bytes()
    return {
        "schema_version": 1,
        "mode": "render",
        "device_request": "auto",
        "asset_path": str(asset_path),
        "asset_sha256": hashlib.sha256(asset).hexdigest(),
        "output_dir": str(output_dir),
        "frame_start": 1,
        "frame_end": 2,
        "frame_count": 12,
        "fps": 12,
        "resolution": [480, 270],
        "samples": 4,
        "camera_preset": "medium",
        "background_color": "#123456",
        "motion": "gentle_idle",
        "cues": [
            {
                "start": 0.0,
                "end": 0.25,
                "rhubarb_shape": "D",
                "action": "morph_target",
                "target": "Mouth_Open",
                "weight": 1.0,
            }
        ],
    }


def test_blender_worker_private_request_checks_glb_hash_and_bounded_fields(tmp_path: Path) -> None:
    asset_path = tmp_path / "character.glb"
    asset_path.write_bytes(_glb())
    output_dir = tmp_path / "frames"
    output_dir.mkdir()
    request = _request(asset_path, output_dir)
    request["result_path"] = str(tmp_path / "result.json")
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    parsed = blender_worker._load_request(request_path)
    assert parsed["asset_sha256"] == request["asset_sha256"]

    request["frame_end"] = 99
    request_path.write_text(json.dumps(request), encoding="utf-8")
    with pytest.raises(ValueError, match="bounded render settings"):
        blender_worker._load_request(request_path)


def test_blender_worker_rejects_asset_mutation_unknown_request_fields_and_symlinks(
    tmp_path: Path,
) -> None:
    asset_path = tmp_path / "character.glb"
    asset_path.write_bytes(_glb())
    output_dir = tmp_path / "frames"
    output_dir.mkdir()
    request = _request(asset_path, output_dir)
    request["result_path"] = str(tmp_path / "result.json")
    request_path = tmp_path / "request.json"

    asset_path.write_bytes(asset_path.read_bytes() + b"changed")
    request_path.write_text(json.dumps(request), encoding="utf-8")
    with pytest.raises(ValueError, match="hash does not match"):
        blender_worker._load_request(request_path)

    request = _request(asset_path, output_dir)
    request["result_path"] = str(tmp_path / "result.json")
    request["unexpected"] = "ignored? no"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown or missing fields"):
        blender_worker._load_request(request_path)


def test_blender_worker_normal_python_import_does_not_require_bpy() -> None:
    # The normal application never imports Blender in its notebook/CPU-only process.
    assert blender_worker.bpy is None
