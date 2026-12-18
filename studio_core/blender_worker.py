# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone Blender 5.3.x worker used only by the guarded render adapter.

This file runs inside Blender's bundled Python, not the notebook interpreter.
It consumes a small JSON request produced by studio_core.render_jobs; it never
evaluates asset strings as Python, loads a .blend file, enables autoexec, or
fetches external resources. This is defense-in-depth, not an OS malware sandbox.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

try:
    import bpy
    from mathutils import Vector
except ImportError:  # Regular Python CI imports must not require Blender.
    bpy = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment,misc]

MAX_REQUEST_BYTES = 16 * 1024 * 1024
MAX_ASSET_BYTES = 100 * 1024 * 1024
MAX_FRAMES = 240
MAX_CHUNK_FRAMES = 24
MAX_CUES = 20_000
MAX_FRAME_BYTES = 64 * 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("request JSON contains a duplicate key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value: {value}")


def _load_request(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_REQUEST_BYTES:
        raise ValueError("private Blender request is missing, symlinked, or oversized")
    request = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_no_duplicate_keys,
        parse_constant=_reject_constant,
    )
    if not isinstance(request, dict) or request.get("schema_version") != 1:
        raise ValueError("unsupported Blender request schema")
    allowed = {"schema_version", "mode", "device_request", "result_path"}
    if request.get("mode") == "render":
        allowed |= {
            "asset_path",
            "asset_sha256",
            "output_dir",
            "frame_start",
            "frame_end",
            "frame_count",
            "fps",
            "resolution",
            "samples",
            "camera_preset",
            "background_color",
            "motion",
            "cues",
        }
    if set(request) != allowed:
        raise ValueError("Blender request contains unknown or missing fields")
    if request.get("mode") not in {"preflight", "render"}:
        raise ValueError("unsupported Blender worker mode")
    if request.get("device_request") not in {"auto", "cpu", "gpu"}:
        raise ValueError("invalid Blender device request")
    result_path = Path(request["result_path"])
    if not result_path.is_absolute() or result_path.is_symlink():
        raise ValueError("Blender result path must be an absolute private file path")
    if request["mode"] == "render":
        _validate_render_request(request)
    return request


def _validate_render_request(request: dict[str, Any]) -> None:
    asset_path = Path(request["asset_path"])
    output_dir = Path(request["output_dir"])
    if (
        not asset_path.is_absolute()
        or asset_path.suffix.lower() != ".glb"
        or asset_path.is_symlink()
        or not asset_path.is_file()
        or not output_dir.is_absolute()
        or output_dir.is_symlink()
        or not output_dir.is_dir()
    ):
        raise ValueError("Blender render paths are not valid private GLB/output paths")
    if not re_full_sha256(request["asset_sha256"]):
        raise ValueError("invalid staged GLB checksum")
    if not 20 <= asset_path.stat().st_size <= MAX_ASSET_BYTES:
        raise ValueError("staged GLB exceeds the worker asset-size limit")
    digest = hashlib.sha256()
    with asset_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != request["asset_sha256"]:
        raise ValueError("staged GLB hash does not match the immutable scene plan")
    with asset_path.open("rb") as source:
        header = source.read(12)
    if len(header) != 12 or header[:4] != b"glTF" or struct.unpack_from("<I", header, 4)[0] != 2:
        raise ValueError("staged character is not binary glTF 2.0")

    frame_start = request["frame_start"]
    frame_end = request["frame_end"]
    frame_count = request["frame_count"]
    fps = request["fps"]
    size = request["resolution"]
    if (
        type(frame_start) is not int
        or type(frame_end) is not int
        or type(frame_count) is not int
        or not 1 <= frame_start <= frame_end <= frame_count <= MAX_FRAMES
        or frame_end - frame_start + 1 > MAX_CHUNK_FRAMES
        or fps not in {12, 24}
        or not isinstance(size, list)
        or len(size) != 2
        or any(type(value) is not int for value in size)
        or size not in ([480, 270], [640, 360], [960, 540])
        or request["samples"] not in {4, 8, 16}
        or request["camera_preset"] not in {"wide", "medium", "close"}
        or request["motion"] not in {"gentle_idle", "static"}
        or not isinstance(request["background_color"], str)
        or len(request["background_color"]) != 7
        or not request["background_color"].startswith("#")
    ):
        raise ValueError("Blender request exceeds the bounded render settings")
    cues = request["cues"]
    if not isinstance(cues, list) or len(cues) > MAX_CUES:
        raise ValueError("Blender request contains too many lip-sync cues")
    for cue in cues:
        if not isinstance(cue, dict) or set(cue) != {
            "start",
            "end",
            "rhubarb_shape",
            "action",
            "target",
            "weight",
        }:
            raise ValueError("Blender cue entry is malformed")
        start, end = cue["start"], cue["end"]
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or not math.isfinite(float(start))
            or not math.isfinite(float(end))
            or start < 0
            or end <= start
            or cue["action"] not in {"morph_target", "jaw_open", "static"}
        ):
            raise ValueError("Blender cue timing/action is invalid")
        if cue["action"] == "morph_target":
            if (
                not isinstance(cue["target"], str)
                or not cue["target"]
                or len(cue["target"]) > 200
                or isinstance(cue["weight"], bool)
                or not isinstance(cue["weight"], (int, float))
                or not math.isfinite(float(cue["weight"]))
                or not 0.0 <= cue["weight"] <= 1.0
            ):
                raise ValueError("Blender morph cue target or weight is invalid")


def re_full_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _version() -> tuple[str, tuple[int, int, int]]:
    if bpy is None:
        raise RuntimeError("This script must run inside Blender's bundled Python")
    version_tuple = tuple(int(value) for value in bpy.app.version[:3])
    version_string = ".".join(str(value) for value in version_tuple)
    if version_tuple[:2] != (5, 3):
        raise RuntimeError(f"This prototype targets Blender 5.3.x; detected {version_string}")
    return version_string, version_tuple  # type: ignore[return-value]


def _cycles_preferences() -> Any | None:
    addon = bpy.context.preferences.addons.get("cycles")
    if addon is None:
        try:
            bpy.ops.preferences.addon_enable(module="cycles")
        except Exception:
            return None
        addon = bpy.context.preferences.addons.get("cycles")
    return addon.preferences if addon is not None else None


def _select_gpu(scene: Any) -> str | None:
    preferences = _cycles_preferences()
    if preferences is None:
        return None
    try:
        enum_items = preferences.bl_rna.properties["compute_device_type"].enum_items
        available_types = {item.identifier for item in enum_items}
    except Exception:
        available_types = {"OPTIX", "CUDA", "HIP", "ONEAPI"}
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
        if backend not in available_types:
            continue
        try:
            preferences.compute_device_type = backend
            refresh = getattr(preferences, "refresh_devices", None)
            if callable(refresh):
                refresh()
            else:
                preferences.get_devices()
            devices = list(getattr(preferences, "devices", []))
            gpu_devices = [device for device in devices if getattr(device, "type", "CPU") != "CPU"]
            if not gpu_devices:
                continue
            for device in devices:
                device.use = device in gpu_devices
            scene.cycles.device = "GPU"
            return backend
        except Exception:
            continue
    return None


def _set_device(scene: Any, request: str) -> dict[str, Any]:
    if request == "cpu":
        scene.cycles.device = "CPU"
        return {"device": "CPU", "backend": None, "fallback": False, "gpu_frames": 0}
    backend = _select_gpu(scene)
    if backend is not None:
        return {"device": "GPU", "backend": backend, "fallback": False, "gpu_frames": 0}
    if request == "gpu":
        raise RuntimeError("GPU was requested, but no usable Cycles GPU device was found")
    scene.cycles.device = "CPU"
    return {"device": "CPU", "backend": None, "fallback": False, "gpu_frames": 0}


def _prepare_render(scene: Any, width: int, height: int, fps: int, samples: int) -> None:
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.film_transparent = False
    scene.render.use_file_extension = True


def _safe_render(scene: Any, output_path: Path, device_state: dict[str, Any], request: str) -> None:
    if output_path.is_symlink():
        raise RuntimeError("Blender output path must not be a symbolic link")
    if output_path.exists():
        output_path.unlink()
    scene.render.filepath = str(output_path)
    try:
        result = bpy.ops.render.render(write_still=True)
        if "FINISHED" not in result:
            raise RuntimeError("Cycles did not finish the requested still render")
        if device_state["device"] == "GPU":
            device_state["gpu_frames"] += 1
    except Exception:
        if request != "auto" or device_state["device"] != "GPU":
            raise
        if output_path.exists() and not output_path.is_symlink():
            output_path.unlink()
        scene.cycles.device = "CPU"
        device_state["fallback"] = True
        device_state["device"] = "MIXED" if device_state["gpu_frames"] else "CPU"
        try:
            result = bpy.ops.render.render(write_still=True)
        except Exception as exc:
            raise RuntimeError(
                f"GPU attempt and automatic CPU fallback both failed: {exc}"
            ) from exc
        if "FINISHED" not in result:
            raise RuntimeError("Automatic CPU fallback did not finish the still render")


def _write_result(path: Path, result: dict[str, Any]) -> None:
    if path.is_symlink() or path.exists():
        raise RuntimeError("Blender result file already exists or is a symbolic link")
    encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > 64 * 1024:
        raise RuntimeError("Blender result document exceeded its size limit")
    with path.open("xb") as destination:
        destination.write(encoded)
        destination.flush()
        os.fsync(destination.fileno())


def _set_world(scene: Any, color_hex: str) -> None:
    rgb = [int(color_hex[index : index + 2], 16) / 255.0 for index in (1, 3, 5)]
    linear = [
        component / 12.92 if component <= 0.04045 else ((component + 0.055) / 1.055) ** 2.4
        for component in rgb
    ]
    world = bpy.data.worlds.new("ACS_Background")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (*linear, 1.0)
    background.inputs["Strength"].default_value = 0.8
    scene.world = world


def _make_material(
    name: str, color: tuple[float, float, float, float], roughness: float = 0.8
) -> Any:
    material = bpy.data.materials.new(name)
    material.diffuse_color = color
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled is not None:
        principled.inputs["Base Color"].default_value = color
        principled.inputs["Roughness"].default_value = roughness
    return material


def _add_camera_and_lighting(scene: Any, camera_preset: str) -> None:
    focal_length = {"wide": 40.0, "medium": 50.0, "close": 60.0}[camera_preset]
    camera_data = bpy.data.cameras.new("ACS_Camera")
    camera_data.lens = focal_length
    camera_data.sensor_fit = "AUTO"
    camera = bpy.data.objects.new("ACS_Camera", camera_data)
    scene.collection.objects.link(camera)
    camera.location = (0.0, -5.8, 1.25)
    target = Vector((0.0, 0.0, 1.0))
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera

    for name, location, energy, size in (
        ("ACS_Key", (-3.0, -4.0, 5.0), 850.0, 4.0),
        ("ACS_Fill", (3.0, -2.5, 3.0), 450.0, 5.0),
        ("ACS_Rim", (0.0, 2.5, 4.0), 650.0, 3.0),
    ):
        data = bpy.data.lights.new(name, type="AREA")
        data.energy = energy
        data.shape = "DISK"
        data.size = size
        light = bpy.data.objects.new(name, data)
        scene.collection.objects.link(light)
        light.location = location
        light.rotation_euler = (
            (Vector((0.0, 0.0, 1.0)) - light.location).to_track_quat("-Z", "Y").to_euler()
        )


def _import_character(asset_path: Path) -> tuple[Any, list[Any]]:
    if not hasattr(bpy.ops.import_scene, "gltf"):
        raise RuntimeError("Blender's glTF 2.0 import operator is unavailable")
    before = {obj.name for obj in bpy.data.objects}
    operator = bpy.ops.import_scene.gltf
    properties = operator.get_rna_type().properties
    kwargs: dict[str, Any] = {}
    for name, value in (("import_pack_images", True), ("import_scene_extras", False)):
        try:
            if name in properties:
                kwargs[name] = value
        except Exception:
            continue
    result = operator(filepath=str(asset_path), **kwargs)
    if "FINISHED" not in result:
        raise RuntimeError("Blender glTF importer did not finish")
    imported = [obj for obj in bpy.data.objects if obj.name not in before]
    meshes = [obj for obj in imported if obj.type == "MESH"]
    if not meshes or len(imported) > 512:
        raise RuntimeError("Imported GLB has no usable mesh or exceeds the object limit")
    return bpy.context.scene, imported


def _frame_character(scene: Any, imported: list[Any]) -> Any:
    meshes = [obj for obj in imported if obj.type == "MESH"]
    points: list[Any] = []
    for obj in meshes:
        points.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
    if not points:
        raise RuntimeError("Imported GLB has no bounded mesh geometry")
    minimum = [min(point[axis] for point in points) for axis in range(3)]
    maximum = [max(point[axis] for point in points) for axis in range(3)]
    height = maximum[2] - minimum[2]
    width = maximum[0] - minimum[0]
    depth = maximum[1] - minimum[1]
    if not 0.05 <= height <= 10_000 or max(width, depth) > 10_000:
        raise RuntimeError("Imported character has an unusable or extreme bounding box")
    scale = min(2.0 / height, 2.8 / max(width, depth, 0.1))

    root = bpy.data.objects.new("ACS_CharacterRoot", None)
    scene.collection.objects.link(root)
    root.empty_display_type = "PLAIN_AXES"
    imported_set = set(imported)
    roots = [obj for obj in imported if obj.parent not in imported_set]
    for obj in roots:
        world_matrix = obj.matrix_world.copy()
        obj.parent = root
        obj.matrix_world = world_matrix
    root.scale = (scale, scale, scale)
    root.location = (
        -((minimum[0] + maximum[0]) * 0.5) * scale,
        -((minimum[1] + maximum[1]) * 0.5) * scale,
        -minimum[2] * scale,
    )

    floor_material = _make_material("ACS_FloorMaterial", (0.10, 0.12, 0.15, 1.0))
    bpy.ops.mesh.primitive_plane_add(size=200.0, location=(0.0, 0.0, -0.005))
    floor = bpy.context.object
    floor.name = "ACS_Floor"
    floor.data.materials.append(floor_material)
    return root


def _make_scene(request: dict[str, Any]) -> tuple[Any, Any, dict[str, list[Any]], int, int]:
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    _set_world(scene, request["background_color"])
    _, imported = _import_character(Path(request["asset_path"]))
    root = _frame_character(scene, imported)
    _add_camera_and_lighting(scene, request["camera_preset"])

    shape_targets: dict[str, list[Any]] = {}
    for obj in imported:
        if obj.type != "MESH" or obj.data.shape_keys is None:
            continue
        for key in obj.data.shape_keys.key_blocks:
            if key.name != "Basis":
                shape_targets.setdefault(key.name, []).append(key)

    cues = request["cues"]
    applied = sum(
        1 for cue in cues if cue["action"] == "morph_target" and cue["target"] in shape_targets
    )
    fallback = sum(
        1 for cue in cues if cue["action"] != "morph_target" or cue["target"] not in shape_targets
    )
    width, height = request["resolution"]
    _prepare_render(scene, width, height, request["fps"], request["samples"])
    scene.frame_start = 1
    scene.frame_end = request["frame_count"]
    scene.frame_set(request["frame_start"])
    return scene, root, shape_targets, applied, fallback


def _set_frame_motion(root: Any, frame: int, fps: int, motion: str, base_z: float) -> None:
    if motion == "static":
        root.rotation_euler.z = 0.0
        root.location.z = base_z
        return
    seconds = (frame - 1) / fps
    phase = 2.0 * math.pi * seconds / 3.2
    root.rotation_euler.z = 0.025 * math.sin(phase)
    root.location.z = base_z + 0.012 * (0.5 + 0.5 * math.sin(phase * 0.5))


def _set_mouth_frame(
    shape_targets: dict[str, list[Any]], cues: list[dict[str, Any]], frame: int, fps: int
) -> None:
    for targets in shape_targets.values():
        for target in targets:
            target.value = 0.0
    seconds = (frame - 1) / fps
    for cue in cues:
        if cue["action"] == "morph_target" and cue["start"] <= seconds < cue["end"]:
            for target in shape_targets.get(cue["target"], []):
                target.value = float(cue["weight"])
            break


def _render_preflight(request: dict[str, Any]) -> dict[str, Any]:
    version_string, version_tuple = _version()
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = 16
    scene.render.resolution_y = 16
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    state = _set_device(scene, request["device_request"])

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    camera_data = bpy.data.cameras.new("ACS_PreflightCamera")
    camera = bpy.data.objects.new("ACS_PreflightCamera", camera_data)
    scene.collection.objects.link(camera)
    camera.location = (3.0, -4.0, 3.0)
    camera.rotation_euler = (
        (Vector((0.0, 0.0, 0.0)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    scene.camera = camera
    light_data = bpy.data.lights.new("ACS_PreflightLight", type="AREA")
    light_data.energy = 100.0
    light = bpy.data.objects.new("ACS_PreflightLight", light_data)
    scene.collection.objects.link(light)
    light.location = (1.0, -2.0, 4.0)
    light.rotation_euler = (
        (Vector((0.0, 0.0, 0.0)) - light.location).to_track_quat("-Z", "Y").to_euler()
    )

    output_path = Path(request["result_path"]).parent / "preflight.png"
    _safe_render(scene, output_path, state, request["device_request"])
    if (
        not output_path.is_file()
        or output_path.is_symlink()
        or output_path.stat().st_size > MAX_FRAME_BYTES
    ):
        raise RuntimeError("Cycles preflight did not produce a bounded PNG")
    actual_device = "GPU" if state["device"] == "GPU" else "CPU"
    return {
        "schema_version": 1,
        "mode": "preflight",
        "status": "completed",
        "blender_version": version_string,
        "blender_version_tuple": list(version_tuple),
        "engine": "CYCLES",
        "device_used": actual_device,
        "gpu_backend": state["backend"] if actual_device == "GPU" else None,
        "gpu_fallback": state["fallback"],
    }


def _render_chunk(request: dict[str, Any]) -> dict[str, Any]:
    version_string, version_tuple = _version()
    scene, root, shape_targets, applied, fallback = _make_scene(request)
    state = _set_device(scene, request["device_request"])
    base_z = root.location.z
    frame_start = request["frame_start"]
    frame_end = request["frame_end"]
    output_dir = Path(request["output_dir"])
    for frame in range(frame_start, frame_end + 1):
        scene.frame_set(frame)
        _set_frame_motion(root, frame, request["fps"], request["motion"], base_z)
        _set_mouth_frame(shape_targets, request["cues"], frame, request["fps"])
        output_path = output_dir / f"frame_{frame:06d}.png"
        _safe_render(scene, output_path, state, request["device_request"])
        if (
            output_path.is_symlink()
            or not output_path.is_file()
            or output_path.stat().st_size > MAX_FRAME_BYTES
        ):
            raise RuntimeError("Cycles frame output is missing, symlinked, or oversized")
        with output_path.open("rb") as source:
            header = source.read(24)
        width, height = request["resolution"]
        if (
            len(header) != 24
            or header[:8] != PNG_SIGNATURE
            or header[12:16] != b"IHDR"
            or struct.unpack_from(">II", header, 16) != (width, height)
        ):
            raise RuntimeError("Cycles frame did not match the requested PNG dimensions")
    actual_device = state["device"]
    if actual_device == "MIXED":
        actual_device = "MIXED"
    return {
        "schema_version": 1,
        "mode": "render",
        "status": "completed",
        "blender_version": version_string,
        "blender_version_tuple": list(version_tuple),
        "engine": "CYCLES",
        "device_used": actual_device,
        "gpu_backend": state["backend"] if state["gpu_frames"] or state["fallback"] else None,
        "gpu_fallback": state["fallback"],
        "frame_start": frame_start,
        "frame_end": frame_end,
        "frames_rendered": frame_end - frame_start + 1,
        "applied_morph_cues": applied,
        "static_fallback_cues": fallback,
    }


def main() -> None:
    arguments = sys.argv
    if "--" not in arguments or arguments.index("--") + 2 != len(arguments):
        raise RuntimeError("Expected exactly one private request path after Blender's -- separator")
    request_path = Path(arguments[arguments.index("--") + 1])
    request = _load_request(request_path)
    version_string, version_tuple = _version()
    try:
        result = (
            _render_preflight(request) if request["mode"] == "preflight" else _render_chunk(request)
        )
        _write_result(Path(request["result_path"]), result)
    except Exception as exc:
        failure = {
            "schema_version": 1,
            "mode": request["mode"],
            "status": "failed",
            "blender_version": version_string,
            "blender_version_tuple": list(version_tuple),
            "engine": "CYCLES",
            "device_used": None,
            "error": f"{type(exc).__name__}: {str(exc)[:700]}",
        }
        try:
            _write_result(Path(request["result_path"]), failure)
        except Exception:
            pass
        raise


if __name__ == "__main__":
    main()
