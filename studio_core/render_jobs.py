"""Bounded, checkpointed Blender render prototypes for one character and speech clip.

Blender is an optional external executable. This module never imports bpy in the
notebook process, installs Blender, downloads assets, or starts a render at import time.
The current prototype accepts only a bounded, self-contained GLB and runs
a trusted Blender 5.3.x executable in a resource-limited child process. These
controls are defense-in-depth, not a malware sandbox; never use an untrusted GLB
or executable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import tempfile
import threading
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Literal
from uuid import UUID, uuid4

from pydantic import Field, ValidationError, model_validator

from studio_core.characters import (
    MAX_GLTF_JSON_BYTES,
    CharacterError,
    CharacterStore,
)
from studio_core.lipsync import LipSyncDocument
from studio_core.models import StrictModel, utcnow
from studio_core.speech_jobs import SpeechJobError, SpeechJobService
from studio_core.storage import ProjectStore, StorageError, atomic_write
from studio_core.tts import MAX_TTS_SECONDS

try:
    import fcntl
except ImportError:  # pragma: no cover - Colab/Linux uses flock; threads remain serialized.
    fcntl = None  # type: ignore[assignment]

try:
    import resource
except ImportError:  # pragma: no cover - Blender renders are supported on Linux/Colab only.
    resource = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

RENDER_SCHEMA_VERSION = 1
RENDER_PLAN_SCHEMA_VERSION = 1
RENDER_CHECKPOINT_SCHEMA_VERSION = 1
MAX_RENDER_ASSET_BYTES = 100 * 1024 * 1024
MAX_RENDER_JSON_BYTES = MAX_GLTF_JSON_BYTES
MAX_RENDER_PLAN_BYTES = 16 * 1024 * 1024
MAX_RENDER_JOB_BYTES = 1024 * 1024
MAX_RENDER_CHECKPOINT_BYTES = 1024 * 1024
MAX_RENDER_FRAMES = 240
MAX_RENDER_SECONDS = 10.0
MAX_RENDER_CHUNK_FRAMES = 24
MAX_RENDER_FRAME_BYTES = 64 * 1024 * 1024
MAX_RENDER_TOTAL_FRAME_BYTES = 512 * 1024 * 1024
MAX_RENDER_TOTAL_JOB_BYTES = 1024 * 1024 * 1024
MAX_RENDER_TIMEOUT_SECONDS = 300.0
MAX_PREFLIGHT_TIMEOUT_SECONDS = 120.0
MAX_WORKER_RESULT_BYTES = 64 * 1024
MAX_WORKER_LOG_TAIL_BYTES = 12 * 1024
MAX_RENDER_MEMORY_BYTES = 8 * 1024 * 1024 * 1024
MAX_RENDER_FILE_BYTES = 128 * 1024 * 1024
MAX_RENDER_CPU_SECONDS = 360
MAX_RENDER_OBJECTS = 512
MAX_RENDER_ACCESSORS = 4096
MAX_RENDER_ACCESSOR_VALUES = 2_000_000
MAX_RENDER_MORPH_TARGETS = 32
MAX_RENDER_DEPTH = 64

_GLTF_JSON_CHUNK = 0x4E4F534A
_GLTF_BIN_CHUNK = 0x004E4942
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_UNIT_ID_PATTERN = r"^[1-9][0-9]*:[1-9][0-9]*$"
_SAFE_RESOLUTIONS = {"480x270", "640x360", "960x540"}


class RenderJobError(StorageError):
    """A scene plan, bounded Blender invocation, or render checkpoint is invalid."""


class RenderJobBusyError(RenderJobError):
    """A different render writer currently owns DATA_DIR's render lock."""


class RenderOptions(StrictModel):
    """Conservative one-shot settings; no arbitrary Blender expression is accepted."""

    duration_seconds: float = Field(ge=1.0, le=MAX_RENDER_SECONDS, allow_inf_nan=False)
    fps: Literal[12, 24] = 24
    resolution: Literal["480x270", "640x360", "960x540"] = "640x360"
    samples: Literal[4, 8, 16] = 8
    chunk_frames: int = Field(default=12, ge=1, le=MAX_RENDER_CHUNK_FRAMES)
    camera_preset: Literal["wide", "medium", "close"] = "medium"
    background_color: str = Field(default="#26364A", pattern=r"^#[0-9A-Fa-f]{6}$")
    device: Literal["auto", "cpu", "gpu"] = "auto"
    motion: Literal["gentle_idle", "static"] = "gentle_idle"

    @model_validator(mode="after")
    def bounded_frame_budget(self) -> RenderOptions:
        width, height = (int(part) for part in self.resolution.split("x"))
        if width > 960 or height > 540:
            raise ValueError("Render resolution exceeds the prototype limit.")
        if self.duration_seconds * self.fps > MAX_RENDER_FRAMES + 1e-9:
            raise ValueError(f"A render is limited to {MAX_RENDER_FRAMES} frames.")
        return self


class SceneRenderPlan(StrictModel):
    """Immutable snapshot tying one short image sequence to verified project inputs."""

    schema_version: Literal[1] = RENDER_PLAN_SCHEMA_VERSION
    render_job_id: UUID
    project_id: UUID
    character_id: UUID
    character_name: str = Field(min_length=1, max_length=100)
    character_asset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    speech_job_id: UUID
    unit_id: str = Field(pattern=_UNIT_ID_PATTERN, max_length=16)
    source_audio_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_audio_duration_seconds: float = Field(gt=0, le=MAX_TTS_SECONDS, allow_inf_nan=False)
    frame_count: int = Field(ge=1, le=MAX_RENDER_FRAMES)
    rendered_duration_seconds: float = Field(gt=0, le=MAX_RENDER_SECONDS, allow_inf_nan=False)
    options: RenderOptions
    lip_sync_document: LipSyncDocument | None = None
    created_at: datetime = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def inputs_and_budget_match(self) -> SceneRenderPlan:
        if self.render_job_id.int == 0:
            raise ValueError("Render job ID cannot be empty.")
        if self.frame_count / self.options.fps > self.options.duration_seconds + 1e-9:
            raise ValueError("Frame count exceeds the requested scene duration.")
        if self.frame_count / self.options.fps > self.source_audio_duration_seconds + 1e-9:
            raise ValueError("Rendered frames must not outlast the selected verified audio clip.")
        if abs(self.rendered_duration_seconds - self.frame_count / self.options.fps) > 1e-6:
            raise ValueError("Rendered duration must match the immutable frame count and FPS.")
        if self.lip_sync_document is not None:
            document = self.lip_sync_document
            if (
                document.project_id != self.project_id
                or document.job_id != self.speech_job_id
                or document.unit_id != self.unit_id
                or document.character_id != self.character_id
                or document.character_asset_sha256 != self.character_asset_sha256
                or document.source_audio_sha256 != self.source_audio_sha256
            ):
                raise ValueError("Lip-sync cues do not match the snapshotted scene inputs.")
            if abs(document.audio_duration_seconds - self.source_audio_duration_seconds) > 0.04:
                raise ValueError("Lip-sync and speech-job audio durations do not match.")
        return self


class RenderJob(StrictModel):
    """Small persisted scene-render progress record; checkpoints live per chunk."""

    schema_version: Literal[1] = RENDER_SCHEMA_VERSION
    id: UUID
    project_id: UUID
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    status: Literal["pending", "running", "interrupted", "failed", "completed"] = "pending"
    stage: str = Field(default="pending", min_length=1, max_length=200)
    total_frames: int = Field(ge=1, le=MAX_RENDER_FRAMES)
    total_chunks: int = Field(ge=1, le=MAX_RENDER_FRAMES)
    completed_chunks: int = Field(default=0, ge=0, le=MAX_RENDER_FRAMES)
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    blender_version: str | None = Field(default=None, max_length=200)
    preflight_device: Literal["CPU", "GPU"] | None = None
    error: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def progress_consistent(self) -> RenderJob:
        if self.completed_chunks > self.total_chunks:
            raise ValueError("Completed render chunks cannot exceed the total.")
        if self.status == "completed" and self.completed_chunks != self.total_chunks:
            raise ValueError("A completed render job must validate every chunk checkpoint.")
        return self


class RenderFrameArtifact(StrictModel):
    """Hash and dimensions identity for one generated PNG frame."""

    frame_number: int = Field(ge=1, le=MAX_RENDER_FRAMES)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_size: int = Field(gt=0, le=MAX_RENDER_FRAME_BYTES)


class RenderChunkCheckpoint(StrictModel):
    """One durable chunk; a partial render is never marked complete."""

    schema_version: Literal[1] = RENDER_CHECKPOINT_SCHEMA_VERSION
    render_job_id: UUID
    chunk_index: int = Field(ge=0, le=MAX_RENDER_FRAMES)
    frame_start: int = Field(ge=1, le=MAX_RENDER_FRAMES)
    frame_end: int = Field(ge=1, le=MAX_RENDER_FRAMES)
    recorded_at: datetime = Field(default_factory=utcnow)
    blender_version: str = Field(min_length=1, max_length=200)
    device_used: Literal["CPU", "GPU", "MIXED"]
    gpu_backend: str | None = Field(default=None, max_length=32)
    gpu_fallback: bool = False
    frames: list[RenderFrameArtifact] = Field(min_length=1, max_length=MAX_RENDER_CHUNK_FRAMES)

    @model_validator(mode="after")
    def frame_range_matches_artifacts(self) -> RenderChunkCheckpoint:
        if self.frame_end < self.frame_start:
            raise ValueError("Render checkpoint frame range is invalid.")
        expected = list(range(self.frame_start, self.frame_end + 1))
        if [frame.frame_number for frame in self.frames] != expected:
            raise ValueError("Render checkpoint must include every frame exactly once in order.")
        if self.device_used == "CPU" and self.gpu_backend is not None:
            raise ValueError("CPU render checkpoints cannot specify a GPU backend.")
        if self.gpu_fallback and self.device_used not in {"CPU", "MIXED"}:
            raise ValueError("GPU fallback must finish on CPU or report mixed-device frames.")
        return self


class BlenderWorkerResult(StrictModel):
    """Small, bounded result document emitted by the isolated Blender worker script."""

    schema_version: Literal[1] = 1
    mode: Literal["preflight", "render"]
    status: Literal["completed", "failed"]
    blender_version: str = Field(min_length=1, max_length=200)
    blender_version_tuple: tuple[int, int, int]
    engine: Literal["CYCLES"] = "CYCLES"
    device_used: Literal["CPU", "GPU", "MIXED"] | None = None
    gpu_backend: str | None = Field(default=None, max_length=32)
    gpu_fallback: bool = False
    frame_start: int | None = Field(default=None, ge=1, le=MAX_RENDER_FRAMES)
    frame_end: int | None = Field(default=None, ge=1, le=MAX_RENDER_FRAMES)
    frames_rendered: int = Field(default=0, ge=0, le=MAX_RENDER_CHUNK_FRAMES)
    applied_morph_cues: int = Field(default=0, ge=0, le=20_000)
    static_fallback_cues: int = Field(default=0, ge=0, le=20_000)
    error: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def result_shape_matches_mode(self) -> BlenderWorkerResult:
        if self.blender_version_tuple[:2] != (5, 3):
            raise ValueError("The prototype worker only accepts Blender 5.3.x.")
        if self.status == "completed" and self.device_used is None:
            raise ValueError("A successful Blender worker must report the render device.")
        if self.status == "completed" and self.mode == "render":
            if (
                self.frame_start is None
                or self.frame_end is None
                or self.frames_rendered != self.frame_end - self.frame_start + 1
            ):
                raise ValueError("Render worker result does not match its frame range.")
        if self.status == "failed" and not self.error:
            raise ValueError("Failed Blender worker results require a bounded error message.")
        return self


@dataclass(frozen=True)
class BlenderPreflightResult:
    """Blender version and device selected by a synthetic one-frame Cycles probe."""

    blender_version: str
    device_used: Literal["CPU", "GPU"]
    gpu_backend: str | None = None
    gpu_fallback: bool = False


@dataclass(frozen=True)
class RenderChunkOutcome:
    """Result from one bounded chunk invocation."""

    job: RenderJob
    checkpoint: RenderChunkCheckpoint
    frame_paths: tuple[Path, ...]


_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()
_RENDER_LOCK_WARNING_EMITTED = False


def _thread_lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve(strict=False))
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.Lock())


def _json_no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON contains a duplicate object key.")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"JSON number {value} is not finite.")


def _parse_json(content: bytes, *, label: str) -> object:
    try:
        return json.loads(
            content.decode("utf-8"),
            object_pairs_hook=_json_no_duplicates,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        detail = str(exc).replace("\n", " ")[:200]
        raise RenderJobError(
            f"{label} is invalid or exceeds the JSON parser limits: {detail}"
        ) from exc


def _check_json_tree(value: object) -> None:
    stack: list[tuple[object, int]] = [(value, 0)]
    values_seen = 0
    while stack:
        item, depth = stack.pop()
        values_seen += 1
        if values_seen > 1_000_000 or depth > MAX_RENDER_DEPTH:
            raise RenderJobError("glTF JSON exceeds the scene preflight complexity limit.")
        if isinstance(item, dict):
            stack.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            stack.extend((child, depth + 1) for child in item)
        elif isinstance(item, float) and not math.isfinite(item):
            raise RenderJobError("glTF JSON contains a non-finite number.")


def _bounded_array(document: dict[str, object], key: str, limit: int) -> list[object]:
    value = document.get(key, [])
    if not isinstance(value, list) or len(value) > limit:
        raise RenderJobError(f"glTF {key} must be an array of at most {limit:,} entries.")
    return value


def _is_int(value: object) -> bool:
    return type(value) is int


def validate_render_glb(content: bytes) -> dict[str, object]:
    """Validate a restrictive, self-contained glTF 2.0 subset before Blender sees it.

    This is a bounded structural preflight only. It is not a full glTF validator,
    parser exploit mitigation, malware scanner, or rights/ownership review.
    """
    if not isinstance(content, bytes) or not 20 <= len(content) <= MAX_RENDER_ASSET_BYTES:
        raise RenderJobError(
            f"Scene rendering requires a non-empty GLB no larger than "
            f"{MAX_RENDER_ASSET_BYTES // (1024 * 1024)} MiB."
        )
    magic, version, declared_size = struct.unpack_from("<4sII", content, 0)
    if magic != b"glTF" or version != 2 or declared_size != len(content):
        raise RenderJobError("Character is not a size-consistent binary glTF 2.0 (GLB).")

    offset = 12
    json_chunk: bytes | None = None
    binary_size = 0
    json_count = 0
    binary_count = 0
    first_chunk = True
    while offset < len(content):
        if offset + 8 > len(content):
            raise RenderJobError("GLB contains a truncated chunk header.")
        chunk_size, chunk_type = struct.unpack_from("<II", content, offset)
        offset += 8
        if chunk_size % 4 or offset + chunk_size > len(content):
            raise RenderJobError("GLB contains an invalid or oversized chunk.")
        if first_chunk and chunk_type != _GLTF_JSON_CHUNK:
            raise RenderJobError("GLB's first chunk must be JSON.")
        first_chunk = False
        if chunk_type == _GLTF_JSON_CHUNK:
            json_count += 1
            if json_count > 1 or chunk_size > MAX_RENDER_JSON_BYTES:
                raise RenderJobError("GLB must contain one bounded JSON chunk.")
            json_chunk = content[offset : offset + chunk_size]
        elif chunk_type == _GLTF_BIN_CHUNK:
            binary_count += 1
            if binary_count > 1:
                raise RenderJobError("GLB may contain at most one binary buffer chunk.")
            binary_size = chunk_size
        else:
            raise RenderJobError("GLB contains an unsupported extension chunk.")
        offset += chunk_size
    if offset != len(content) or json_chunk is None:
        raise RenderJobError("GLB is missing a valid JSON chunk.")
    parsed = _parse_json(json_chunk, label="GLB JSON")
    if not isinstance(parsed, dict):
        raise RenderJobError("GLB JSON root must be an object.")
    _check_json_tree(parsed)
    asset = parsed.get("asset")
    if not isinstance(asset, dict) or asset.get("version") != "2.0":
        raise RenderJobError("Scene rendering supports glTF version 2.0 only.")

    for key in ("extensionsUsed", "extensionsRequired"):
        extensions = parsed.get(key, [])
        if not isinstance(extensions, list) or extensions:
            raise RenderJobError("GLB extensions are not accepted by the bounded render prototype.")
    if parsed.get("animations", []):
        raise RenderJobError(
            "Animated GLBs are not accepted; the prototype adds only restrained idle motion."
        )
    if parsed.get("cameras", []):
        raise RenderJobError(
            "GLB camera definitions are not accepted; the prototype creates its own camera."
        )

    nodes = _bounded_array(parsed, "nodes", MAX_RENDER_OBJECTS)
    meshes = _bounded_array(parsed, "meshes", 128)
    accessors = _bounded_array(parsed, "accessors", MAX_RENDER_ACCESSORS)
    buffer_views = _bounded_array(parsed, "bufferViews", MAX_RENDER_ACCESSORS)
    buffers = _bounded_array(parsed, "buffers", 16)
    materials = _bounded_array(parsed, "materials", 256)
    images = _bounded_array(parsed, "images", 64)
    _bounded_array(parsed, "textures", 64)
    skins = _bounded_array(parsed, "skins", 16)
    scenes = _bounded_array(parsed, "scenes", 64)
    if not meshes:
        raise RenderJobError("GLB must contain at least one mesh for the single-character stage.")
    primitive_count = 0
    for mesh_index, mesh in enumerate(meshes):
        if not isinstance(mesh, dict) or not isinstance(mesh.get("primitives", []), list):
            raise RenderJobError(f"glTF mesh {mesh_index} has invalid primitives.")
        primitives = mesh.get("primitives", [])
        primitive_count += len(primitives)
        if not primitives or primitive_count > 512:
            raise RenderJobError("Each GLB mesh needs primitives and the total is capped at 512.")
        mesh_weights = mesh.get("weights")
        if mesh_weights is not None and (
            not isinstance(mesh_weights, list)
            or len(mesh_weights) > MAX_RENDER_MORPH_TARGETS
            or any(
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(float(weight))
                or abs(float(weight)) > 2.0
                for weight in mesh_weights
            )
        ):
            raise RenderJobError("GLB mesh contains invalid or excessive morph weights.")
        for primitive in primitives:
            if not isinstance(primitive, dict):
                raise RenderJobError("glTF mesh primitive must be an object.")
            attributes = primitive.get("attributes")
            if not isinstance(attributes, dict) or "POSITION" not in attributes:
                raise RenderJobError("Every GLB mesh primitive must have a POSITION accessor.")
            for accessor_index in attributes.values():
                if not _is_int(accessor_index) or not 0 <= accessor_index < len(accessors):
                    raise RenderJobError("GLB primitive references an invalid vertex accessor.")
            indices = primitive.get("indices")
            if indices is not None and (not _is_int(indices) or not 0 <= indices < len(accessors)):
                raise RenderJobError("GLB primitive references an invalid indices accessor.")
            material = primitive.get("material")
            if material is not None and (
                not _is_int(material) or not 0 <= material < len(materials)
            ):
                raise RenderJobError("GLB primitive references an invalid material.")
            targets = primitive.get("targets", [])
            if not isinstance(targets, list) or len(targets) > MAX_RENDER_MORPH_TARGETS:
                raise RenderJobError("GLB primitive exceeds the morph-target preflight limit.")
            for target in targets:
                if not isinstance(target, dict):
                    raise RenderJobError("GLB morph target must be an object.")
                for accessor_index in target.values():
                    if not _is_int(accessor_index) or not 0 <= accessor_index < len(accessors):
                        raise RenderJobError("GLB morph target references an invalid accessor.")

    total_accessor_values = 0
    for index, accessor in enumerate(accessors):
        if not isinstance(accessor, dict) or "sparse" in accessor:
            raise RenderJobError("GLB accessors must be plain objects without sparse data.")
        count = accessor.get("count")
        if not _is_int(count) or not 1 <= count <= MAX_RENDER_ACCESSOR_VALUES:
            raise RenderJobError(f"GLB accessor {index} has an invalid or oversized count.")
        if accessor.get("type") not in {"SCALAR", "VEC2", "VEC3", "VEC4", "MAT2", "MAT3", "MAT4"}:
            raise RenderJobError(f"GLB accessor {index} has an unsupported type.")
        if accessor.get("componentType") not in {5120, 5121, 5122, 5123, 5125, 5126}:
            raise RenderJobError(f"GLB accessor {index} has an unsupported component type.")
        total_accessor_values += count
        if total_accessor_values > MAX_RENDER_ACCESSOR_VALUES:
            raise RenderJobError("GLB exceeds the aggregate accessor-value limit.")
        for bound in ("min", "max"):
            values = accessor.get(bound, [])
            if not isinstance(values, list) or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or abs(float(value)) > 1_000_000
                for value in values
            ):
                raise RenderJobError(f"GLB accessor {index} has invalid bounds.")

    if len(buffers) != 1 or not isinstance(buffers[0], dict):
        raise RenderJobError("Renderable GLB must contain exactly one embedded BIN buffer.")
    buffer = buffers[0]
    buffer_bytes = buffer.get("byteLength")
    if not _is_int(buffer_bytes) or not 1 <= buffer_bytes <= MAX_RENDER_ASSET_BYTES:
        raise RenderJobError("GLB buffer has an invalid or oversized byte length.")
    if "uri" in buffer or binary_size == 0:
        raise RenderJobError("Renderable GLB buffers must be stored in the binary BIN chunk.")
    if buffer_bytes > binary_size or binary_size - buffer_bytes > 3:
        raise RenderJobError("GLB buffer declaration does not match the embedded BIN chunk.")

    for index, view in enumerate(buffer_views):
        if not isinstance(view, dict):
            raise RenderJobError(f"GLB bufferView {index} must be an object.")
        buffer_index = view.get("buffer")
        byte_length = view.get("byteLength")
        byte_offset = view.get("byteOffset", 0)
        if (
            not _is_int(buffer_index)
            or not 0 <= buffer_index < len(buffers)
            or not _is_int(byte_length)
            or not 0 <= byte_length <= MAX_RENDER_ASSET_BYTES
            or not _is_int(byte_offset)
            or byte_offset < 0
        ):
            raise RenderJobError(f"GLB bufferView {index} has invalid bounds.")
        if byte_offset + byte_length > buffers[buffer_index]["byteLength"]:
            raise RenderJobError(f"GLB bufferView {index} exceeds its GLB buffer.")
    for index, accessor in enumerate(accessors):
        view_index = accessor.get("bufferView")
        if view_index is not None and (
            not _is_int(view_index) or not 0 <= view_index < len(buffer_views)
        ):
            raise RenderJobError(f"GLB accessor {index} references an invalid bufferView.")
        if view_index is None and "sparse" not in accessor:
            raise RenderJobError(f"GLB accessor {index} must reference a bufferView.")

    for index, image in enumerate(images):
        if not isinstance(image, dict):
            raise RenderJobError(f"GLB image {index} must be an object.")
        uri = image.get("uri")
        if uri is not None:
            if (
                not isinstance(uri, str)
                or len(uri) > len(content)
                or not uri.lower().startswith(("data:image/png;", "data:image/jpeg;"))
            ):
                raise RenderJobError(
                    "GLB images must be embedded PNG/JPEG data URIs or bufferViews."
                )
        elif "bufferView" not in image:
            raise RenderJobError("GLB images must be embedded in the GLB package.")
        if "bufferView" in image and (
            not _is_int(image["bufferView"])
            or not 0 <= image["bufferView"] < len(buffer_views)
            or image.get("mimeType") not in {"image/png", "image/jpeg"}
        ):
            raise RenderJobError("GLB image bufferView or MIME type is unsupported.")
    for index, skin in enumerate(skins):
        if not isinstance(skin, dict):
            raise RenderJobError(f"GLB skin {index} must be an object.")
        joints = skin.get("joints", [])
        if not isinstance(joints, list) or len(joints) > MAX_RENDER_OBJECTS:
            raise RenderJobError("GLB skin has too many joints.")
        if any(not _is_int(joint) or not 0 <= joint < len(nodes) for joint in joints):
            raise RenderJobError("GLB skin references an invalid joint node.")
        skeleton = skin.get("skeleton")
        if skeleton is not None and (not _is_int(skeleton) or not 0 <= skeleton < len(nodes)):
            raise RenderJobError("GLB skin references an invalid skeleton node.")
        bind_accessor = skin.get("inverseBindMatrices")
        if bind_accessor is not None and (
            not _is_int(bind_accessor) or not 0 <= bind_accessor < len(accessors)
        ):
            raise RenderJobError("GLB skin references invalid inverse-bind matrices.")
    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise RenderJobError(f"GLB node {index} must be an object.")
        mesh_index = node.get("mesh")
        if mesh_index is not None and (
            not _is_int(mesh_index) or not 0 <= mesh_index < len(meshes)
        ):
            raise RenderJobError("GLB node references an invalid mesh.")
        if "camera" in node:
            raise RenderJobError("GLB node camera references are not accepted in this prototype.")
        skin_index = node.get("skin")
        if skin_index is not None and (not _is_int(skin_index) or not 0 <= skin_index < len(skins)):
            raise RenderJobError("GLB node references an invalid skin.")
        children = node.get("children", [])
        if not isinstance(children, list) or len(children) > MAX_RENDER_OBJECTS:
            raise RenderJobError("GLB node has too many children.")
        if any(not _is_int(child) or not 0 <= child < len(nodes) for child in children):
            raise RenderJobError("GLB node references an invalid child node.")
        node_weights = node.get("weights")
        if node_weights is not None and (
            not isinstance(node_weights, list)
            or len(node_weights) > MAX_RENDER_MORPH_TARGETS
            or any(
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(float(weight))
                or abs(float(weight)) > 2.0
                for weight in node_weights
            )
        ):
            raise RenderJobError("GLB node contains invalid or excessive morph weights.")
        for transform_name, expected_length in (
            ("translation", 3),
            ("rotation", 4),
            ("scale", 3),
            ("matrix", 16),
        ):
            values = node.get(transform_name)
            if values is not None and (
                not isinstance(values, list)
                or len(values) != expected_length
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or abs(float(value)) > 10_000
                    for value in values
                )
            ):
                raise RenderJobError(f"GLB node {index} has an invalid {transform_name}.")
    for scene_index, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            raise RenderJobError(f"GLB scene {scene_index} must be an object.")
        roots = scene.get("nodes", [])
        if not isinstance(roots, list) or len(roots) > MAX_RENDER_OBJECTS:
            raise RenderJobError("GLB scene has too many root nodes.")
        if any(not _is_int(node) or not 0 <= node < len(nodes) for node in roots):
            raise RenderJobError("GLB scene references an invalid root node.")
    default_scene = parsed.get("scene")
    if default_scene is not None and (
        not _is_int(default_scene) or not 0 <= default_scene < len(scenes)
    ):
        raise RenderJobError("GLB default scene index is invalid.")
    if len(nodes) > MAX_RENDER_OBJECTS or len(scenes) > 64:
        raise RenderJobError("GLB scene graph exceeds the prototype limit.")
    return parsed


def _validate_png(path: Path, expected_size: tuple[int, int]) -> tuple[int, str]:
    try:
        if path.is_symlink() or not path.is_file():
            raise RenderJobError("Blender output is not a regular PNG frame.")
        size = path.stat().st_size
        if not 45 <= size <= MAX_RENDER_FRAME_BYTES:
            raise RenderJobError("Blender PNG frame is empty or exceeds the size limit.")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
            expected_hash = digest.hexdigest()
        seen_header = False
        seen_image_data = False
        seen_end = False
        chunks_seen = 0
        with path.open("rb") as source:
            if source.read(8) != _PNG_SIGNATURE:
                raise RenderJobError("Blender output PNG has an invalid signature.")
            while True:
                prefix = source.read(8)
                if len(prefix) != 8:
                    raise RenderJobError("Blender output PNG is truncated before IEND.")
                chunk_length = struct.unpack_from(">I", prefix)[0]
                chunk_type = prefix[4:8]
                if chunk_length > MAX_RENDER_FRAME_BYTES or chunk_length > size:
                    raise RenderJobError("Blender output PNG has an oversized chunk.")
                chunks_seen += 1
                if chunks_seen > 10_000:
                    raise RenderJobError("Blender output PNG has too many chunks.")
                checksum = zlib.crc32(chunk_type)
                if chunk_type == b"IHDR":
                    if seen_header or chunks_seen != 1 or chunk_length != 13:
                        raise RenderJobError("Blender output PNG has an invalid IHDR chunk.")
                    data = source.read(chunk_length)
                    if len(data) != chunk_length:
                        raise RenderJobError("Blender output PNG has a truncated IHDR chunk.")
                    checksum = zlib.crc32(data, checksum)
                    width, height, bit_depth, color_type = struct.unpack_from(">IIBB", data)
                    if (
                        (width, height) != expected_size
                        or bit_depth != 8
                        or color_type not in {2, 6}
                    ):
                        raise RenderJobError(
                            "Blender output PNG dimensions or pixel format are invalid."
                        )
                    if data[10] != 0 or data[11] != 0 or data[12] != 0:
                        raise RenderJobError(
                            "Blender output PNG uses an unsupported compression/filter mode."
                        )
                    seen_header = True
                else:
                    if not seen_header:
                        raise RenderJobError("Blender output PNG is missing its IHDR chunk.")
                    if chunk_type == b"IDAT":
                        seen_image_data = True
                    if chunk_type == b"IEND" and (chunk_length != 0 or not seen_image_data):
                        raise RenderJobError("Blender output PNG has an invalid IEND chunk.")
                    remaining = chunk_length
                    while remaining:
                        block = source.read(min(1024 * 1024, remaining))
                        if not block:
                            raise RenderJobError("Blender output PNG contains a truncated chunk.")
                        checksum = zlib.crc32(block, checksum)
                        remaining -= len(block)
                crc_bytes = source.read(4)
                if len(crc_bytes) != 4 or struct.unpack(">I", crc_bytes)[0] != checksum:
                    raise RenderJobError("Blender output PNG chunk checksum is invalid.")
                if chunk_type == b"IEND":
                    if not seen_header or source.read(1):
                        raise RenderJobError(
                            "Blender output PNG has trailing bytes or no valid header."
                        )
                    seen_end = True
                    break
        if not (seen_header and seen_image_data and seen_end):
            raise RenderJobError("Blender output is not a complete PNG frame.")
        return size, expected_hash
    except RenderJobError:
        raise
    except (OSError, ValueError, struct.error, zlib.error) as exc:
        raise RenderJobError("Could not verify Blender PNG output.") from exc


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _safe_remove_tree(path: Path, allowed_root: Path) -> None:
    try:
        root = allowed_root.resolve(strict=True)
        if path.is_symlink():
            resolved_parent = path.parent.resolve(strict=True)
            resolved_parent.relative_to(root)
            path.unlink()
            return
        resolved = path.resolve(strict=False)
        resolved.relative_to(root)
        if path.exists():
            shutil.rmtree(path)
    except (OSError, ValueError) as exc:
        raise RenderJobError("Could not safely clear an incomplete render chunk.") from exc


class SceneRenderStore:
    """Per-project render plans, job records, and verified PNG chunk checkpoints."""

    def __init__(self, projects: ProjectStore):
        self.projects = projects
        self.settings = projects.settings
        try:
            self.settings.initialise()
        except OSError as exc:
            raise RenderJobError(f"Could not initialise scene-render storage: {exc}") from exc

    def _project_frames_dir(self, project_id: UUID | str, *, create: bool) -> Path:
        try:
            project = UUID(str(project_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise RenderJobError("Invalid project ID for scene rendering.") from exc
        self.projects.load(project)
        project_dir = self.projects.project_path(project)
        frames_dir = project_dir / "frames"
        try:
            if project_dir.is_symlink() or frames_dir.is_symlink():
                raise RenderJobError("Project frame paths must not contain symbolic links.")
            project_root = project_dir.resolve(strict=True)
            project_root.relative_to(self.settings.projects_dir.resolve(strict=True))
            if create:
                frames_dir.mkdir(parents=False, exist_ok=True)
            elif not frames_dir.exists():
                raise RenderJobError("Project render directory is missing.")
            frames_dir.resolve(strict=True).relative_to(project_root)
            return frames_dir
        except RenderJobError:
            raise
        except (OSError, ValueError) as exc:
            raise RenderJobError("Could not access the project's render directory safely.") from exc

    def _job_dir(
        self, project_id: UUID | str, render_job_id: UUID | str, *, create: bool = False
    ) -> Path:
        try:
            render_uuid = UUID(str(render_job_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise RenderJobError("Invalid render job ID.") from exc
        frames_dir = self._project_frames_dir(project_id, create=create)
        job_dir = frames_dir / str(render_uuid)
        if job_dir.is_symlink():
            raise RenderJobError("Scene-render job directory must not be a symbolic link.")
        try:
            if create:
                job_dir.mkdir(parents=False, exist_ok=False)
            elif not job_dir.is_dir():
                raise RenderJobError("Scene-render job was not found in this project.")
            job_dir.resolve(strict=True).relative_to(frames_dir.resolve(strict=True))
            return job_dir
        except RenderJobError:
            raise
        except (OSError, ValueError) as exc:
            raise RenderJobError("Could not access scene-render job storage safely.") from exc

    def job_directory(self, project_id: UUID | str, render_job_id: UUID | str) -> Path:
        return self._job_dir(project_id, render_job_id)

    @staticmethod
    def _read_model(
        path: Path,
        model_type: type[RenderJob] | type[SceneRenderPlan] | type[RenderChunkCheckpoint],
        label: str,
    ):
        if path.is_symlink():
            raise RenderJobError(f"{label} must not be a symbolic link.")
        try:
            limit = {
                RenderJob: MAX_RENDER_JOB_BYTES,
                SceneRenderPlan: MAX_RENDER_PLAN_BYTES,
                RenderChunkCheckpoint: MAX_RENDER_CHECKPOINT_BYTES,
            }[model_type]
            if path.stat().st_size > limit:
                raise RenderJobError(f"{label} exceeds the bounded storage limit.")
            data = _parse_json(path.read_bytes(), label=label)
            if not isinstance(data, dict):
                raise RenderJobError(f"{label} JSON root must be an object.")
            return model_type.model_validate(data)
        except RenderJobError:
            raise
        except FileNotFoundError as exc:
            raise RenderJobError(
                f"{label} is missing; this render cannot be resumed safely."
            ) from exc
        except (OSError, ValidationError, RecursionError) as exc:
            raise RenderJobError(f"Could not read {label} safely.") from exc

    def create(self, job: RenderJob, plan: SceneRenderPlan) -> RenderJob:
        plan_bytes = (plan.model_dump_json(indent=2) + "\n").encode("utf-8")
        if len(plan_bytes) > MAX_RENDER_PLAN_BYTES:
            raise RenderJobError("Scene-render plan exceeds the configured size limit.")
        digest = _sha256_bytes(plan_bytes)
        if (
            job.id != plan.render_job_id
            or job.project_id != plan.project_id
            or job.plan_sha256 != digest
            or job.total_frames != plan.frame_count
            or job.status != "pending"
            or job.completed_chunks != 0
        ):
            raise RenderJobError("Scene-render metadata does not match its immutable plan.")
        job_dir = self._job_dir(job.project_id, job.id, create=True)
        try:
            atomic_write(job_dir / "plan.json", plan_bytes.decode("utf-8"))
            atomic_write(job_dir / "job.json", job.model_dump_json(indent=2) + "\n")
        except Exception:
            try:
                _safe_remove_tree(job_dir, job_dir.parent)
            except RenderJobError:
                logger.warning("Could not clean incomplete render job directory %s", job_dir)
            raise
        return job

    def load(self, project_id: UUID | str, render_job_id: UUID | str) -> RenderJob:
        job_uuid = UUID(str(render_job_id))
        job_dir = self._job_dir(project_id, job_uuid)
        job = self._read_model(job_dir / "job.json", RenderJob, "scene-render metadata")
        if job.id != job_uuid or job.project_id != UUID(str(project_id)):
            raise RenderJobError("Scene-render job IDs do not match its storage directory.")
        return job

    def load_plan(self, project_id: UUID | str, render_job_id: UUID | str) -> SceneRenderPlan:
        job_dir = self._job_dir(project_id, render_job_id)
        plan = self._read_model(job_dir / "plan.json", SceneRenderPlan, "scene-render plan")
        if plan.project_id != UUID(str(project_id)) or plan.render_job_id != UUID(
            str(render_job_id)
        ):
            raise RenderJobError("Scene-render plan IDs do not match its storage directory.")
        job = self.load(project_id, render_job_id)
        content = (job_dir / "plan.json").read_bytes()
        if _sha256_bytes(content) != job.plan_sha256:
            raise RenderJobError("Scene-render plan hash no longer matches its progress record.")
        return plan

    def save(self, job: RenderJob) -> RenderJob:
        job_dir = self._job_dir(job.project_id, job.id)
        path = job_dir / "job.json"
        if path.is_symlink():
            raise RenderJobError("Scene-render metadata must not be a symbolic link.")
        updated = RenderJob.model_validate(
            job.model_copy(update={"updated_at": utcnow()}).model_dump()
        )
        atomic_write(path, updated.model_dump_json(indent=2) + "\n")
        return updated

    def list(self, project_id: UUID | str) -> list[RenderJob]:
        frames_dir = self._project_frames_dir(project_id, create=False)
        try:
            entries = sorted(frames_dir.iterdir())
        except OSError as exc:
            raise RenderJobError("Could not list scene-render jobs.") from exc
        jobs: list[RenderJob] = []
        for entry in entries:
            if not entry.is_dir() or entry.is_symlink() or entry.name.startswith("."):
                continue
            if not (entry / "job.json").is_file():
                continue
            try:
                jobs.append(self.load(project_id, entry.name))
            except RenderJobError as exc:
                logger.warning("Skipping unreadable scene-render job %s: %s", entry.name, exc)
        return sorted(jobs, key=lambda item: (item.created_at, str(item.id)))

    def _chunk_paths(
        self, project_id: UUID | str, render_job_id: UUID | str, chunk_index: int, *, create: bool
    ) -> tuple[Path, Path]:
        if type(chunk_index) is not int or not 0 <= chunk_index < MAX_RENDER_FRAMES:
            raise RenderJobError("Invalid scene-render chunk index.")
        job_dir = self._job_dir(project_id, render_job_id)
        chunks_root = job_dir / "chunks"
        if chunks_root.is_symlink():
            raise RenderJobError("Scene-render chunks directory must not be a symbolic link.")
        try:
            if create:
                chunks_root.mkdir(parents=False, exist_ok=True)
            elif not chunks_root.is_dir():
                raise RenderJobError("Scene-render chunk directory is missing.")
            chunks_root.resolve(strict=True).relative_to(job_dir.resolve(strict=True))
            chunk_dir = chunks_root / f"chunk-{chunk_index:04d}"
            if chunk_dir.is_symlink():
                raise RenderJobError("Scene-render chunk must not be a symbolic link.")
            if create:
                chunk_dir.mkdir(parents=False, exist_ok=True)
            elif not chunk_dir.is_dir():
                raise RenderJobError("Scene-render chunk output is missing.")
            chunk_dir.resolve(strict=True).relative_to(chunks_root.resolve(strict=True))
            frames_dir = chunk_dir / "frames"
            if frames_dir.is_symlink():
                raise RenderJobError("Scene-render frame output must not be a symbolic link.")
            if create:
                frames_dir.mkdir(parents=False, exist_ok=True)
            elif not frames_dir.is_dir():
                raise RenderJobError("Scene-render frame output is missing.")
            frames_dir.resolve(strict=True).relative_to(chunk_dir.resolve(strict=True))
            checkpoint = chunk_dir / "checkpoint.json"
            if checkpoint.is_symlink():
                raise RenderJobError("Scene-render checkpoint must not be a symbolic link.")
            return frames_dir, checkpoint
        except RenderJobError:
            raise
        except (OSError, ValueError) as exc:
            raise RenderJobError("Could not access scene-render chunk storage safely.") from exc

    def save_checkpoint(self, project_id: UUID | str, checkpoint: RenderChunkCheckpoint) -> None:
        _, path = self._chunk_paths(
            project_id,
            checkpoint.render_job_id,
            checkpoint.chunk_index,
            create=False,
        )
        atomic_write(path, checkpoint.model_dump_json(indent=2) + "\n")

    def load_checkpoint(
        self, project_id: UUID | str, render_job_id: UUID | str, chunk_index: int
    ) -> RenderChunkCheckpoint | None:
        if type(chunk_index) is not int or not 0 <= chunk_index < MAX_RENDER_FRAMES:
            raise RenderJobError("Invalid scene-render chunk index.")
        job_dir = self._job_dir(project_id, render_job_id)
        chunks_root = job_dir / "chunks"
        if chunks_root.is_symlink():
            raise RenderJobError("Scene-render chunks directory must not be a symbolic link.")
        if not chunks_root.is_dir():
            return None
        chunks_real = chunks_root.resolve(strict=True)
        chunks_real.relative_to(job_dir.resolve(strict=True))
        chunk_dir = chunks_root / f"chunk-{chunk_index:04d}"
        if chunk_dir.is_symlink():
            raise RenderJobError("Scene-render chunk must not be a symbolic link.")
        if not chunk_dir.is_dir():
            return None
        chunk_dir.resolve(strict=True).relative_to(chunks_real)
        checkpoint_path = chunk_dir / "checkpoint.json"
        if not checkpoint_path.exists():
            return None
        checkpoint = self._read_model(
            checkpoint_path, RenderChunkCheckpoint, "render chunk checkpoint"
        )
        if (
            checkpoint.render_job_id != UUID(str(render_job_id))
            or checkpoint.chunk_index != chunk_index
        ):
            raise RenderJobError("Render checkpoint IDs do not match their storage path.")
        return checkpoint

    def remove_chunk(
        self, project_id: UUID | str, render_job_id: UUID | str, chunk_index: int
    ) -> None:
        job_dir = self._job_dir(project_id, render_job_id)
        chunks_root = job_dir / "chunks"
        if chunks_root.is_symlink():
            raise RenderJobError("Scene-render chunks directory must not be a symbolic link.")
        chunk_dir = chunks_root / f"chunk-{chunk_index:04d}"
        try:
            if chunk_dir.exists() or chunk_dir.is_symlink():
                _safe_remove_tree(chunk_dir, chunks_root.resolve(strict=True))
        except OSError as exc:
            raise RenderJobError("Could not remove incomplete render chunk.") from exc

    def output_frames_dir(
        self, project_id: UUID | str, render_job_id: UUID | str, chunk_index: int, *, create: bool
    ) -> Path:
        frames_dir, _ = self._chunk_paths(project_id, render_job_id, chunk_index, create=create)
        return frames_dir

    @contextmanager
    def writer_lock(self) -> Iterator[None]:
        lock_path = self.settings.data_dir / ".render-jobs.lock"
        thread_lock = _thread_lock_for(lock_path)
        if not thread_lock.acquire(blocking=False):
            raise RenderJobBusyError("Another scene-render worker is active in this notebook.")
        lock_file = None
        global _RENDER_LOCK_WARNING_EMITTED
        try:
            if fcntl is not None:
                try:
                    lock_file = lock_path.open("a+b")
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if lock_file is not None:
                        lock_file.close()
                        lock_file = None
                    if exc.errno in {11, 13}:
                        raise RenderJobBusyError(
                            "Another notebook/runtime holds the render lock for this DATA_DIR."
                        ) from exc
                    if not _RENDER_LOCK_WARNING_EMITTED:
                        logger.warning(
                            "Filesystem advisory locks are unavailable for scene rendering; "
                            "only this process is serialized."
                        )
                        _RENDER_LOCK_WARNING_EMITTED = True
            yield
        finally:
            if lock_file is not None:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                finally:
                    lock_file.close()
            thread_lock.release()


def _resource_limits() -> None:
    """Apply conservative Linux process limits in the child immediately before exec."""
    if resource is None:  # pragma: no cover - Blender child requires POSIX limits.
        raise RuntimeError("POSIX resource limits are required for Blender rendering.")

    def set_limit(limit_kind: int, soft_limit: int, hard_limit: int | None = None) -> None:
        _, current_hard = resource.getrlimit(limit_kind)
        if current_hard != resource.RLIM_INFINITY:
            hard = min(hard_limit or soft_limit, current_hard)
        else:
            hard = hard_limit or soft_limit
        soft = min(soft_limit, hard)
        resource.setrlimit(limit_kind, (soft, hard))

    set_limit(resource.RLIMIT_CPU, MAX_RENDER_CPU_SECONDS, MAX_RENDER_CPU_SECONDS + 5)
    set_limit(resource.RLIMIT_FSIZE, MAX_RENDER_FILE_BYTES)
    set_limit(resource.RLIMIT_NOFILE, 256)
    set_limit(resource.RLIMIT_CORE, 0)
    if hasattr(resource, "RLIMIT_AS"):
        set_limit(resource.RLIMIT_AS, MAX_RENDER_MEMORY_BYTES)


class BlenderRunner:
    """Invoke trusted Blender 5.3.x via an offline, no-shell, bounded child process."""

    def __init__(
        self,
        settings_root: Path,
        executable: str = "blender",
        timeout_seconds: float = MAX_RENDER_TIMEOUT_SECONDS,
    ) -> None:
        if not isinstance(executable, str) or not executable.strip() or "\x00" in executable:
            raise RenderJobError("Enter a trusted Blender executable name or absolute path.")
        if (
            not math.isfinite(timeout_seconds)
            or not 1.0 <= timeout_seconds <= MAX_RENDER_TIMEOUT_SECONDS
        ):
            raise RenderJobError(
                f"Blender chunk timeout must be from 1 to {MAX_RENDER_TIMEOUT_SECONDS:g} seconds."
            )
        if os.name != "posix" or resource is None:
            raise RenderJobError("Guarded Blender rendering currently requires Linux/POSIX limits.")
        self.settings_root = Path(settings_root)
        self.executable = executable.strip()
        self.timeout_seconds = timeout_seconds

    def _private_root(self) -> Path:
        if self.settings_root.is_symlink():
            raise RenderJobError("Blender private scratch storage must not be a symbolic link.")
        try:
            self.settings_root.mkdir(parents=True, exist_ok=True)
            root = self.settings_root.resolve(strict=True)
            if not root.is_dir():
                raise RenderJobError("Blender private scratch storage must be a directory.")
            return root
        except RenderJobError:
            raise
        except OSError as exc:
            raise RenderJobError("Could not prepare Blender private scratch storage.") from exc

    def _resolve_executable(self) -> str:
        if os.sep in self.executable or (os.altsep and os.altsep in self.executable):
            try:
                candidate = Path(self.executable).expanduser().resolve(strict=True)
            except OSError as exc:
                raise RenderJobError(
                    "Blender executable was not found at the entered path."
                ) from exc
            found = str(candidate)
        else:
            found = shutil.which(self.executable) or ""
        path = Path(found) if found else None
        if path is None or not path.is_file() or not os.access(path, os.X_OK):
            raise RenderJobError(
                "Blender was not found or is not executable. Install a trusted Blender 5.3.x "
                "release separately; this project does not download or install it."
            )
        return str(path)

    def _child_environment(self, workdir: Path, device: str) -> dict[str, str]:
        environment = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(workdir),
            "TMPDIR": str(workdir),
            "TEMP": str(workdir),
            "TMP": str(workdir),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "BLENDER_USER_CONFIG": str(workdir / "config"),
            "BLENDER_USER_SCRIPTS": str(workdir / "scripts"),
        }
        # CUDA loader paths and device visibility are needed for the Colab GPU probe;
        # tokens, proxy credentials, PYTHONPATH and general user variables are omitted.
        for key in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
            if key in os.environ:
                environment[key] = os.environ[key]
        if device == "cpu":
            environment["CUDA_VISIBLE_DEVICES"] = ""
            environment["NVIDIA_VISIBLE_DEVICES"] = ""
        return environment

    @staticmethod
    def _tail(path: Path) -> str:
        try:
            with path.open("rb") as source:
                source.seek(0, os.SEEK_END)
                size = source.tell()
                source.seek(max(0, size - MAX_WORKER_LOG_TAIL_BYTES))
                return source.read(MAX_WORKER_LOG_TAIL_BYTES).decode("utf-8", errors="replace")
        except OSError:
            return ""

    @staticmethod
    def _terminate_group(process: subprocess.Popen[bytes]) -> None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (OSError, AttributeError):
            try:
                process.terminate()
            except OSError:
                pass
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (OSError, AttributeError):
                try:
                    process.kill()
                except OSError:
                    pass
            try:
                process.wait(timeout=5.0)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def _launch(
        self, command: list[str], *, workdir: Path, timeout: float, device: str = "auto"
    ) -> tuple[int, str]:
        log_path = workdir / "blender.log"
        if log_path.exists() or log_path.is_symlink():
            raise RenderJobError("Blender private log path already exists.")
        try:
            with log_path.open("xb") as log_file:
                process = subprocess.Popen(
                    command,
                    cwd=workdir,
                    env=self._child_environment(workdir, device),
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    shell=False,
                    close_fds=True,
                    start_new_session=True,
                    preexec_fn=_resource_limits,
                )
                try:
                    return_code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired as exc:
                    self._terminate_group(process)
                    raise RenderJobError(
                        f"Blender exceeded the {timeout:g}-second bounded process timeout; "
                        "the partial chunk was not checkpointed."
                    ) from exc
        except RenderJobError:
            raise
        except FileNotFoundError as exc:
            raise RenderJobError("Blender executable disappeared before launch.") from exc
        except PermissionError as exc:
            raise RenderJobError("The selected Blender executable could not be launched.") from exc
        except OSError as exc:
            raise RenderJobError(f"Could not start the guarded Blender process: {exc}") from exc
        return return_code, self._tail(log_path)

    def version(self) -> str:
        """Check the selected binary without importing any user asset."""
        executable = self._resolve_executable()
        root = self._private_root()
        try:
            with tempfile.TemporaryDirectory(prefix=".blender-version-", dir=root) as temporary:
                workdir = Path(temporary)
                code, tail = self._launch(
                    [executable, "--version"],
                    workdir=workdir,
                    timeout=min(15.0, self.timeout_seconds),
                )
        except RenderJobError:
            raise
        except OSError as exc:
            raise RenderJobError(
                "Could not prepare the Blender version-check scratch area."
            ) from exc
        if code != 0:
            raise RenderJobError(f"Blender version check failed: {tail[-1000:]}")
        first_line = next((line.strip() for line in tail.splitlines() if line.strip()), "")
        prefix = "Blender "
        if not first_line.startswith(prefix):
            raise RenderJobError("Blender version output was not recognized.")
        version = first_line[len(prefix) :].split()[0]
        pieces = version.split(".")
        if len(pieces) < 2 or pieces[0:2] != ["5", "3"]:
            raise RenderJobError(
                f"This prototype targets Blender 5.3.x; the selected executable reports {version}."
            )
        return version[:200]

    def _run_worker(
        self, request: dict[str, object], *, workdir: Path, timeout: float
    ) -> BlenderWorkerResult:
        try:
            root = self._private_root()
            workdir_real = workdir.resolve(strict=True)
            workdir_real.relative_to(root)
        except (OSError, ValueError) as exc:
            raise RenderJobError(
                "Blender worker scratch path must stay under DATA_DIR/cache."
            ) from exc
        worker_script = Path(__file__).with_name("blender_worker.py")
        if worker_script.is_symlink() or not worker_script.is_file():
            raise RenderJobError("The bundled Blender worker script is missing or unsafe.")
        request_path = workdir_real / "request.json"
        result_path = workdir_real / "result.json"
        request_data = dict(request)
        request_data["result_path"] = str(result_path)
        encoded = json.dumps(request_data, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        if len(encoded) > MAX_RENDER_PLAN_BYTES:
            raise RenderJobError("Blender worker request exceeds the bounded size limit.")
        try:
            with request_path.open("xb") as request_file:
                request_file.write(encoded)
        except OSError as exc:
            raise RenderJobError("Could not save Blender's bounded private request.") from exc

        executable = self._resolve_executable()
        command = [
            executable,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--offline-mode",
            "--threads",
            "2",
            "--python-exit-code",
            "17",
            "--python",
            str(worker_script.resolve(strict=True)),
            "--",
            str(request_path),
        ]
        device_request = request.get("device_request", "auto")
        device_env = str(device_request) if device_request in ("cpu", "gpu", "auto") else "auto"
        code, tail = self._launch(command, workdir=workdir_real, timeout=timeout, device=device_env)
        if result_path.is_symlink() or not result_path.is_file():
            detail = tail[-1000:].strip()
            raise RenderJobError(
                "Blender worker did not create its bounded result document. "
                + (f"Log tail: {detail}" if detail else "")
            )
        try:
            if result_path.stat().st_size > MAX_WORKER_RESULT_BYTES:
                raise RenderJobError("Blender worker result exceeds the configured size limit.")
            result_obj = _parse_json(result_path.read_bytes(), label="Blender worker result")
            if not isinstance(result_obj, dict):
                raise RenderJobError("Blender worker result must be a JSON object.")
            result = BlenderWorkerResult.model_validate(result_obj)
        except RenderJobError:
            raise
        except (OSError, ValidationError) as exc:
            raise RenderJobError("Blender worker result failed strict validation.") from exc
        if code != 0 or result.status != "completed":
            detail = result.error or tail[-1000:].strip() or f"process exited with code {code}"
            raise RenderJobError(f"Blender worker failed: {detail[:1000]}")
        return result

    def preflight(self, device: Literal["auto", "cpu", "gpu"]) -> BlenderPreflightResult:
        """Run a tiny blank-scene Cycles probe before staging/importing the user GLB."""
        root = self._private_root()
        with tempfile.TemporaryDirectory(prefix=".blender-preflight-", dir=root) as temporary:
            workdir = Path(temporary)
            result = self._run_worker(
                {"schema_version": 1, "mode": "preflight", "device_request": device},
                workdir=workdir,
                timeout=min(MAX_PREFLIGHT_TIMEOUT_SECONDS, self.timeout_seconds),
            )
        if result.mode != "preflight" or result.device_used not in {"CPU", "GPU"}:
            raise RenderJobError("Blender preflight returned an invalid device result.")
        if device == "gpu" and result.device_used != "GPU":
            raise RenderJobError(
                "GPU was requested but the Blender Cycles GPU probe did not use one."
            )
        if device == "cpu" and result.device_used != "CPU":
            raise RenderJobError(
                "CPU was requested but Blender's preflight reported another device."
            )
        return BlenderPreflightResult(
            blender_version=result.blender_version,
            device_used=result.device_used,
            gpu_backend=result.gpu_backend,
            gpu_fallback=result.gpu_fallback,
        )

    def render_chunk(self, request: dict[str, object], *, workdir: Path) -> BlenderWorkerResult:
        result = self._run_worker(request, workdir=workdir, timeout=self.timeout_seconds)
        if result.mode != "render":
            raise RenderJobError("Blender worker did not return a render result.")
        return result


class SceneRenderService:
    """Create and resume short, one-character Blender image-sequence jobs."""

    def __init__(
        self,
        projects: ProjectStore,
        characters: CharacterStore,
        speech_jobs: SpeechJobService,
        *,
        runner_factory: Callable[..., BlenderRunner] = BlenderRunner,
    ) -> None:
        self.projects = projects
        self.characters = characters
        self.speech_jobs = speech_jobs
        self.settings = projects.settings
        self.store = SceneRenderStore(projects)
        self.runner_factory = runner_factory

    def _safe_cache_dir(self) -> Path:
        cache = self.settings.cache_dir
        if cache.is_symlink():
            raise RenderJobError("Blender scratch storage must not be a symbolic link.")
        try:
            root = self.settings.data_dir.resolve(strict=True)
            cache_real = cache.resolve(strict=True)
            cache_real.relative_to(root)
            if not cache_real.is_dir():
                raise RenderJobError("Blender scratch storage must be a directory.")
            return cache_real
        except RenderJobError:
            raise
        except (OSError, ValueError) as exc:
            raise RenderJobError(
                "Could not verify private Blender scratch storage under DATA_DIR."
            ) from exc

    def _load_character_glb(
        self, character_id: UUID | str, expected_sha256: str | None = None
    ) -> bytes:
        character = self.characters.load(character_id)
        if character.asset_format != "glb":
            raise RenderJobError(
                "Phase 7 prototype rendering supports self-contained .glb characters only. "
                "External .gltf and ZIP packages remain non-renderable until a stronger sandbox is validated."
            )
        try:
            parts = PurePosixPath(character.asset_path).parts
            if (
                len(parts) < 3
                or parts[0] != "characters"
                or parts[1] != str(character.id)
                or PurePosixPath(parts[-1]).suffix.lower() != ".glb"
            ):
                raise RenderJobError(
                    "Character GLB path does not match its saved library identity."
                )
            root = self.settings.data_dir.resolve(strict=True)
            path = root.joinpath(*parts)
            current = root
            for part in parts:
                current = current / part
                if current.is_symlink():
                    raise RenderJobError("Character GLB path contains a symbolic link.")
            resolved = path.resolve(strict=True)
            resolved.relative_to(root)
            if not resolved.is_file() or resolved.stat().st_size > MAX_RENDER_ASSET_BYTES:
                raise RenderJobError("Character GLB path or file size is not safe for rendering.")
            content = resolved.read_bytes()
        except RenderJobError:
            raise
        except (CharacterError, OSError, ValueError) as exc:
            raise RenderJobError("Could not safely read the selected character GLB.") from exc
        digest = _sha256_bytes(content)
        expected = expected_sha256 or character.asset_sha256
        if digest != character.asset_sha256 or digest != expected:
            raise RenderJobError(
                "Character GLB hash differs from the saved manifest or render plan."
            )
        validate_render_glb(content)
        return content

    def _load_lipsync_document(
        self,
        project_id: UUID,
        speech_job_id: UUID,
        unit_id: str,
        character_id: UUID,
        asset_sha256: str,
        audio_sha256: str,
        audio_duration: float,
    ) -> LipSyncDocument | None:
        try:
            speech_job_dir = self.speech_jobs.store.job_directory(project_id, speech_job_id)
        except SpeechJobError as exc:
            raise RenderJobError(
                "Could not open the selected speech-job cue directory safely."
            ) from exc
        line, segment = (int(part) for part in unit_id.split(":"))
        cue_path = speech_job_dir / "lipsync" / f"line-{line}-segment-{segment}.json"
        if cue_path.is_symlink():
            raise RenderJobError("Saved lip-sync cue file must not be a symbolic link.")
        if not cue_path.exists():
            return None
        try:
            cue_dir = cue_path.parent
            if cue_dir.is_symlink():
                raise RenderJobError("Speech-job lip-sync directory must not be a symbolic link.")
            cue_dir.resolve(strict=True).relative_to(speech_job_dir.resolve(strict=True))
            if cue_path.stat().st_size > MAX_RENDER_PLAN_BYTES:
                raise RenderJobError("Saved lip-sync document exceeds the render-plan size limit.")
            data = _parse_json(cue_path.read_bytes(), label="saved lip-sync document")
            if not isinstance(data, dict):
                raise RenderJobError("Saved lip-sync document root must be an object.")
            document = LipSyncDocument.model_validate(data)
        except RenderJobError:
            raise
        except (OSError, ValidationError) as exc:
            raise RenderJobError("Saved lip-sync document is invalid or unreadable.") from exc
        if (
            document.project_id != project_id
            or document.job_id != speech_job_id
            or document.unit_id != unit_id
            or document.character_id != character_id
            or document.character_asset_sha256 != asset_sha256
            or document.source_audio_sha256 != audio_sha256
            or abs(document.audio_duration_seconds - audio_duration) > 0.04
        ):
            raise RenderJobError("Saved lip-sync cues do not match the verified scene inputs.")
        return document

    def create(
        self,
        project_id: UUID | str,
        speech_job_id: UUID | str,
        unit_id: str,
        *,
        options: RenderOptions,
        use_lipsync: bool = True,
        trusted_asset_acknowledged: bool = False,
    ) -> RenderJob:
        if not trusted_asset_acknowledged:
            raise RenderJobError(
                "Confirm that you own or may use this GLB, trust the file and Blender executable, "
                "and understand that structural checks are not a malware sandbox."
            )
        try:
            project_uuid = UUID(str(project_id))
            speech_uuid = UUID(str(speech_job_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise RenderJobError("Invalid project or speech-job ID for scene rendering.") from exc
        if not isinstance(unit_id, str) or not re.fullmatch(_UNIT_ID_PATTERN, unit_id):
            raise RenderJobError("Select a valid completed speech segment.")
        try:
            options = (
                options
                if isinstance(options, RenderOptions)
                else RenderOptions.model_validate(options)
            )
        except ValidationError as exc:
            raise RenderJobError(
                "Scene-render options are invalid or exceed the bounded limits."
            ) from exc
        project = self.projects.load(project_uuid)
        try:
            verified_audio = self.speech_jobs.get_verified_completed_audio(
                project_uuid, speech_uuid, unit_id
            )
        except SpeechJobError as exc:
            raise RenderJobError(
                f"Scene render requires a hash-verified completed audio clip: {exc}"
            ) from exc
        character = self.characters.load(verified_audio.unit.character_id)
        if character.id not in project.character_ids:
            raise RenderJobError(
                "The speech clip's character must still be attached to this project."
            )
        if character.asset_format != "glb":
            raise RenderJobError(
                "Scene render currently accepts .glb only; .gltf packages remain deferred."
            )
        if (
            not verified_audio.checkpoint.artifact_sha256
            or not verified_audio.checkpoint.duration_seconds
        ):
            raise RenderJobError(
                "Selected speech checkpoint lacks a verified audio hash or duration."
            )
        self._load_character_glb(character.id, character.asset_sha256)
        requested = min(options.duration_seconds, verified_audio.checkpoint.duration_seconds)
        frame_count = math.floor(requested * options.fps + 1e-9)
        if frame_count < 1 or frame_count > MAX_RENDER_FRAMES:
            raise RenderJobError("Selected clip is too short or exceeds the bounded frame budget.")
        rendered_duration = frame_count / options.fps
        cue_document = (
            self._load_lipsync_document(
                project_uuid,
                speech_uuid,
                unit_id,
                character.id,
                character.asset_sha256,
                verified_audio.checkpoint.artifact_sha256,
                verified_audio.checkpoint.duration_seconds,
            )
            if use_lipsync
            else None
        )
        render_id = uuid4()
        plan = SceneRenderPlan(
            render_job_id=render_id,
            project_id=project_uuid,
            character_id=character.id,
            character_name=character.name,
            character_asset_sha256=character.asset_sha256,
            speech_job_id=speech_uuid,
            unit_id=unit_id,
            source_audio_sha256=verified_audio.checkpoint.artifact_sha256,
            source_audio_duration_seconds=verified_audio.checkpoint.duration_seconds,
            frame_count=frame_count,
            rendered_duration_seconds=rendered_duration,
            options=options,
            lip_sync_document=cue_document,
        )
        total_chunks = math.ceil(frame_count / options.chunk_frames)
        plan_bytes = (plan.model_dump_json(indent=2) + "\n").encode("utf-8")
        job = RenderJob(
            id=render_id,
            project_id=project_uuid,
            total_frames=frame_count,
            total_chunks=total_chunks,
            plan_sha256=_sha256_bytes(plan_bytes),
        )
        return self.store.create(job, plan)

    def get(self, project_id: UUID | str, render_job_id: UUID | str) -> RenderJob:
        job = self.store.load(project_id, render_job_id)
        plan = self.store.load_plan(project_id, render_job_id)
        expected_chunks = math.ceil(plan.frame_count / plan.options.chunk_frames)
        if job.total_frames != plan.frame_count or job.total_chunks != expected_chunks:
            raise RenderJobError("Scene-render metadata no longer matches its immutable plan.")
        valid = self._validated_chunks(job, plan, repair=False)
        if job.status == "completed" and len(valid) != job.total_chunks:
            return job.model_copy(
                update={
                    "status": "interrupted",
                    "completed_chunks": len(valid),
                    "stage": "a saved PNG/checkpoint failed integrity validation; retry the missing chunk",
                    "error": "One or more completed frame chunks are missing or hash-invalid.",
                }
            )
        return job

    def list(self, project_id: UUID | str) -> list[RenderJob]:
        return self.store.list(project_id)

    def _expected_chunk_range(self, plan: SceneRenderPlan, index: int) -> tuple[int, int]:
        first = index * plan.options.chunk_frames + 1
        last = min(plan.frame_count, first + plan.options.chunk_frames - 1)
        return first, last

    def _verify_checkpoint(
        self, job: RenderJob, plan: SceneRenderPlan, checkpoint: RenderChunkCheckpoint
    ) -> tuple[Path, ...]:
        if checkpoint.render_job_id != job.id or checkpoint.blender_version != job.blender_version:
            raise RenderJobError("Render chunk checkpoint version or ID does not match this job.")
        start, end = self._expected_chunk_range(plan, checkpoint.chunk_index)
        if (checkpoint.frame_start, checkpoint.frame_end) != (start, end):
            raise RenderJobError("Render checkpoint frame range does not match the scene plan.")
        frames_dir = self.store.output_frames_dir(
            job.project_id, job.id, checkpoint.chunk_index, create=False
        )
        if len(checkpoint.frames) != end - start + 1:
            raise RenderJobError("Render checkpoint does not contain every expected frame.")
        if sum(frame.byte_size for frame in checkpoint.frames) > MAX_RENDER_TOTAL_FRAME_BYTES:
            raise RenderJobError("Render chunk exceeds the bounded total PNG output size.")
        width, height = (int(part) for part in plan.options.resolution.split("x"))
        paths: list[Path] = []
        for artifact in checkpoint.frames:
            path = frames_dir / f"frame_{artifact.frame_number:06d}.png"
            size, digest = _validate_png(path, (width, height))
            if size != artifact.byte_size or digest != artifact.sha256:
                raise RenderJobError("Rendered PNG no longer matches its checkpoint SHA-256.")
            paths.append(path)
        return tuple(paths)

    def _validated_chunks(
        self, job: RenderJob, plan: SceneRenderPlan, *, repair: bool
    ) -> dict[int, tuple[RenderChunkCheckpoint, tuple[Path, ...]]]:
        valid: dict[int, tuple[RenderChunkCheckpoint, tuple[Path, ...]]] = {}
        for index in range(job.total_chunks):
            try:
                checkpoint = self.store.load_checkpoint(job.project_id, job.id, index)
                if checkpoint is None:
                    continue
                frames = self._verify_checkpoint(job, plan, checkpoint)
                valid[index] = (checkpoint, frames)
            except (RenderJobError, OSError):
                if repair:
                    self.store.remove_chunk(job.project_id, job.id, index)
                else:
                    logger.warning("Skipping invalid scene-render chunk %s for %s", index, job.id)
        return valid

    def recover_interrupted(self, project_id: UUID | str | None = None) -> list[RenderJob]:
        """Mark stale running jobs interrupted only after obtaining the render writer lock."""
        recovered: list[RenderJob] = []
        with self.store.writer_lock():
            project_ids = (
                [UUID(str(project_id))]
                if project_id is not None
                else [project.id for project in self.projects.list_projects()]
            )
            for project_uuid in project_ids:
                for job in self.store.list(project_uuid):
                    if job.status == "running":
                        interrupted = job.model_copy(
                            update={
                                "status": "interrupted",
                                "stage": "previous Blender process did not finish; resume from valid chunk checkpoints",
                                "error": "The previous notebook/runtime stopped while a chunk was rendering.",
                            }
                        )
                        recovered.append(self.store.save(interrupted))
        return recovered

    def _snapshot_asset(self, plan: SceneRenderPlan, path: Path) -> str:
        content = self._load_character_glb(plan.character_id, plan.character_asset_sha256)
        try:
            with path.open("xb") as destination:
                destination.write(content)
                destination.flush()
                os.fsync(destination.fileno())
        except OSError as exc:
            raise RenderJobError(
                "Could not make a private character GLB snapshot for Blender."
            ) from exc
        snapshot_hash = _sha256_bytes(path.read_bytes())
        if snapshot_hash != plan.character_asset_sha256:
            raise RenderJobError("Private GLB snapshot changed while staging for Blender.")
        return snapshot_hash

    def run_next_chunk(
        self,
        project_id: UUID | str,
        render_job_id: UUID | str,
        *,
        executable: str = "blender",
        trusted_asset_acknowledged: bool = False,
    ) -> RenderChunkOutcome:
        if not trusted_asset_acknowledged:
            raise RenderJobError(
                "Confirm again that you trust this GLB and Blender executable before rendering."
            )
        try:
            project_uuid = UUID(str(project_id))
            job_uuid = UUID(str(render_job_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise RenderJobError("Invalid scene-render ID.") from exc

        with self.store.writer_lock():
            job = self.store.load(project_uuid, job_uuid)
            plan = self.store.load_plan(project_uuid, job_uuid)
            if job.plan_sha256 != _sha256_bytes(
                (self.store.job_directory(project_uuid, job_uuid) / "plan.json").read_bytes()
            ):
                raise RenderJobError(
                    "Scene-render plan hash no longer matches its progress record."
                )
            expected_chunks = math.ceil(plan.frame_count / plan.options.chunk_frames)
            if job.total_frames != plan.frame_count or job.total_chunks != expected_chunks:
                raise RenderJobError("Scene-render metadata no longer matches its immutable plan.")
            try:
                valid = self._validated_chunks(job, plan, repair=True)
                if len(valid) == job.total_chunks:
                    completed = job.model_copy(
                        update={
                            "status": "completed",
                            "completed_chunks": job.total_chunks,
                            "stage": "all PNG chunks verified",
                            "error": None,
                        }
                    )
                    completed = self.store.save(completed)
                    last_index = max(valid)
                    last_checkpoint, last_paths = valid[last_index]
                    return RenderChunkOutcome(
                        job=completed,
                        checkpoint=last_checkpoint,
                        frame_paths=last_paths,
                    )
                next_index = next(index for index in range(job.total_chunks) if index not in valid)
                project = self.projects.load(project_uuid)
                if plan.character_id not in project.character_ids:
                    raise RenderJobError("Character was detached after this render was queued.")
                character = self.characters.load(plan.character_id)
                if character.asset_sha256 != plan.character_asset_sha256:
                    raise RenderJobError("Character asset changed after the scene job was queued.")

                runner = self.runner_factory(
                    self._safe_cache_dir(),
                    executable=executable,
                    timeout_seconds=MAX_RENDER_TIMEOUT_SECONDS,
                )
                if job.blender_version is None:
                    preflight = runner.preflight(plan.options.device)
                    job = job.model_copy(
                        update={
                            "blender_version": preflight.blender_version,
                            "preflight_device": preflight.device_used,
                            "status": "running",
                            "stage": "Blender 5.3.x preflight passed; staging one bounded GLB snapshot",
                            "error": None,
                            "completed_chunks": len(valid),
                        }
                    )
                    job = self.store.save(job)
                else:
                    actual_version = runner.version()
                    if actual_version != job.blender_version:
                        raise RenderJobError(
                            "Selected Blender version differs from the immutable render-job runtime "
                            f"({actual_version} != {job.blender_version}); resume with the original version."
                        )
                    job = job.model_copy(
                        update={
                            "status": "running",
                            "stage": f"rendering chunk {next_index + 1}/{job.total_chunks}",
                            "error": None,
                            "completed_chunks": len(valid),
                        }
                    )
                    job = self.store.save(job)

                start, end = self._expected_chunk_range(plan, next_index)
                output_dir = self.store.output_frames_dir(
                    project_uuid, job_uuid, next_index, create=True
                )
                # Clear any partial files from a prior interrupted attempt for this chunk.
                chunk_dir = output_dir.parent
                checkpoint_path = chunk_dir / "checkpoint.json"
                if checkpoint_path.exists():
                    checkpoint_path.unlink()
                for entry in list(output_dir.iterdir()):
                    if entry.is_symlink():
                        entry.unlink()
                    elif entry.is_dir():
                        _safe_remove_tree(entry, output_dir.resolve(strict=True))
                    else:
                        entry.unlink()
                try:
                    with tempfile.TemporaryDirectory(
                        prefix=".blender-render-input-", dir=self._safe_cache_dir()
                    ) as temporary:
                        workdir = Path(temporary)
                        asset_snapshot = workdir / "character.glb"
                        before_hash = self._snapshot_asset(plan, asset_snapshot)
                        width, height = (int(part) for part in plan.options.resolution.split("x"))
                        cues = (
                            [cue.model_dump(mode="json") for cue in plan.lip_sync_document.cues]
                            if plan.lip_sync_document is not None
                            else []
                        )
                        request: dict[str, object] = {
                            "schema_version": 1,
                            "mode": "render",
                            "device_request": plan.options.device,
                            "asset_path": str(asset_snapshot.resolve(strict=True)),
                            "asset_sha256": plan.character_asset_sha256,
                            "output_dir": str(output_dir.resolve(strict=True)),
                            "frame_start": start,
                            "frame_end": end,
                            "frame_count": plan.frame_count,
                            "fps": plan.options.fps,
                            "resolution": [width, height],
                            "samples": plan.options.samples,
                            "camera_preset": plan.options.camera_preset,
                            "background_color": plan.options.background_color,
                            "motion": plan.options.motion,
                            "cues": cues,
                        }
                        result = runner.render_chunk(request, workdir=workdir)
                        try:
                            if asset_snapshot.is_symlink() or output_dir.is_symlink():
                                raise RenderJobError(
                                    "Blender replaced a private input/output path with a symbolic link."
                                )
                            asset_snapshot.resolve(strict=True).relative_to(
                                workdir.resolve(strict=True)
                            )
                            output_dir.resolve(strict=True).relative_to(
                                self.store.job_directory(project_uuid, job_uuid).resolve(
                                    strict=True
                                )
                            )
                            after_hash = _sha256_bytes(asset_snapshot.read_bytes())
                        except (OSError, ValueError) as exc:
                            raise RenderJobError(
                                "Blender changed a path outside the private render boundary."
                            ) from exc
                        if after_hash != before_hash:
                            raise RenderJobError(
                                "Blender modified the private character snapshot; this chunk was discarded."
                            )
                    if result.blender_version != job.blender_version:
                        raise RenderJobError("Blender worker version changed after preflight.")
                    if result.device_used is None:
                        raise RenderJobError("Blender worker did not report its actual device.")
                    if plan.options.device == "cpu" and result.device_used != "CPU":
                        raise RenderJobError("CPU-only scene plan unexpectedly used a GPU device.")
                    if plan.options.device == "gpu" and result.device_used == "CPU":
                        raise RenderJobError("GPU was requested but the render completed on CPU.")
                    if (result.frame_start, result.frame_end) != (start, end):
                        raise RenderJobError("Blender worker rendered a different frame range.")

                    frame_artifacts: list[RenderFrameArtifact] = []
                    for frame_number in range(start, end + 1):
                        path = output_dir / f"frame_{frame_number:06d}.png"
                        size, digest = _validate_png(path, (width, height))
                        frame_artifacts.append(
                            RenderFrameArtifact(
                                frame_number=frame_number,
                                sha256=digest,
                                byte_size=size,
                            )
                        )
                    chunk_bytes = sum(item.byte_size for item in frame_artifacts)
                    if chunk_bytes > MAX_RENDER_TOTAL_FRAME_BYTES:
                        raise RenderJobError(
                            "Rendered chunk exceeds the configured total PNG size."
                        )
                    prior_bytes = sum(
                        frame.byte_size
                        for checkpoint_item, _ in valid.values()
                        for frame in checkpoint_item.frames
                    )
                    if prior_bytes + chunk_bytes > MAX_RENDER_TOTAL_JOB_BYTES:
                        raise RenderJobError("Render job exceeds its cumulative PNG storage limit.")
                    checkpoint = RenderChunkCheckpoint(
                        render_job_id=job.id,
                        chunk_index=next_index,
                        frame_start=start,
                        frame_end=end,
                        blender_version=result.blender_version,
                        device_used=result.device_used,
                        gpu_backend=result.gpu_backend if result.device_used != "CPU" else None,
                        gpu_fallback=result.gpu_fallback,
                        frames=frame_artifacts,
                    )
                    self.store.save_checkpoint(project_uuid, checkpoint)
                    valid[next_index] = (
                        checkpoint,
                        tuple(
                            output_dir / f"frame_{number:06d}.png"
                            for number in range(start, end + 1)
                        ),
                    )
                    all_done = len(valid) == job.total_chunks
                    updated = job.model_copy(
                        update={
                            "status": "completed" if all_done else "pending",
                            "stage": (
                                "all PNG chunks verified"
                                if all_done
                                else f"chunk {next_index + 1}/{job.total_chunks} checkpointed; ready for next chunk"
                            ),
                            "completed_chunks": len(valid),
                            "error": None,
                        }
                    )
                    updated = self.store.save(updated)
                    return RenderChunkOutcome(
                        job=updated,
                        checkpoint=checkpoint,
                        frame_paths=valid[next_index][1],
                    )
                except RenderJobError:
                    raise
                except Exception as exc:
                    raise RenderJobError(
                        f"Scene-render chunk {next_index + 1} failed before a verified checkpoint: "
                        f"{type(exc).__name__}: {str(exc)[:500]}"
                    ) from exc
            except RenderJobError as exc:
                # Preserve a durable failure state; no partial frame is counted as complete.
                try:
                    failed = job.model_copy(
                        update={
                            "status": "failed",
                            "stage": "chunk failed; retry resumes from verified checkpoints",
                            "completed_chunks": min(job.completed_chunks, job.total_chunks),
                            "error": str(exc)[:1000],
                        }
                    )
                    self.store.save(failed)
                except Exception:
                    logger.exception("Could not save failed render-job state for %s", job_uuid)
                raise

    def list_verified_frames(self, project_id: UUID | str, render_job_id: UUID | str) -> list[Path]:
        job = self.store.load(project_id, render_job_id)
        plan = self.store.load_plan(project_id, render_job_id)
        valid = self._validated_chunks(job, plan, repair=False)
        return [path for index in sorted(valid) for path in valid[index][1]]
