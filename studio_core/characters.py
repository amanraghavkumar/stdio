"""Secure, user-owned GLB/glTF character library stored under DATA_DIR.

This module performs bounded container and URI checks, not full glTF schema
validation or malware scanning. Do not render/import untrusted assets in an
unsandboxed Blender process.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import struct
import tempfile
import zipfile
import zlib
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4

from pydantic import ValidationError

from studio_core.config import Settings
from studio_core.models import CHARACTER_SCHEMA_VERSION, Character, Project, VoiceProfile
from studio_core.storage import ProjectStore, StorageError, atomic_write

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_GLTF_JSON_BYTES = 32 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 256
MAX_ARCHIVE_UNPACKED_BYTES = 300 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
_COPY_CHUNK_BYTES = 1024 * 1024
_JSON_CHUNK_TYPE = 0x4E4F534A
_BIN_CHUNK_TYPE = 0x004E4942
_BAD_PERCENT_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})")
_BASE64_CHARS = re.compile(r"[A-Za-z0-9+/]*={0,2}")


class CharacterError(StorageError):
    """A character or asset operation failed safely."""


class CharacterNotFound(CharacterError):
    """The requested character is not present in the shared library."""


class UnsupportedCharacterSchema(CharacterError):
    """A character manifest uses an unsupported schema version."""


def _parse_uuid(value: UUID | str) -> UUID:
    try:
        return UUID(str(value))
    except (ValueError, TypeError, AttributeError) as exc:
        raise CharacterError("Invalid character ID.") from exc


def _json_object_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CharacterError("JSON contains a duplicate object key.")
        result[key] = value
    return result


def _parse_json_document(content: bytes) -> dict[str, Any]:
    if len(content) > MAX_GLTF_JSON_BYTES:
        raise CharacterError(
            f"glTF JSON exceeds the {MAX_GLTF_JSON_BYTES // (1024 * 1024)} MiB limit."
        )
    try:
        document = json.loads(content.decode("utf-8"), object_pairs_hook=_json_object_no_duplicates)
    except CharacterError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CharacterError("The glTF JSON is malformed or is not UTF-8.") from exc
    if not isinstance(document, dict):
        raise CharacterError("The glTF root must be a JSON object.")
    asset = document.get("asset")
    if not isinstance(asset, dict) or asset.get("version") != "2.0":
        raise CharacterError("Only glTF 2.0 assets are supported.")
    return document


def _validate_data_uri(uri: str) -> None:
    header, separator, payload = uri.partition(",")
    if not separator or not header[5:]:
        raise CharacterError("A glTF data URI is malformed.")
    if _BAD_PERCENT_ESCAPE.search(payload):
        raise CharacterError("A glTF data URI contains an invalid percent escape.")
    parameters = header[5:].split(";")
    if any(parameter.lower() == "base64" for parameter in parameters[1:]):
        if not _BASE64_CHARS.fullmatch(payload) or len(payload) % 4 == 1:
            raise CharacterError("A glTF data URI has invalid base64 content.")


def _resolve_external_uri(uri: str, gltf_name: str, available_files: set[str]) -> str:
    if len(uri) > 4096:
        raise CharacterError("A glTF resource URI is too long.")
    if uri.lower().startswith("data:"):
        _validate_data_uri(uri)
        return ""
    if _BAD_PERCENT_ESCAPE.search(uri):
        raise CharacterError("A glTF resource URI contains an invalid percent escape.")
    try:
        parsed = urlsplit(uri)
        decoded = unquote(parsed.path, errors="strict")
    except (UnicodeDecodeError, ValueError) as exc:
        raise CharacterError("A glTF resource URI is invalid.") from exc
    if (
        parsed.scheme
        or parsed.netloc
        or parsed.query
        or parsed.fragment
        or not decoded
        or decoded.startswith("/")
        or "\\" in decoded
        or "\x00" in decoded
        or ":" in decoded
        or "?" in decoded
        or "#" in decoded
    ):
        raise CharacterError("Only safe relative glTF resource paths are supported.")

    # Resolve relative to the glTF file while ensuring that '..' never escapes
    # the archive root. Sibling references like ../textures/albedo.png are valid.
    parts = list(PurePosixPath(gltf_name).parent.parts)
    for part in decoded.split("/"):
        if part in {"", "."}:
            continue
        if part == "..":
            if not parts:
                raise CharacterError("A glTF resource URI escapes its package.")
            parts.pop()
        else:
            parts.append(part)
    resolved = "/".join(parts)
    if not resolved or resolved not in available_files:
        raise CharacterError(f"A glTF package is missing referenced resource: {uri}")
    return resolved


def _validate_gltf_document(
    content: bytes,
    *,
    gltf_name: str,
    available_files: set[str] | None,
    is_glb: bool,
) -> None:
    document = _parse_json_document(content)
    buffers = document.get("buffers", [])
    images = document.get("images", [])
    if not isinstance(buffers, list) or not isinstance(images, list):
        raise CharacterError("glTF buffers and images must be arrays.")
    if is_glb:
        missing_buffer_uris = sum(
            isinstance(buffer, dict) and "uri" not in buffer for buffer in buffers
        )
        if missing_buffer_uris > 1:
            raise CharacterError("A GLB may contain at most one embedded buffer without a URI.")

    for kind, resources in (("buffer", buffers), ("image", images)):
        for index, resource in enumerate(resources):
            if not isinstance(resource, dict):
                raise CharacterError(f"glTF {kind} entry {index} must be an object.")
            if "uri" not in resource:
                if kind == "buffer" and is_glb:
                    continue
                if kind == "image" and "bufferView" in resource:
                    continue
                raise CharacterError(f"glTF {kind} entry {index} has no usable URI or bufferView.")
            uri = resource["uri"]
            if not isinstance(uri, str) or not uri:
                raise CharacterError(f"glTF {kind} entry {index} has an invalid URI.")
            if uri.lower().startswith("data:"):
                _validate_data_uri(uri)
                continue
            if available_files is None:
                if is_glb:
                    raise CharacterError(
                        "A GLB must be self-contained. Use a .gltf ZIP package for external resources."
                    )
                raise CharacterError(
                    "This .gltf references external files. Upload it as a ZIP package with "
                    "its .bin and texture files, or use a self-contained .glb."
                )
            _resolve_external_uri(uri, gltf_name, available_files)


def _read_glb_json(content: bytes) -> bytes:
    if len(content) < 20:
        raise CharacterError("The GLB file is truncated.")
    magic, version, declared_size = struct.unpack_from("<4sII", content)
    if magic != b"glTF":
        raise CharacterError("The file does not have a valid GLB header.")
    if version != 2:
        raise CharacterError("Only binary glTF (GLB) version 2 is supported.")
    if declared_size != len(content):
        raise CharacterError("The GLB declared size does not match the uploaded file.")

    offset = 12
    json_chunk: bytes | None = None
    json_count = 0
    bin_count = 0
    first_chunk = True
    while offset < len(content):
        if offset + 8 > len(content):
            raise CharacterError("The GLB contains a truncated chunk header.")
        chunk_size, chunk_type = struct.unpack_from("<II", content, offset)
        offset += 8
        if chunk_size % 4 or offset + chunk_size > len(content):
            raise CharacterError("The GLB contains an invalid chunk size.")
        chunk = content[offset : offset + chunk_size]
        offset += chunk_size
        if first_chunk and chunk_type != _JSON_CHUNK_TYPE:
            raise CharacterError("The first GLB chunk must contain JSON.")
        first_chunk = False
        if chunk_type == _JSON_CHUNK_TYPE:
            json_count += 1
            if json_count > 1:
                raise CharacterError("The GLB contains more than one JSON chunk.")
            json_chunk = chunk
        elif chunk_type == _BIN_CHUNK_TYPE:
            bin_count += 1
            if bin_count > 1:
                raise CharacterError("The GLB contains more than one binary buffer chunk.")
    if offset != len(content) or json_chunk is None:
        raise CharacterError("The GLB has no valid JSON chunk.")
    return json_chunk


def _safe_archive_name(raw_name: str, is_directory: bool) -> str:
    if not raw_name or "\x00" in raw_name or "\\" in raw_name or raw_name.startswith("/"):
        raise CharacterError("The ZIP contains an unsafe path.")
    name = raw_name[:-1] if is_directory and raw_name.endswith("/") else raw_name
    parts = name.split("/")
    if not name or any(part in {"", ".", ".."} or ":" in part for part in parts):
        raise CharacterError("The ZIP contains a path traversal or ambiguous filename.")
    return "/".join(parts)


def _archive_entries(
    archive: zipfile.ZipFile,
) -> tuple[list[tuple[zipfile.ZipInfo, str, bool]], set[str], str]:
    infos = archive.infolist()
    if not infos or len(infos) > MAX_ARCHIVE_MEMBERS:
        raise CharacterError(f"ZIP packages must contain 1–{MAX_ARCHIVE_MEMBERS} entries.")

    entries: list[tuple[zipfile.ZipInfo, str, bool]] = []
    files: set[str] = set()
    directories: set[str] = set()
    folded_names: set[str] = set()
    declared_total = 0
    for info in infos:
        is_directory = info.is_dir()
        name = _safe_archive_name(info.filename, is_directory)
        if name.casefold() in folded_names:
            raise CharacterError("The ZIP contains duplicate or case-ambiguous paths.")
        folded_names.add(name.casefold())
        unix_mode = (info.external_attr >> 16) & 0xFFFF
        file_type = stat.S_IFMT(unix_mode)
        if file_type == stat.S_IFLNK:
            raise CharacterError("Symbolic links are not allowed in character ZIP packages.")
        if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise CharacterError("Special files are not allowed in character ZIP packages.")
        if (file_type == stat.S_IFDIR) != is_directory and file_type != 0:
            raise CharacterError("The ZIP entry type does not match its filename.")
        if info.flag_bits & 0x1:
            raise CharacterError("Encrypted ZIP packages are not supported.")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise CharacterError("Use a ZIP package compressed with STORE or DEFLATE.")
        if info.file_size < 0 or info.compress_size < 0:
            raise CharacterError("The ZIP contains an invalid file size.")
        if is_directory:
            if info.file_size != 0:
                raise CharacterError("ZIP directory entries must not contain file data.")
            directories.add(name)
        else:
            files.add(name)
            declared_total += info.file_size
        if declared_total > MAX_ARCHIVE_UNPACKED_BYTES:
            raise CharacterError(
                f"The ZIP expands beyond the {MAX_ARCHIVE_UNPACKED_BYTES // (1024 * 1024)} MiB limit."
            )
        entries.append((info, name, is_directory))

    if files & directories:
        raise CharacterError("A ZIP path is declared as both a file and a directory.")
    for entry_name in files | directories:
        parent = PurePosixPath(entry_name).parent
        while str(parent) != ".":
            if str(parent) in files:
                raise CharacterError("The ZIP contains a file used as a parent directory.")
            parent = parent.parent
    roots = [name for name in files if PurePosixPath(name).suffix.lower() == ".gltf"]
    if len(roots) != 1:
        raise CharacterError("A ZIP package must contain exactly one .gltf root file.")
    return entries, files, roots[0]


def _copy_zip_entry(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    destination: Path,
    remaining_limit: int,
) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    copied = 0
    with archive.open(info, "r") as source, destination.open("xb") as target:
        while True:
            chunk = source.read(_COPY_CHUNK_BYTES)
            if not chunk:
                break
            copied += len(chunk)
            if copied > info.file_size or copied > remaining_limit:
                raise CharacterError("A ZIP entry exceeded its declared or allowed size.")
            target.write(chunk)
        if copied != info.file_size:
            raise CharacterError("A ZIP entry did not match its declared size.")
        target.flush()
        os.fsync(target.fileno())
    return copied


def _validate_character_path(settings: Settings, character: Character) -> Path:
    relative = PurePosixPath(character.asset_path)
    expected_suffix = ".glb" if character.asset_format == "glb" else ".gltf"
    if (
        len(relative.parts) < 3
        or relative.parts[0] != "characters"
        or relative.parts[1] != str(character.id)
        or relative.suffix.lower() != expected_suffix
    ):
        raise CharacterError("Character asset path does not match its library ID or format.")
    character_dir = settings.characters_dir / str(character.id)
    candidate = settings.data_dir.joinpath(*relative.parts)
    try:
        library_root = settings.characters_dir.resolve(strict=True)
        if character_dir.is_symlink():
            raise ValueError("character directory is a symbolic link")
        root = character_dir.resolve(strict=True)
        root.relative_to(library_root)
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise CharacterError(
            "Character asset is missing or escapes its library directory."
        ) from exc
    if not resolved.is_file():
        raise CharacterError("Character root asset is not a regular file.")
    return resolved


class CharacterStore:
    """Shared user-created character library plus project attach/detach operations."""

    def __init__(self, settings: Settings, projects: ProjectStore | None = None):
        self.settings = settings
        try:
            settings.initialise()
        except OSError as exc:
            raise CharacterError(f"Could not initialise character storage: {exc}") from exc
        self.projects = projects or ProjectStore(settings)

    def character_dir(self, character_id: UUID | str) -> Path:
        return self.settings.characters_dir / str(_parse_uuid(character_id))

    def add_character(
        self,
        *,
        name: str,
        upload_name: str,
        content: bytes,
        description: str = "",
    ) -> Character:
        """Validate and add a single .glb, self-contained .gltf, or .zip glTF package."""
        if not isinstance(content, bytes):
            raise CharacterError("The uploaded asset must be provided as bytes.")
        if not content:
            raise CharacterError("The uploaded asset is empty.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise CharacterError(
                f"The upload exceeds the configured {MAX_UPLOAD_BYTES}-byte limit."
            )
        if (
            not isinstance(upload_name, str)
            or not upload_name
            or len(upload_name) > 255
            or "/" in upload_name
            or "\\" in upload_name
            or any(ord(char) < 32 for char in upload_name)
        ):
            raise CharacterError(
                "Upload filename must be a plain filename without control characters."
            )

        filename = upload_name.strip()
        extension = Path(filename).suffix.lower()
        if extension not in {".glb", ".gltf", ".zip"}:
            raise CharacterError("Upload a .glb, self-contained .gltf, or ZIP glTF package.")
        if not isinstance(description, str) or len(description) > 2000:
            raise CharacterError("Character description must be at most 2000 characters.")
        character_id = uuid4()
        try:
            validated_details = Character(
                id=character_id,
                name=name,
                description=description,
                asset_path=f"characters/{character_id}/validation.glb",
                asset_format="glb",
                asset_sha256="0" * 64,
                source_filename=filename,
            )
        except ValidationError as exc:
            errors = exc.errors()
            message = (
                errors[0].get("msg", "Invalid character name or description.")
                if errors
                else "Invalid character name or description."
            )
            message = message.removeprefix("Value error, ")
            raise CharacterError(message) from exc
        name = validated_details.name
        description = validated_details.description

        stage: Path | None = None
        try:
            stage = Path(
                tempfile.mkdtemp(prefix=".upload-character-", dir=self.settings.characters_dir)
            )
            if extension == ".glb":
                glb_json = _read_glb_json(content)
                _validate_gltf_document(
                    glb_json,
                    gltf_name="model.glb",
                    available_files=None,
                    is_glb=True,
                )
                root_name = "model.glb"
                asset_format = "glb"
                self._write_file(stage / root_name, content)
            elif extension == ".gltf":
                _validate_gltf_document(
                    content,
                    gltf_name="model.gltf",
                    available_files=None,
                    is_glb=False,
                )
                root_name = "model.gltf"
                asset_format = "gltf"
                self._write_file(stage / root_name, content)
            else:
                root_name = self._extract_gltf_zip(content, stage)
                asset_format = "gltf"

            asset_path = PurePosixPath("characters", str(character_id), root_name).as_posix()
            character = Character(
                id=character_id,
                name=name,
                description=description,
                asset_path=asset_path,
                asset_format=asset_format,
                asset_sha256=hashlib.sha256(content).hexdigest(),
                source_filename=filename,
            )
            atomic_write(stage / "manifest.json", character.model_dump_json(indent=2) + "\n")
            destination = self.character_dir(character_id)
            if destination.exists():
                raise CharacterError("A character ID collision occurred; please retry.")
            os.replace(stage, destination)
            stage = None
            return character
        except CharacterError:
            raise
        except ValidationError as exc:
            raise CharacterError("Invalid character name or description.") from exc
        except (
            OSError,
            zipfile.BadZipFile,
            RuntimeError,
            EOFError,
            RecursionError,
            zlib.error,
            ValueError,
        ) as exc:
            raise CharacterError(f"Could not safely import this character asset: {exc}") from exc
        finally:
            if stage is not None:
                try:
                    shutil.rmtree(stage)
                except OSError:
                    logger.warning("Could not clean failed character import at %s", stage)

    @staticmethod
    def _write_file(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())

    def _extract_gltf_zip(self, content: bytes, destination: Path) -> str:
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                entries, files, root_name = _archive_entries(archive)
                extracted = 0
                for info, name, is_directory in entries:
                    target = destination.joinpath(*PurePosixPath(name).parts)
                    if is_directory:
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        extracted += _copy_zip_entry(
                            archive,
                            info,
                            target,
                            MAX_ARCHIVE_UNPACKED_BYTES - extracted,
                        )
                if extracted > MAX_ARCHIVE_UNPACKED_BYTES:
                    raise CharacterError("The ZIP expands beyond the allowed size.")
                gltf_path = destination.joinpath(*PurePosixPath(root_name).parts)
                _validate_gltf_document(
                    gltf_path.read_bytes(),
                    gltf_name=root_name,
                    available_files=files,
                    is_glb=False,
                )
                return root_name
        except CharacterError:
            raise
        except (
            OSError,
            zipfile.BadZipFile,
            RuntimeError,
            EOFError,
            zlib.error,
            RecursionError,
        ) as exc:
            raise CharacterError(f"The ZIP package could not be read safely: {exc}") from exc

    def load(self, character_id: UUID | str) -> Character:
        parsed_id = _parse_uuid(character_id)
        character_dir = self.character_dir(parsed_id)
        manifest_path = character_dir / "manifest.json"
        try:
            if (
                character_dir.is_symlink()
                or not character_dir.is_dir()
                or manifest_path.is_symlink()
            ):
                raise CharacterNotFound("Character not found in the shared library.")
            if manifest_path.stat().st_size > MAX_MANIFEST_BYTES:
                raise CharacterError("Character manifest exceeds the size limit.")
            data = json.loads(
                manifest_path.read_text(encoding="utf-8"),
                object_pairs_hook=_json_object_no_duplicates,
            )
        except FileNotFoundError as exc:
            raise CharacterNotFound("Character not found in the shared library.") from exc
        except CharacterError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
            raise CharacterError(f"Could not read character manifest: {exc}") from exc
        if not isinstance(data, dict):
            raise CharacterError("Character manifest must be a JSON object.")
        version = data.get("schema_version")
        if type(version) is not int or version != CHARACTER_SCHEMA_VERSION:
            raise UnsupportedCharacterSchema(f"Unsupported character schema version: {version!r}.")
        try:
            character = Character.model_validate(data)
        except ValidationError as exc:
            raise CharacterError("Character manifest contains invalid metadata.") from exc
        if character.id != parsed_id:
            raise CharacterError("Character ID does not match its library directory.")
        _validate_character_path(self.settings, character)
        return character

    def get_asset_path(self, character_id: UUID | str) -> Path:
        character = self.load(character_id)
        return _validate_character_path(self.settings, character)

    def save_voice_profile(
        self, character_id: UUID | str, profile: VoiceProfile | None
    ) -> Character:
        """Persist a selected voice profile in the character's versioned manifest."""
        character = self.load(character_id)
        updated_data = character.model_dump()
        updated_data["voice"] = profile.model_dump() if profile is not None else None
        try:
            updated = Character.model_validate(updated_data)
        except ValidationError as exc:
            raise CharacterError("Invalid voice profile.") from exc
        manifest_path = self.character_dir(character.id) / "manifest.json"
        atomic_write(manifest_path, updated.model_dump_json(indent=2) + "\n")
        return updated

    def list_characters(self) -> list[Character]:
        characters: list[Character] = []
        try:
            entries = sorted(self.settings.characters_dir.iterdir())
            for entry in entries:
                if not entry.is_dir() or entry.is_symlink() or entry.name.startswith("."):
                    continue
                try:
                    characters.append(self.load(entry.name))
                except CharacterError as exc:
                    logger.warning("Skipping unreadable character %s: %s", entry.name, exc)
        except OSError as exc:
            raise CharacterError(f"Could not list the character library: {exc}") from exc
        return sorted(
            characters, key=lambda character: (character.name.casefold(), str(character.id))
        )

    def list_project_characters(self, project_id: UUID | str) -> list[Character]:
        project = self.projects.load(project_id)
        result: list[Character] = []
        for character_id in project.character_ids:
            try:
                result.append(self.load(character_id))
            except CharacterNotFound as exc:
                raise CharacterError(
                    f"Project references missing character {character_id}; check the shared library."
                ) from exc
        return result

    def attach(self, project_id: UUID | str, character_id: UUID | str) -> Project:
        character = self.load(character_id)
        project = self.projects.load(project_id)
        if character.id in project.character_ids:
            return project
        project.character_ids.append(character.id)
        return self.projects.save(project)

    def detach(self, project_id: UUID | str, character_id: UUID | str) -> Project:
        parsed_character_id = _parse_uuid(character_id)
        project = self.projects.load(project_id)
        if parsed_character_id not in project.character_ids:
            raise CharacterError("That character is not attached to this project.")
        project.character_ids.remove(parsed_character_id)
        return self.projects.save(project)
