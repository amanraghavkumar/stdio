import json
import stat
import struct
import zipfile
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from studio_core.characters import (
    MAX_UPLOAD_BYTES,
    CharacterError,
    CharacterNotFound,
    CharacterStore,
    UnsupportedCharacterSchema,
)
from studio_core.config import Settings
from studio_core.models import Character, Project
from studio_core.storage import ProjectStore


def minimal_gltf(**members: object) -> bytes:
    payload: dict[str, object] = {"asset": {"version": "2.0"}}
    payload.update(members)
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def minimal_glb(document: bytes | None = None) -> bytes:
    document = document or minimal_gltf()
    document += b" " * (-len(document) % 4)
    chunk = struct.pack("<II", len(document), 0x4E4F534A) + document
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk


def gltf_zip(files: dict[str, bytes]) -> bytes:
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return stream.getvalue()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(tmp_path / "persistent-data")


@pytest.fixture
def store(settings: Settings) -> CharacterStore:
    return CharacterStore(settings)


def test_add_glb_and_self_contained_gltf(store: CharacterStore, settings: Settings) -> None:
    glb = store.add_character(name="  रोबोट ", upload_name="robot.glb", content=minimal_glb())
    gltf = store.add_character(
        name="Self contained",
        upload_name="character.gltf",
        content=minimal_gltf(
            buffers=[{"uri": "data:application/octet-stream;base64,AA==", "byteLength": 1}]
        ),
    )
    assert glb.name == "रोबोट"
    assert glb.asset_format == "glb"
    assert gltf.asset_format == "gltf"
    assert len(glb.asset_sha256) == 64
    assert store.get_asset_path(glb.id).read_bytes() == minimal_glb()
    assert store.get_asset_path(gltf.id).name == "model.gltf"
    assert {item.id for item in store.list_characters()} == {glb.id, gltf.id}
    assert (settings.characters_dir / str(glb.id) / "manifest.json").is_file()


def test_zip_bundle_safely_resolves_relative_resources(store: CharacterStore) -> None:
    document = minimal_gltf(
        buffers=[{"uri": "data/mesh.bin", "byteLength": 4}],
        images=[{"uri": "../textures/albedo.png"}],
    )
    package = gltf_zip(
        {
            "models/character.gltf": document,
            "models/data/mesh.bin": b"mesh",
            "textures/albedo.png": b"png",
        }
    )
    character = store.add_character(
        name="Bundle", upload_name="bundle.zip", content=package, description="Test assets"
    )
    root = store.get_asset_path(character.id)
    assert (
        root.relative_to(store.settings.characters_dir)
        .as_posix()
        .endswith("/models/character.gltf")
    )
    assert (root.parent.parent / "textures" / "albedo.png").read_bytes() == b"png"
    assert character.description == "Test assets"


def test_project_can_reuse_shared_character(settings: Settings, store: CharacterStore) -> None:
    projects = ProjectStore(settings)
    one = projects.create("First")
    two = projects.create("Second")
    character = store.add_character(name="Actor", upload_name="actor.glb", content=minimal_glb())

    attached = store.attach(one.id, character.id)
    assert attached.character_ids == [character.id]
    assert store.attach(one.id, character.id).character_ids == [character.id]
    store.attach(two.id, character.id)
    assert store.list_project_characters(one.id)[0].id == character.id
    assert projects.load(two.id).character_ids == [character.id]
    store.detach(one.id, character.id)
    assert projects.load(one.id).character_ids == []
    assert store.load(character.id) == character  # Detaching never deletes library data.


def test_upload_validation_rejects_unsafe_or_non_gltf_data(store: CharacterStore) -> None:
    for name, content in (
        ("model.obj", b"not supported"),
        ("model.glb", b"not a glb"),
        ("model.gltf", b"{not json"),
        ("model.gltf", minimal_gltf(buffers=[{"uri": "https://example.invalid/a.bin"}])),
        ("model.gltf", minimal_gltf(buffers=[{"uri": "../outside.bin"}])),
    ):
        with pytest.raises(CharacterError):
            store.add_character(name="Bad", upload_name=name, content=content)

    with pytest.raises(CharacterError, match="visible text"):
        store.add_character(name="\n", upload_name="valid.glb", content=minimal_glb())
    with pytest.raises(CharacterError, match="plain filename"):
        store.add_character(name="Bad", upload_name="../valid.glb", content=minimal_glb())
    with pytest.raises(CharacterError, match="empty"):
        store.add_character(name="Bad", upload_name="valid.glb", content=b"")


def test_glb_structure_version_size_and_external_uri_are_checked(store: CharacterStore) -> None:
    valid = minimal_glb()
    with pytest.raises(CharacterError, match="declared size"):
        store.add_character(name="Bad", upload_name="bad.glb", content=valid + b"x")
    old_version = struct.pack("<4sII", b"glTF", 1, 12)
    with pytest.raises(CharacterError, match="truncated"):
        store.add_character(name="Bad", upload_name="bad.glb", content=old_version)
    with pytest.raises(CharacterError, match="version 2"):
        store.add_character(name="Bad", upload_name="bad.glb", content=old_version + b"12345678")
    external = minimal_gltf(images=[{"uri": "https://example.invalid/image.png"}])
    with pytest.raises(CharacterError, match="self-contained"):
        store.add_character(name="Bad", upload_name="bad.glb", content=minimal_glb(external))


def test_zip_package_rejects_missing_files_traversal_and_symlinks(store: CharacterStore) -> None:
    root = minimal_gltf(buffers=[{"uri": "mesh.bin", "byteLength": 1}])
    with pytest.raises(CharacterError, match="missing referenced"):
        store.add_character(
            name="Missing", upload_name="bad.zip", content=gltf_zip({"model.gltf": root})
        )
    with pytest.raises(CharacterError, match="path traversal"):
        store.add_character(
            name="Traversal",
            upload_name="bad.zip",
            content=gltf_zip({"model.gltf": minimal_gltf(), "../escape.txt": b"bad"}),
        )

    stream = BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("model.gltf", minimal_gltf())
        link = zipfile.ZipInfo("linked.gltf")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(link, "../../outside")
    with pytest.raises(CharacterError, match="Symbolic links"):
        store.add_character(name="Link", upload_name="bad.zip", content=stream.getvalue())


def test_zip_rejects_uri_escape_duplicate_root_and_bad_archive(store: CharacterStore) -> None:
    escaping = minimal_gltf(buffers=[{"uri": "../../outside.bin", "byteLength": 1}])
    with pytest.raises(CharacterError, match="escapes"):
        store.add_character(
            name="Escape",
            upload_name="bad.zip",
            content=gltf_zip({"models/model.gltf": escaping, "outside.bin": b"x"}),
        )
    with pytest.raises(CharacterError, match="exactly one"):
        store.add_character(
            name="Two roots",
            upload_name="bad.zip",
            content=gltf_zip({"a.gltf": minimal_gltf(), "b.gltf": minimal_gltf()}),
        )
    with pytest.raises(CharacterError):
        store.add_character(name="Broken ZIP", upload_name="bad.zip", content=b"not zip")


def test_limits_and_extension_case_are_enforced(
    store: CharacterStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import studio_core.characters as character_module

    monkeypatch.setattr(character_module, "MAX_UPLOAD_BYTES", 8)
    with pytest.raises(CharacterError, match="byte limit"):
        store.add_character(name="Large", upload_name="large.glb", content=b"x" * 9)
    monkeypatch.setattr(character_module, "MAX_UPLOAD_BYTES", MAX_UPLOAD_BYTES)
    character = store.add_character(name="Upper", upload_name="UPPER.GLB", content=minimal_glb())
    assert character.asset_format == "glb"


def test_manifest_integrity_and_unknown_schema_are_reported(
    store: CharacterStore, settings: Settings
) -> None:
    character = store.add_character(name="Actor", upload_name="actor.glb", content=minimal_glb())
    manifest = settings.characters_dir / str(character.id) / "manifest.json"
    original = json.loads(manifest.read_text(encoding="utf-8"))
    original["schema_version"] = 2
    manifest.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(UnsupportedCharacterSchema):
        store.load(character.id)
    original["schema_version"] = 1
    original["id"] = str(uuid4())
    manifest.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(CharacterError, match="does not match"):
        store.load(character.id)
    with pytest.raises(CharacterNotFound):
        store.load(uuid4())


def test_project_model_rejects_duplicate_character_references() -> None:
    character_id = uuid4()
    with pytest.raises(ValueError, match="more than once"):
        Project(name="Invalid", character_ids=[character_id, character_id])


def test_failed_import_leaves_no_partial_character_directory(
    store: CharacterStore, settings: Settings
) -> None:
    with pytest.raises(CharacterError):
        store.add_character(name="Bad", upload_name="bad.zip", content=b"not zip")
    assert list(settings.characters_dir.iterdir()) == []


def test_gltf_json_resource_limit_is_checked_and_staging_is_cleaned(
    store: CharacterStore, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    import studio_core.characters as character_module

    monkeypatch.setattr(character_module, "MAX_GLTF_JSON_BYTES", 8)
    with pytest.raises(CharacterError, match="JSON exceeds"):
        store.add_character(name="Large JSON", upload_name="large.gltf", content=minimal_gltf())
    assert list(settings.characters_dir.iterdir()) == []


def test_character_model_rejects_ambiguous_or_escaping_paths() -> None:
    character_id = uuid4()
    common = {
        "id": character_id,
        "name": "Actor",
        "asset_format": "glb",
        "asset_sha256": "a" * 64,
        "source_filename": "actor.glb",
    }
    for asset_path in (
        f"characters/{character_id}/../other/model.glb",
        f"characters//{character_id}/model.glb",
        f"characters/{character_id}/C:/outside.glb",
        f"/characters/{character_id}/model.glb",
    ):
        with pytest.raises(ValidationError):
            Character(asset_path=asset_path, **common)
