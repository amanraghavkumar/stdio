import json
import struct
from pathlib import Path

from studio_core.characters import CharacterStore
from studio_core.config import Settings


def _minimal_glb() -> bytes:
    document = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    document += b" " * (-len(document) % 4)
    chunk = struct.pack("<II", len(document), 0x4E4F534A) + document
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk


def test_phase2_character_manifest_without_voice_field_still_loads(tmp_path: Path) -> None:
    settings = Settings(tmp_path / "drive-data")
    store = CharacterStore(settings)
    character = store.add_character(
        name="Phase 2 actor", upload_name="actor.glb", content=_minimal_glb()
    )
    manifest_path = settings.characters_dir / str(character.id) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("voice", None)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    reopened = store.load(character.id)
    assert reopened.id == character.id
    assert reopened.voice is None
