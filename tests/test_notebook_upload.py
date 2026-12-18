import json
import struct

import pytest

import ui_notebook.app as notebook_app
from studio_core.characters import CharacterError, CharacterStore
from studio_core.config import Settings
from studio_core.storage import ProjectStore
from ui_notebook.app import _uploaded_payload


def _tiny_glb() -> bytes:
    document = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    document += b" " * (-len(document) % 4)
    chunk = struct.pack("<II", len(document), 0x4E4F534A) + document
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk


def test_file_upload_works_with_ipywidgets_8_value_shape() -> None:
    name, content = _uploaded_payload(({"name": "model.glb", "content": memoryview(b"glTF")},))
    assert name == "model.glb"
    assert content == b"glTF"


def test_file_upload_works_with_ipywidgets_7_value_shape() -> None:
    name, content = _uploaded_payload({"model.glb": {"name": "model.glb", "content": b"glTF"}})
    assert name == "model.glb"
    assert content == b"glTF"


def test_file_upload_rejects_empty_multiple_or_malformed_payload() -> None:
    values = (
        (),
        ({"name": "a.glb", "content": b"a"}, {"name": "b.glb", "content": b"b"}),
        ("bad",),
    )
    for value in values:
        with pytest.raises(CharacterError):
            _uploaded_payload(value)


def test_notebook_project_and_character_callbacks_use_core(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(tmp_path / "drive-data")
    displayed = []
    monkeypatch.setattr(notebook_app, "display", displayed.append)
    monkeypatch.setattr(notebook_app, "_uploaded_payload", lambda _: ("hero.glb", _tiny_glb()))

    notebook_app.launch(settings)
    root = displayed[0]
    root.children[2].value = "Notebook demo"
    root.children[3].click()  # Create project and open it.
    panel = root.children[5]
    panel.children[6].value = "Hero"
    panel.children[10].click()  # Import character; default is attach to project.

    project = ProjectStore(settings).list_projects()[0]
    character = CharacterStore(settings).list_characters()[0]
    assert project.name == "Notebook demo"
    assert project.character_ids == [character.id]
    assert "added it to the open project" in root.children[6].value
