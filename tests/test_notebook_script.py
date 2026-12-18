from __future__ import annotations

import json
import struct
from pathlib import Path

import ipywidgets as widgets
import pytest

import ui_notebook.app as notebook_app
from studio_core.config import Settings
from studio_core.storage import ProjectStore


def _tiny_glb() -> bytes:
    document = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    document += b" " * (-len(document) % 4)
    chunk = struct.pack("<II", len(document), 0x4E4F534A) + document
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk


def _displayed_app_root(items):
    return next(item for item in items if isinstance(item, widgets.VBox) and len(item.children) > 5)


def test_notebook_script_preview_and_save_are_explicit_and_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(tmp_path / "drive-data")
    displayed = []
    monkeypatch.setattr(notebook_app, "display", displayed.append)
    monkeypatch.setattr(notebook_app, "_uploaded_payload", lambda _: ("hero.glb", _tiny_glb()))

    notebook_app.launch(settings)
    root = _displayed_app_root(displayed)
    root.children[2].value = "Script demo"
    root.children[3].click()
    panel = root.children[5]
    script_editor = panel.children[13]
    script_controls = panel.children[15]
    script_status = panel.children[16]
    script_preview = panel.children[17]
    validate, save = script_controls.children

    script_editor.value = "Hero: hello"
    validate.click()
    assert "Attach at least one character" in script_preview.value
    project = ProjectStore(settings).list_projects()[0]
    assert ProjectStore(settings).load(project.id).script == ""

    panel.children[6].value = "Hero&"
    panel.children[10].click()
    source = "Hero&: hello <world>!"
    script_editor.value = source
    validate.click()
    assert "Valid preview" in script_status.value
    assert "Hero&amp;" in script_preview.value
    assert "&lt;world&gt;" in script_preview.value
    assert ProjectStore(settings).load(project.id).script == ""

    save.click()
    saved = ProjectStore(settings).load(project.id)
    assert saved.script == source
    assert len(saved.script_lines) == 1
    assert saved.script_lines[0].text == "hello <world>!"
    assert saved.script_lines[0].character_id == saved.character_ids[0]
    assert "Saved script" in script_status.value

    script_editor.value = "Ghost: this is invalid"
    save.click()
    unchanged = ProjectStore(settings).load(project.id)
    assert unchanged.script == source
    assert unchanged.script_lines == saved.script_lines
    assert "was not saved" in script_status.value
    assert "No attached project character" in script_preview.value


def test_notebook_keeps_unsaved_script_draft_when_switching_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(tmp_path / "drive-data")
    displayed = []
    monkeypatch.setattr(notebook_app, "display", displayed.append)
    notebook_app.launch(settings)
    root = _displayed_app_root(displayed)
    project_name = root.children[2]
    create_button = root.children[3]
    project_picker = root.children[4].children[0]
    panel = root.children[5]
    script_editor = panel.children[13]

    project_name.value = "First"
    create_button.click()
    first = ProjectStore(settings).list_projects()[0]
    script_editor.value = "Unattached: a saved draft in notebook memory"

    project_name.value = "Second"
    create_button.click()
    all_projects = ProjectStore(settings).list_projects()
    second = next(project for project in all_projects if project.id != first.id)
    assert script_editor.value == ""

    project_picker.value = str(first.id)
    root.children[4].children[1].click()
    assert script_editor.value == "Unattached: a saved draft in notebook memory"
    assert "unsaved notebook draft" in panel.children[16].value
    assert ProjectStore(settings).load(first.id).script == ""
    assert ProjectStore(settings).load(second.id).script == ""
