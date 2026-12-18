import json
from pathlib import Path
from uuid import uuid4

import pytest

from studio_core.config import ConfigurationError, Settings
from studio_core.storage import (
    PROJECT_DIRS,
    ProjectNotFound,
    ProjectStore,
    StorageError,
    UnsupportedSchema,
    atomic_write,
    migrate_project,
)


@pytest.fixture
def store(tmp_path: Path) -> ProjectStore:
    return ProjectStore(Settings(tmp_path / "data"))


def test_settings_require_absolute_and_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATA_DIR", raising=False)
    with pytest.raises(ConfigurationError):
        Settings.from_env()
    with pytest.raises(ConfigurationError):
        Settings(Path("relative"))


def test_project_roundtrip_and_layout(store: ProjectStore) -> None:
    project = store.create("  मेला  ")
    assert project.name == "मेला"
    folder = store.project_path(project.id)
    assert all((folder / name).is_dir() for name in PROJECT_DIRS)
    assert store.load(project.id) == project
    assert store.list_projects() == [project]
    project.script = "Chintu: नमस्ते"
    saved = store.save(project)
    assert store.load(project.id) == saved
    assert saved.updated_at >= saved.created_at


def test_untrusted_names_do_not_become_paths(store: ProjectStore) -> None:
    project = store.create("../../unsafe")
    assert store.project_path(project.id).parent == store.settings.projects_dir
    with pytest.raises(StorageError):
        store.load("../../unsafe")


def test_bad_name_and_missing_project(store: ProjectStore) -> None:
    with pytest.raises(StorageError):
        store.create(" \n ")
    with pytest.raises(ProjectNotFound):
        store.load(uuid4())


def test_version_and_invalid_content(store: ProjectStore) -> None:
    project = store.create("Demo")
    path = store.project_path(project.id) / "project.json"
    original = json.loads(path.read_text())
    for version in (None, 0, 2, True):
        with pytest.raises(UnsupportedSchema):
            migrate_project({"schema_version": version})
    original["schema_version"] = 2
    path.write_text(json.dumps(original))
    with pytest.raises(UnsupportedSchema):
        store.load(project.id)
    path.write_text("not json")
    with pytest.raises(StorageError):
        store.load(project.id)


def test_wrong_project_id_rejected(store: ProjectStore) -> None:
    project = store.create("Demo")
    path = store.project_path(project.id) / "project.json"
    payload = json.loads(path.read_text())
    payload["id"] = str(uuid4())
    path.write_text(json.dumps(payload))
    with pytest.raises(StorageError, match="does not match"):
        store.load(project.id)


def test_failed_replace_preserves_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "project.json"
    path.write_text("old", encoding="utf-8")

    def fail(*args: object) -> None:
        raise OSError("simulated failure")

    monkeypatch.setattr("studio_core.storage.os.replace", fail)
    with pytest.raises(StorageError):
        atomic_write(path, "new")
    assert path.read_text(encoding="utf-8") == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["project.json"]


def test_list_skips_corrupt_project(store: ProjectStore, caplog: pytest.LogCaptureFixture) -> None:
    valid = store.create("valid")
    corrupt = store.create("bad")
    (store.project_path(corrupt.id) / "project.json").write_text("{")
    assert store.list_projects() == [valid]
    assert "Skipping unreadable" in caplog.text
