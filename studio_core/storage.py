"""JSON project persistence with explicit migrations and atomic replacement.

Single-writer only. Do not confuse rename on a Drive mount with a durability
transaction: verify outputs after reconnect and keep external backups.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import ValidationError

from studio_core.config import Settings
from studio_core.models import SCHEMA_VERSION, Project, utcnow

logger = logging.getLogger(__name__)
PROJECT_DIRS = ("characters", "audio", "lipsync", "frames", "output")


class StorageError(Exception):
    """A user-actionable storage failure."""


class ProjectNotFound(StorageError):
    """Project does not exist."""


class UnsupportedSchema(StorageError):
    """Project schema cannot be read by this version."""


def _uuid(value: UUID | str) -> UUID:
    try:
        return UUID(str(value))
    except (ValueError, TypeError, AttributeError) as exc:
        raise StorageError("Invalid project ID.") from exc


def migrate_project(data: dict[str, Any]) -> dict[str, Any]:
    """Migrate a copy; no pre-v1 project format has been released yet."""
    version = data.get("schema_version")
    if type(version) is not int:
        raise UnsupportedSchema("Project schema_version is missing or invalid.")
    if version != SCHEMA_VERSION:
        raise UnsupportedSchema(f"Unsupported project schema version: {version}.")
    return dict(data)


def atomic_write(path: Path, content: str) -> None:
    """Flush a same-directory temporary file, then replace the destination."""
    temp: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".tmp-", delete=False
        ) as file:
            temp = Path(file.name)
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
        temp = None
    except OSError as exc:
        raise StorageError(f"Could not save {path.name}: {exc}") from exc
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove temporary file %s", temp)


class ProjectStore:
    """Single-process project store. User names are never used as paths."""

    def __init__(self, settings: Settings):
        self.settings = settings
        try:
            settings.initialise()
        except OSError as exc:
            raise StorageError(f"Could not initialise DATA_DIR: {exc}") from exc

    def project_path(self, project_id: UUID | str) -> Path:
        return self.settings.projects_dir / str(_uuid(project_id))

    def create(self, name: str) -> Project:
        try:
            project = Project(name=name)
        except ValidationError as exc:
            raise StorageError("Invalid project name; use 1–120 visible characters.") from exc
        folder = self.project_path(project.id)
        try:
            folder.mkdir(parents=False, exist_ok=False)
            for name in PROJECT_DIRS:
                (folder / name).mkdir()
            atomic_write(folder / "project.json", project.model_dump_json(indent=2) + "\n")
        except OSError as exc:
            raise StorageError(f"Could not create project: {exc}") from exc
        return project

    def load(self, project_id: UUID | str) -> Project:
        project_uuid = _uuid(project_id)
        path = self.project_path(project_uuid) / "project.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ProjectNotFound("Project not found.") from exc
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise StorageError(f"Could not read project metadata: {exc}") from exc
        if not isinstance(data, dict):
            raise StorageError("Project metadata must be a JSON object.")
        try:
            project = Project.model_validate(migrate_project(data))
        except ValidationError as exc:
            raise StorageError(f"Invalid project metadata: {exc}") from exc
        if project.id != project_uuid:
            raise StorageError("Project ID does not match its directory.")
        return project

    def save(self, project: Project) -> Project:
        # Do not recreate a deleted or missing project through save.
        self.load(project.id)
        updated = project.model_copy(update={"updated_at": utcnow()})
        validated = Project.model_validate(updated.model_dump())
        atomic_write(
            self.project_path(project.id) / "project.json",
            validated.model_dump_json(indent=2) + "\n",
        )
        return validated

    def list_projects(self) -> list[Project]:
        result: list[Project] = []
        try:
            entries = sorted(self.settings.projects_dir.iterdir())
            for entry in entries:
                if not entry.is_dir():
                    continue
                try:
                    result.append(self.load(entry.name))
                except StorageError as exc:
                    logger.warning("Skipping unreadable project %s: %s", entry.name, exc)
        except OSError as exc:
            raise StorageError(f"Could not list projects: {exc}") from exc
        return result
