"""Explicit, environment-driven persistent storage configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigurationError(ValueError):
    """Configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    data_dir: Path

    def __post_init__(self) -> None:
        path = Path(self.data_dir).expanduser()
        if not path.is_absolute():
            raise ConfigurationError("DATA_DIR must be an absolute path.")
        object.__setattr__(self, "data_dir", path.resolve())

    @classmethod
    def from_env(cls) -> Settings:
        value = os.environ.get("DATA_DIR", "").strip()
        if not value:
            raise ConfigurationError("Set DATA_DIR to an absolute persistent storage path.")
        return cls(Path(value))

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def characters_dir(self) -> Path:
        return self.data_dir / "characters"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    def initialise(self) -> None:
        for path in (self.projects_dir, self.characters_dir, self.cache_dir):
            path.mkdir(parents=True, exist_ok=True)
