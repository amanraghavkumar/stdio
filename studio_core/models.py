"""Versioned domain models; no UI or model runtime dependencies."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from studio_core.limits import (
    MAX_DIALOGUE_LINE_CHARS,
    MAX_SCRIPT_DIALOGUE_LINES,
    MAX_SCRIPT_SOURCE_CHARS,
    MAX_SEGMENTS_PER_DIALOGUE_LINE,
    MAX_SPEECH_SEGMENT_CHARS,
)

SCHEMA_VERSION = 1
CHARACTER_SCHEMA_VERSION = 1
JOB_SCHEMA_VERSION = 1


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class VoiceProfile(StrictModel):
    engine: str = Field(min_length=1, max_length=100)
    language: Literal["hi", "hinglish", "en-IN"] = "hi"
    description: str = Field(min_length=1, max_length=1000)
    speaker_name: str = Field(min_length=1, max_length=100)
    seed: int = Field(ge=0, le=2**63 - 1)
    settings: dict[str, str | int | float | bool] = Field(default_factory=dict)
    model_revision: str | None = None


class Character(StrictModel):
    """A user-owned character asset in the shared DATA_DIR library."""

    schema_version: Literal[1] = CHARACTER_SCHEMA_VERSION
    id: UUID = Field(default_factory=uuid4)
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=2000)
    # DATA_DIR-relative, and resolved/checked by CharacterStore before use.
    asset_path: str = Field(min_length=1, max_length=1000)
    asset_format: Literal["glb", "gltf"]
    asset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_filename: str = Field(min_length=1, max_length=255)
    created_at: datetime = Field(default_factory=utcnow)
    voice: VoiceProfile | None = None

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ord(char) < 32 for char in value):
            raise ValueError("Character name must contain visible text without control characters.")
        return value

    @field_validator("asset_path")
    @classmethod
    def safe_asset_path(cls, value: str) -> str:
        if (
            "\\" in value
            or "\x00" in value
            or ":" in value
            or value.startswith("/")
            or any(part in {"", ".", ".."} for part in value.split("/"))
        ):
            raise ValueError("Character asset path must be a safe DATA_DIR-relative path.")
        return value

    @field_validator("source_filename")
    @classmethod
    def clean_source_filename(cls, value: str) -> str:
        value = value.strip()
        if not value or "/" in value or "\\" in value or any(ord(char) < 32 for char in value):
            raise ValueError("Source filename must be a plain filename without control characters.")
        return value


class SpeechSegment(StrictModel):
    segment_number: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=MAX_SPEECH_SEGMENT_CHARS)


class ScriptLine(StrictModel):
    line_number: int = Field(ge=1)
    character_id: UUID
    text: str = Field(min_length=1, max_length=MAX_DIALOGUE_LINE_CHARS)
    segments: list[SpeechSegment] = Field(
        default_factory=list, max_length=MAX_SEGMENTS_PER_DIALOGUE_LINE
    )


class Scene(StrictModel):
    id: UUID = Field(default_factory=uuid4)
    background: str | None = None
    lines: list[ScriptLine] = Field(default_factory=list)


class Job(StrictModel):
    """Persistent speech-job progress metadata; segment outputs live in its manifest."""

    schema_version: Literal[1] = JOB_SCHEMA_VERSION
    id: UUID = Field(default_factory=uuid4)
    project_id: UUID
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    status: Literal["pending", "running", "interrupted", "cancelled", "failed", "completed"] = (
        "pending"
    )
    stage: str = Field(default="pending", min_length=1, max_length=200)
    completed_units: int = Field(default=0, ge=0)
    failed_units: int = Field(default=0, ge=0)
    total_units: int = Field(default=0, ge=0)
    script_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    backend_cache_identity: str | None = Field(default=None, max_length=2000)
    error: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def progress_is_consistent(self) -> Job:
        if self.completed_units > self.total_units:
            raise ValueError("Completed speech-job units cannot exceed the total.")
        if self.failed_units + self.completed_units > self.total_units:
            raise ValueError("Failed and completed speech-job units cannot exceed the total.")
        if self.status == "completed" and self.completed_units != self.total_units:
            raise ValueError("A completed speech job must checkpoint every unit.")
        return self


class Project(StrictModel):
    schema_version: Literal[1] = SCHEMA_VERSION
    id: UUID = Field(default_factory=uuid4)
    name: str = Field(min_length=1, max_length=120)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    character_ids: list[UUID] = Field(default_factory=list)
    script: str = Field(default="", max_length=MAX_SCRIPT_SOURCE_CHARS)
    script_lines: list[ScriptLine] = Field(
        default_factory=list, max_length=MAX_SCRIPT_DIALOGUE_LINES
    )

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ord(char) < 32 for char in value):
            raise ValueError("Project name must contain visible text without control characters.")
        return value

    @field_validator("character_ids")
    @classmethod
    def unique_character_ids(cls, value: list[UUID]) -> list[UUID]:
        if len(value) != len(set(value)):
            raise ValueError("A project cannot reference the same character more than once.")
        return value
