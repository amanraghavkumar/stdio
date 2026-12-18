"""Deterministic screenplay parsing, segment preview, and project persistence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable
from uuid import UUID

from pydantic import ValidationError

from studio_core.characters import CharacterStore
from studio_core.limits import (
    MAX_DIALOGUE_LINE_CHARS,
    MAX_SCRIPT_DIALOGUE_LINES,
    MAX_SCRIPT_PHYSICAL_LINES,
    MAX_SCRIPT_SOURCE_CHARS,
    MAX_SPEECH_SEGMENT_CHARS,
)
from studio_core.models import Character, Project, ScriptLine, SpeechSegment
from studio_core.storage import ProjectStore, StorageError

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?।॥])\s+")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class ScriptIssue:
    """A source validation issue, with a one-based line or a project-level scope."""

    line_number: int | None
    message: str


@dataclass(frozen=True)
class ScriptValidation:
    """Non-mutating parse result that is safe to preview before explicit save."""

    lines: tuple[ScriptLine, ...]
    issues: tuple[ScriptIssue, ...]
    source_characters: int
    word_count: int
    segment_count: int

    @property
    def valid(self) -> bool:
        return bool(self.lines) and not self.issues


class ScriptValidationError(StorageError):
    """Saving was refused because the supplied script did not validate."""

    def __init__(self, result: ScriptValidation) -> None:
        self.result = result
        super().__init__("Script was not saved; fix the validation issues and try again.")


def split_speech_segments(
    text: str, *, max_chars: int = MAX_SPEECH_SEGMENT_CHARS
) -> tuple[str, ...]:
    """Split at sentence/word boundaries without exceeding the short-TTS character cap.

    The original source text remains stored separately. Segment edges are trimmed
    so punctuation is retained while boundary whitespace is not duplicated.
    A single unbroken token that cannot be split safely is rejected rather than
    cutting a potentially multi-codepoint Indic grapheme cluster.
    """
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer.")
    remaining = text.strip()
    if not remaining:
        raise ValueError("Speech segment text cannot be empty.")

    result: list[str] = []
    while len(remaining) > max_chars:
        window = remaining[: max_chars + 1]
        sentence_matches = [
            match
            for match in _SENTENCE_BOUNDARY.finditer(window)
            if match.start() > 0 and match.end() <= max_chars + 1
        ]
        if sentence_matches:
            boundary = sentence_matches[-1]
        else:
            whitespace_matches = [
                match
                for match in _WHITESPACE.finditer(window)
                if match.start() > 0 and match.end() <= max_chars + 1
            ]
            if not whitespace_matches:
                raise ValueError(
                    f"A single unbroken token exceeds the {max_chars}-character segment limit."
                )
            boundary = whitespace_matches[-1]

        segment = remaining[: boundary.start()].rstrip()
        next_remaining = remaining[boundary.end() :].lstrip()
        if not segment or len(segment) > max_chars or not next_remaining:
            raise ValueError("Could not split this dialogue safely at a sentence or word boundary.")
        result.append(segment)
        remaining = next_remaining

    if remaining:
        result.append(remaining)
    if any(not part or len(part) > max_chars for part in result):
        raise ValueError("Could not split this dialogue within the speech segment limit.")
    return tuple(result)


def _source_issue(message: str, source: str = "") -> ScriptValidation:
    return ScriptValidation(
        lines=(),
        issues=(ScriptIssue(None, message),),
        source_characters=len(source),
        word_count=0,
        segment_count=0,
    )


def validate_script(source: str, characters: Iterable[Character]) -> ScriptValidation:
    """Parse `Character Name: dialogue` lines against the attached characters.

    Blank lines are ignored. Matching is exact and case-insensitive; aliases,
    stage directions, and inline speaker tags are intentionally not inferred.
    Each nonblank line is one utterance, with sentence/word-bounded segments.
    """
    if not isinstance(source, str):
        return _source_issue("Script must be text.")
    if len(source) > MAX_SCRIPT_SOURCE_CHARS:
        return _source_issue(
            f"Script exceeds the {MAX_SCRIPT_SOURCE_CHARS:,}-character limit.", source
        )
    raw_lines = source.splitlines()
    if len(raw_lines) > MAX_SCRIPT_PHYSICAL_LINES:
        return _source_issue(
            f"Script exceeds the {MAX_SCRIPT_PHYSICAL_LINES:,}-line limit.", source
        )
    nonblank_lines = [
        (index, line.strip()) for index, line in enumerate(raw_lines, start=1) if line.strip()
    ]
    if not nonblank_lines:
        return _source_issue("Enter at least one speaker-prefixed dialogue line.", source)
    if len(nonblank_lines) > MAX_SCRIPT_DIALOGUE_LINES:
        return _source_issue(
            f"Script exceeds the {MAX_SCRIPT_DIALOGUE_LINES:,}-dialogue-line limit.", source
        )

    attached = tuple(characters)
    issues: list[ScriptIssue] = []
    if not attached:
        return _source_issue(
            "Attach at least one character to the project before validating.", source
        )

    names: dict[str, Character] = {}
    duplicates: set[str] = set()
    for character in attached:
        normalized = character.name.casefold()
        if ":" in character.name:
            issues.append(
                ScriptIssue(
                    None,
                    f"Character name '{character.name}' contains ':'; choose a different name "
                    "for this speaker-label format.",
                )
            )
        if normalized in names:
            duplicates.add(character.name)
        else:
            names[normalized] = character
    if duplicates:
        repeated = ", ".join(sorted(duplicates, key=str.casefold))
        issues.append(
            ScriptIssue(
                None,
                "Attached character names must be unique ignoring case; duplicate: " f"{repeated}.",
            )
        )
    if issues:
        return ScriptValidation((), tuple(issues), len(source), 0, 0)

    parsed: list[ScriptLine] = []
    for line_number, raw_line in nonblank_lines:
        if any((ord(char) < 32 and char != "\t") or ord(char) == 127 for char in raw_line):
            issues.append(ScriptIssue(line_number, "Dialogue contains a control character."))
            continue
        speaker, separator, dialogue = raw_line.partition(":")
        if not separator:
            issues.append(
                ScriptIssue(line_number, "Use the format `Character Name: dialogue text`.")
            )
            continue
        character = names.get(speaker.strip().casefold())
        if character is None:
            issues.append(
                ScriptIssue(
                    line_number,
                    f"No attached project character matches speaker '{speaker.strip()}'.",
                )
            )
            continue
        dialogue = dialogue.strip()
        if not dialogue:
            issues.append(ScriptIssue(line_number, "Dialogue text after ':' cannot be empty."))
            continue
        if len(dialogue) > MAX_DIALOGUE_LINE_CHARS:
            issues.append(
                ScriptIssue(
                    line_number,
                    f"Dialogue exceeds the {MAX_DIALOGUE_LINE_CHARS:,}-character per-line limit.",
                )
            )
            continue
        try:
            segment_texts = split_speech_segments(dialogue)
            speech_segments = [
                SpeechSegment(segment_number=index, text=segment)
                for index, segment in enumerate(segment_texts, start=1)
            ]
            parsed.append(
                ScriptLine(
                    line_number=line_number,
                    character_id=character.id,
                    text=dialogue,
                    segments=speech_segments,
                )
            )
        except ValidationError:
            issues.append(
                ScriptIssue(
                    line_number, "Parsed dialogue exceeded the supported saved-record limits."
                )
            )
        except ValueError as exc:
            issues.append(ScriptIssue(line_number, str(exc)))

    if not parsed and not issues:
        issues.append(ScriptIssue(None, "No dialogue lines were parsed."))
    word_count = sum(len(line.text.split()) for line in parsed)
    segment_count = sum(len(line.segments) for line in parsed)
    return ScriptValidation(
        lines=tuple(parsed),
        issues=tuple(issues),
        source_characters=len(source),
        word_count=word_count,
        segment_count=segment_count,
    )


class ScriptService:
    """Validate and explicitly persist scripts against a project's attached library."""

    def __init__(self, projects: ProjectStore, characters: CharacterStore) -> None:
        self.projects = projects
        self.characters = characters

    def validate(self, project_id: UUID | str, source: str) -> ScriptValidation:
        project = self.projects.load(project_id)
        attached = self.characters.list_project_characters(project.id)
        return validate_script(source, attached)

    def save(self, project_id: UUID | str, source: str) -> tuple[Project, ScriptValidation]:
        project = self.projects.load(project_id)
        result = self.validate(project.id, source)
        if not result.valid:
            raise ScriptValidationError(result)
        project.script = source
        project.script_lines = list(result.lines)
        return self.projects.save(project), result
