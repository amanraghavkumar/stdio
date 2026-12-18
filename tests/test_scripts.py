from __future__ import annotations

import json
import struct
from pathlib import Path
from uuid import uuid4

import pytest

from studio_core.characters import CharacterStore
from studio_core.config import Settings
from studio_core.limits import MAX_SCRIPT_SOURCE_CHARS, MAX_SPEECH_SEGMENT_CHARS
from studio_core.models import Character
from studio_core.scripts import (
    ScriptService,
    ScriptValidationError,
    split_speech_segments,
    validate_script,
)
from studio_core.storage import ProjectStore


def _minimal_glb() -> bytes:
    document = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    document += b" " * (-len(document) % 4)
    chunk = struct.pack("<II", len(document), 0x4E4F534A) + document
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunk)) + chunk


def _character(name: str, character_id=None) -> Character:
    character_id = character_id or uuid4()
    return Character(
        id=character_id,
        name=name,
        asset_path=f"characters/{character_id}/model.glb",
        asset_format="glb",
        asset_sha256="a" * 64,
        source_filename="model.glb",
    )


def _workspace(tmp_path: Path):
    settings = Settings(tmp_path / "drive-data")
    projects = ProjectStore(settings)
    characters = CharacterStore(settings, projects)
    project = projects.create("Script project")
    hero = characters.add_character(name="Rohit", upload_name="hero.glb", content=_minimal_glb())
    friend = characters.add_character(
        name="Divya", upload_name="friend.glb", content=_minimal_glb()
    )
    characters.attach(project.id, hero.id)
    characters.attach(project.id, friend.id)
    return settings, projects, characters, project, hero, friend


def test_parser_matches_attached_character_names_and_preserves_colons() -> None:
    hero = _character("Rohit")
    friend = _character("Divya")
    result = validate_script(
        "\n  rohit: नमस्ते: आज की कहानी शुरू होती है।\n\nDivya: दूसरा संवाद।  \n",
        [hero, friend],
    )
    assert result.valid
    assert len(result.lines) == 2
    assert result.lines[0].line_number == 2
    assert result.lines[0].character_id == hero.id
    assert result.lines[0].text == "नमस्ते: आज की कहानी शुरू होती है।"
    assert result.lines[1].line_number == 4
    assert result.lines[1].character_id == friend.id
    assert result.segment_count == 2
    assert result.word_count > 0


def test_parser_reports_unknown_missing_and_empty_speaker_lines() -> None:
    result = validate_script(
        "Ghost: Who are you?\nRohit speaks without a delimiter\nDivya:   ",
        [_character("Rohit"), _character("Divya")],
    )
    assert not result.valid
    assert [issue.line_number for issue in result.issues] == [1, 2, 3]
    assert "No attached" in result.issues[0].message
    assert "Character Name: dialogue" in result.issues[1].message
    assert "cannot be empty" in result.issues[2].message


def test_sentence_and_word_segmentation_never_exceed_tts_limit() -> None:
    first_sentence = ("कहानी " * 190).rstrip() + "।"
    second_sentence = ("रोबोट " * 130).rstrip() + "।"
    text = first_sentence + " " + second_sentence
    segments = split_speech_segments(text)
    assert len(segments) == 2
    assert segments[0].endswith("।")
    assert all(0 < len(segment) <= MAX_SPEECH_SEGMENT_CHARS for segment in segments)

    word_split = split_speech_segments("शब्द " * 400)
    assert len(word_split) > 1
    assert all(0 < len(segment) <= MAX_SPEECH_SEGMENT_CHARS for segment in word_split)


def test_parser_rejects_unbreakable_long_tokens_and_oversized_dialogue() -> None:
    hero = _character("Rohit")
    unbreakable = validate_script(f"Rohit: {'क' * 1600}", [hero])
    assert not unbreakable.valid
    assert "unbroken token" in unbreakable.issues[0].message

    oversized = validate_script(f"Rohit: {'शब्द ' * 1100}", [hero])
    assert not oversized.valid
    assert "per-line limit" in oversized.issues[0].message

    control = validate_script("Rohit: hello\x00world", [hero])
    assert not control.valid
    assert "control character" in control.issues[0].message


def test_parser_enforces_global_limits_and_requires_attached_character() -> None:
    hero = _character("Rohit")
    too_long = validate_script("x" * (MAX_SCRIPT_SOURCE_CHARS + 1), [hero])
    assert "character limit" in too_long.issues[0].message
    too_many_lines = validate_script("Rohit: hi\n" * 10_001, [hero])
    assert "line limit" in too_many_lines.issues[0].message
    no_characters = validate_script("Rohit: hi", [])
    assert "Attach at least one character" in no_characters.issues[0].message
    no_dialogue = validate_script(" \n\n", [hero])
    assert "at least one" in no_dialogue.issues[0].message


def test_parser_rejects_ambiguous_and_colon_containing_character_names() -> None:
    duplicate = validate_script("Hero: Hello", [_character("Hero"), _character("hero")])
    assert not duplicate.valid
    assert "unique ignoring case" in duplicate.issues[0].message

    colon_name = validate_script("Mr:Bot: Hello", [_character("Mr:Bot")])
    assert not colon_name.valid
    assert "contains ':'" in colon_name.issues[0].message


def test_script_service_saves_source_and_validated_segments_atomically(
    tmp_path: Path,
) -> None:
    settings, projects, characters, project, hero, friend = _workspace(tmp_path)
    service = ScriptService(projects, characters)
    source = "Rohit: नमस्ते, कहानी शुरू होती है।\nDivya: चलो!"
    saved, result = service.save(project.id, source)
    reopened = ProjectStore(settings).load(project.id)
    assert result.valid
    assert saved.script == source
    assert reopened.script == source
    assert reopened.script_lines == list(result.lines)
    assert [line.character_id for line in reopened.script_lines] == [hero.id, friend.id]
    assert all(line.segments for line in reopened.script_lines)


def test_invalid_script_save_is_refused_without_clobbering_last_valid_version(
    tmp_path: Path,
) -> None:
    _, projects, characters, project, hero, _ = _workspace(tmp_path)
    service = ScriptService(projects, characters)
    valid_source = "Rohit: Keep this saved."
    service.save(project.id, valid_source)
    characters.detach(project.id, hero.id)

    with pytest.raises(ScriptValidationError) as exc_info:
        service.save(project.id, "Rohit: This character is no longer attached.")
    assert exc_info.value.result.issues
    reopened = projects.load(project.id)
    assert reopened.script == valid_source
    assert reopened.script_lines[0].character_id == hero.id


def test_phase1_project_manifest_without_script_lines_still_loads(tmp_path: Path) -> None:
    settings = Settings(tmp_path / "drive-data")
    projects = ProjectStore(settings)
    project = projects.create("Legacy project")
    manifest = settings.projects_dir / str(project.id) / "project.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data.pop("script_lines", None)
    manifest.write_text(json.dumps(data), encoding="utf-8")
    reopened = projects.load(project.id)
    assert reopened.script == ""
    assert reopened.script_lines == []
