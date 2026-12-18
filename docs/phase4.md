# Phase 4 — Script workspace and dialogue validation

## Delivered

- Added `studio_core.scripts` with a deterministic parser, diagnostic preview, word/segment counts, safe speech-size segmentation, and a `ScriptService` that validates against the characters currently attached to the project.
- Added a notebook text editor with **Validate preview** and **Save valid script** controls. Preview does not write project data. Save reparses against the current attached characters and refuses the whole update if any issue remains; an invalid draft cannot replace a previous valid script.
- Persisted the original source as `Project.script` and its parsed form as `Project.script_lines`. Each parsed line stores the stable character UUID, original dialogue text and bounded `SpeechSegment` records. Existing v1 project manifests without `script_lines` still load because the field defaults to an empty list.
- Unsaved drafts are kept in notebook process memory per project while that runtime remains active. Switching projects in the same session preserves drafts; a runtime restart loses uncommitted edits. Save valid scripts before disconnecting Colab.
- Script text and parsed lines live in the project's JSON below `DATA_DIR`; no new runtime package was added.

## Input format and parser rules

One utterance per nonblank source line:

```text
Rohit: नमस्ते! कहानी शुरू होती है।
Divya: हाँ, आगे क्या हुआ?
```

- Names must exactly match a character attached to the active project, ignoring letter case. There are no fuzzy matches or aliases. A character name containing `:` is not supported by this format; use a different display name.
- The first `:` separates speaker from dialogue. Later colons belong to the spoken text.
- Blank lines are ignored; each physical nonblank line is one utterance. Prefix every spoken line. There is no comment or stage-direction syntax; unprefixed lines are validation errors.
- Control characters other than tabs are rejected. Empty dialogue, unattached or ambiguous speakers, and malformed lines are reported with source line numbers. All lines must validate before saving.
- Validation preview is capped in the UI (first 40 parsed lines and first 80 issues); the core returns the full bounded result.

## Limits and segmentation

- Whole source: 1,000,000 characters; 10,000 physical lines; 5,000 nonblank dialogue lines.
- One dialogue line: 5,000 characters.
- Each future TTS speech segment: at most 1,500 characters, shared with Phase 3's per-request limit. The parser prefers sentence endings (`.`, `!`, `?`, `।`, `॥`) and otherwise splits at whitespace. It rejects a single unbroken token over the segment cap rather than cutting through a possible multi-codepoint Indic grapheme.
- The original source stays intact. Derived segment boundaries trim surrounding whitespace, while punctuation is retained. Preview reports words and character sizes only; it does **not** estimate seconds because real speaking rates/quality are unverified.

## Deliberate boundaries

This phase parses and stores script text; it does not invoke TTS, allocate jobs, create audio files, offer story-scale progress/cancel/resume, or make scene/animation decisions. No aliases, script import/export formats, inline stage directions, speaker emotion markup, subtitles, translation, or automatic spelling correction are implemented. Characters must already exist in the shared library and be attached to the project. If a character is detached, the saved script text remains, but a new validation fails until its speaker references are corrected or the character is reattached.

## Verification

Tests cover speaker matching, colon preservation, malformed/unknown/empty lines, case-colliding names, source and line limits, sentence/word segmentation, unbroken-token and control-character rejection, non-clobbering on invalid save, additive v1 project compatibility, HTML escaping, explicit preview/save behavior and in-session drafts. On 2026-12-18, a fresh Python 3.13.18 core-development environment passed Ruff, Black, `pip check`, `compileall`, notebook JSON/code-cell validation, and **55 tests**. Tests are local with synthetic characters; no live Colab/Drive or user script sample review was performed.
