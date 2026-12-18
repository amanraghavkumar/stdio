# Phase 6 — Lip-sync cues and explicit rig mapping

## Status

**Prototype implementation and mocked tests complete; real-tool, language-quality and rig-compatibility acceptance remain open.** The notebook can select one completed speech-job WAV, invoke an optional locally installed Rhubarb CLI, validate its JSON intervals, map cue values through a per-character user-authored map, and save an interchange JSON file under the speech job. No real Rhubarb binary was run for this phase. No Hindi/Hinglish quality assessment, real asset/rig inspection, Blender animation, or rendering was performed.

Rhubarb is an external optional executable: it is not a Python dependency, not bundled in this repository, and not automatically downloaded or installed. The adapter is based on Rhubarb's documented JSON output and recognizer/CLI options; recheck the [upstream repository](https://github.com/DanielSWolf/rhubarb-lip-sync), [releases](https://github.com/DanielSWolf/rhubarb-lip-sync/releases) and [licence/third-party notices](https://github.com/DanielSWolf/rhubarb-lip-sync/blob/master/LICENSE.md) before installing or redistributing it.

## Scope and workflow

1. Complete a Phase 5 speech job, or select any manifest-verified completed segment from a job.
2. Install a trusted Rhubarb release separately in the local notebook runtime. In the Phase 6 panel, enter the command name available on `PATH` (for example `rhubarb`) or its executable path.
3. Choose `PocketSphinx` for English or `phonetic` for the non-English option. The Rhubarb documentation says PocketSphinx recognizes English and describes the phonetic recognizer as language-independent but usually less precise. This project makes **no Hindi/Hinglish quality claim**. The optional dialog hint is for matching English text only; it should not be treated as a fix for non-English recognition.
4. Select a character mapping mode. Save mappings explicitly. The default with no mapping is static fallback.
5. Analyze one selected completed WAV. The service rechecks the job artifact hash/path and validates WAV size, duration, sample format, cue schema, time ordering, continuity and reported duration before saving output.

Analysis runs in a notebook background worker with a bounded process timeout. The CLI is called with an argument list, not a shell command. Its JSON goes to a temporary file capped at 8 MiB; the stored document includes the audio hash, recognizer, tool version, character/asset hash, mapping hash when present, native Rhubarb shape and resulting action.

## Supported Rhubarb data

The parser accepts Rhubarb's documented JSON object with `metadata.duration` and `mouthCues` entries. Native shape values are exactly `A`, `B`, `C`, `D`, `E`, `F`, `G`, `H`, and `X`; cue boundaries must be finite, ordered, contiguous within rounding tolerance and consistent with the WAV duration. Duplicate JSON keys, unknown shapes, non-finite times, missing cues, oversized results, gaps/overlaps and duration mismatches fail closed.

The adapter preserves cue intervals and native mouth-shape codes; it does not infer a phoneme transcript, generate speech, estimate video frames, or interpolate/smooth animation. Rhubarb timestamps are in seconds and may be rounded to hundredths. Human review is required before use.

## Explicit rig mapping and fallback

Mappings live outside the versioned character manifest at:

```text
DATA_DIR/characters/<character-uuid>/lipsync/rig-map.json
```

Each mapping records `schema_version`, character UUID and imported asset SHA-256. A stale hash is rejected. Modes are:

- **`morph_targets`:** map one or more Rhubarb shape labels to exact user-inspected morph/shape-target names. Mapped cues emit action `morph_target` with weight `1.0`; an unmapped shape emits `static` for that interval. No shape-key enumeration or target-name validation is implemented. Downstream code must decide reset, blending and interpolation behavior.
- **`jaw`:** provide an exact user-inspected jaw control name and optional per-shape openness values from `0.0` to `1.0`. Default values are illustrative heuristics, editable in the UI, and are not a rotation unit or validated animation curve. A downstream renderer must interpret the normalized value for the specific rig.
- **`static`:** emit timing/native-shape data but no moving rig action. This is the default when no mapping has been saved and the per-interval fallback for unmapped morph shapes.

The mapping editor cannot tell whether a name exists in the model, whether the control is oriented correctly, or whether the selected character can animate its mouth. Unsupported rigs should stay static; no arbitrary-rig compatibility is claimed.

## Output and persistence

For a project/job/segment, the JSON cue/action interchange artifact is stored under:

```text
DATA_DIR/projects/<project-uuid>/jobs/<job-uuid>/lipsync/line-<n>-segment-<n>.json
```

Re-analysis of the same segment replaces the prior file atomically in the local storage abstraction. On Google Drive/FUSE, that operation and cross-runtime visibility/durability have not been validated. Make independent backups and use one runtime per `DATA_DIR`.

The file provides intervals and mapped action fields only. Phase 6 does not modify the uploaded GLB/glTF, produce a Blender action, assemble scenes, or render. Phase 7 adds a constrained worker that may set exact-name morph/shape-key values per frame in a small PNG-sequence prototype, but does not inspect rig semantics, validate that a control behaves as intended, animate jaw mappings, or make Blender import a hardened security sandbox. See `phase7.md`; real rig and render acceptance remains open.

## Tests and remaining acceptance gates

The ordinary suite uses synthetic PCM WAV/GLB payloads, a fake runner and mocked subprocess results. It checks strict JSON parsing, bad timing, duplicates/non-finite data, runner argv/no-shell behavior, timeout/missing executable handling, map persistence/hash binding, static/jaw/morph fallbacks, selected audio hash verification, and notebook mapping/analysis controls. It never downloads or launches Rhubarb, loads TTS weights, or requires a GPU.

Local Phase 6 validation passed **84 total tests** in both the active Python 3.13.18 environment and a clean `/tmp/acs-phase6-venv` Python 3.13.18 environment, plus Ruff, Black, `compileall`, `pip check` and notebook structural/code-cell checks. Importing `studio_core.lipsync` did not import Torch, torchaudio, Transformers or Parler-TTS. These are mock/local results only; the isolated environment is not part of the repository archive.

Before operational sign-off, install a user-approved official Rhubarb release in a fresh Colab runtime and record its exact version; inspect upstream notices/licences; test short English and representative non-English clips with human timing review; inspect a real, rights-cleared target asset in a 3D authoring tool; confirm every mapped name/weight manually; verify generated JSON against a downstream consumer; and verify persisted output after Drive reconnect. **No such acceptance work is claimed.** Production readiness also remains blocked on earlier TTS/rights gates and unbuilt Phases 7–8.
