# Phase 5 — Resumable speech jobs

## Status

**Prototype implementation and mock-CI complete; live operational sign-off is pending.** The notebook can queue a saved script, run it in a background worker, show clip-level progress, cancel between clips, resume interrupted/cancelled work, and retry failed clips. Core tests use a mocked TTS backend and synthetic WAVs. No gated model, GPU, Colab, Drive/FUSE or real-user script run was performed for this phase.

The only selected production path remains the optional, local Indic Parler prototype from Phase 3. There are no paid or hosted inference APIs. Resolve the existing gated-access, dependency, quality and model/output-rights questions before treating generated speech as publishable.

## Inputs and snapshot semantics

- Queue only a **saved**, valid Phase 4 script. Queueing re-parses it against the characters currently attached to the project and refuses stale/invalid parsed records.
- Every speaker used by the saved script must still be attached and have an explicitly saved voice profile compatible with the currently selected TTS engine/model revision.
- One TTS unit is one bounded `SpeechSegment` (maximum 1,500 characters), not necessarily one source dialogue line. A line split by Phase 4 segmentation produces multiple WAV files. Jobs do not concatenate segments or estimate duration before generation.
- Queueing stores an immutable plan containing the exact segment texts, line/segment coordinates, character names/UUIDs, saved voice-profile snapshots, script hash, and backend/runtime cache identity. Later edits to the project script or saved character voice do not silently alter a queued or resumable job.
- The current bounded script limits cap a job at 20,000 segment units. This is an implementation safety ceiling, not a performance or free-Colab runtime promise.

## Persistence and recovery

For a project, files are stored under `projects/<project-uuid>/jobs/<job-uuid>/`:

- `job.json` — status, stage, timestamps, error and durable progress counts.
- `plan.json` — immutable script/voice/backend snapshot.
- `audio_manifest.jsonl` — append-only latest-attempt events for generated or failed segments. Each successful row records its content-addressed TTS cache key, DATA_DIR-relative WAV path, SHA-256, measured sample rate/duration, and whether the existing audio cache was reused.

WAV bytes stay in the Phase 3 content-addressed cache at `cache/tts/audio/`. The job manifest points to those outputs instead of copying them. A completed unit is skipped only when its plan coordinates/text hash match and the referenced file is still under DATA_DIR with the recorded SHA-256. If the process stops after the WAV cache is written but before its manifest row, resume calls the same TTS cache key and repairs the missing manifest entry without regenerating that clip.

`running` records left by a stopped kernel are reconciled to `interrupted` after the writer lock can be acquired. The final incomplete manifest line is ignored as a possible interrupted append; corruption earlier in the manifest fails closed. Resume uses valid completed entries and processes only unfinished segments. A transient failed segment can be retried without regenerating already verified audio.

The state machine is `pending → running → completed | failed | cancelled`; a stale `running` job becomes `interrupted`. Cancel requests are persisted and take effect between segment calls. A model inference already underway is not forcibly interrupted. Retry is offered for failed jobs; resume is for cancelled/interrupted work.

## Notebook workflow

1. Open a project and attach all script characters.
2. Validate and **save** the script in the Script workspace.
3. Audition and explicitly save a compatible voice profile for every script character.
4. Install and verify the optional pinned TTS packages before queueing; the lightweight preflight checks package versions without loading model weights. The TTS model itself is still lazy.
5. Review the gated-model/output-rights notice and acknowledge it before generation.
6. Choose **Queue saved script**, then **Start / resume**. The notebook shows completed/total speech clips and the current line/segment. Generation may still require accepted model terms, a runtime token and a CUDA Colab GPU.
7. **Cancel job** stops at the next segment boundary. **Start / resume** continues a cancelled/interrupted job. **Retry failed clips** retries a failed job.
8. Use **Refresh jobs** after reconnecting to reload persistent state. A runtime interruption may leave the job marked running until this recovery step or the next project open.

The outputs are individual WAV clips and a manifest; Phase 5 itself does not create a single dialogue track, analyze lip-sync, scenes, video, export or playback UI. Phase 6 adds a separate optional per-segment cue-analysis workflow; it still does not apply animation or render.

## Single-writer and storage caveats

A process/thread lock plus an OS advisory lock where available serializes speech-job writers within one runtime. Use **one Colab runtime per DATA_DIR**; Google Drive/FUSE lock behavior, cross-runtime exclusion, rename durability, automatic backups and recovery after Drive disconnection have not been validated. Keep independent backups and verify Drive files after reconnecting. Never interpret local atomic-write or mock-test results as proof of Drive durability.

## Verification and remaining acceptance gate

The ordinary test suite uses a fake backend; it does not import Torch/Transformers, access gated weights, download models, or require a GPU. Tests cover voice/script preflight, immutable job snapshots, persistent manifests/progress, hash-checked cache reuse and tamper repair, failure/retry, cancellation at segment boundaries, runtime interruption, stale-running recovery, trailing partial-manifest tolerance, backend-identity mismatch, single-writer behavior and notebook controls.

On 2026-12-18, local Python 3.13.18 checks passed: **67 tests**, Ruff, Black, `compileall`, `pip check`, notebook JSON/code-cell validation, and a second run in a development environment without the optional model stack. Importing `studio_core.speech_jobs` did not load Torch, torchaudio, Transformers or Parler-TTS.

Before operational sign-off, run a separate user-approved acceptance test in a fresh CUDA Colab runtime with Drive mounted: check pinned dependency installation and `pip check`, record Python/Torch/torchaudio/CUDA and GPU type, create and generate a short multi-segment job, cancel/resume or deliberately reconnect, verify manifest/audio hashes from Drive, and listen to the clips for quality. Do not log tokens. No such live run has been performed. Monetized use remains blocked on a suitable review of the model-card training-data/output-rights questions.
