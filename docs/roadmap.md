# Roadmap and phase acceptance record

This roadmap records the approved notebook-first, free-Colab baseline and marks implementation status honestly. A phase is not operationally signed off just because unit tests pass; external model access, real Colab/Drive behavior, and output rights are separate gates. Later-phase details are a planning proposal, not permission to add paid services or a web UI to the free baseline.

## Standing constraints

- Notebook-first UI for managed free Colab; no Gradio tunnel or hosted web UI as the primary interface.
- Keep core logic UI-independent. Put persistent project data under an explicit absolute `DATA_DIR`, defaulting to mounted Drive in Colab.
- No paid TTS/inference APIs in the free baseline. Model-backed features are optional, locally inferred, and must fail with clear user guidance.
- Only user-owned/right-cleared character, music, font and scene assets. No automatic claim that structural file checks equal malware scanning or licence clearance.
- Preserve model, dependency, runtime, GPU, session-length, Drive and commercial-rights caveats. Never claim successful live GPU generation without a real run.

## Phases

| Phase | Scope | Status / exit gate |
|---|---|---|
| 0 — research and decisions | TTS, lip-sync, Blender, FFmpeg, free Colab and hosting feasibility | **Complete as documentation research.** Indic Parler integration is conditional for engineering/evaluation only. No live Colab/GPU proof and no monetized-output clearance. See `phase0.md`, `platform-policy.md`, and `LICENSES.md`. |
| 1 — foundation | Versioned Pydantic models, explicit DATA_DIR, project persistence, notebook launcher, CI/docs | **Complete.** Local/core verification passed. |
| 2 — projects and shared character library | User-owned GLB/glTF/ZIP import, reusable library, project references, notebook controls | **Complete in code.** Synthetic upload, store and callback tests pass. No live Colab/Drive test; see `phase2.md`. |
| 3 — voice profiles and short TTS auditions | Optional TTS service, speaker prompts, audition/playback, explicit per-character voice persistence, Drive-backed audio cache | **Prototype implementation and mock-CI complete; live operational sign-off pending.** CPU tests use fake WAV/model components. Before Phase 3 operational sign-off, resolve optional dependency installation on a clean Colab T4, test gated model access and generate/review samples. Commercial output rights remain unresolved. See `phase3.md`. |
| 4 — script workspace | Script input/editing, deterministic parse/validation, assign each line to attached characters, split bounded speech segments, and explicitly save source/parsed lines | **Prototype implementation and mock-CI complete.** Notebook preview/save controls and invalid-save protection are tested. No live Colab/Drive user-script test; see `phase4.md`. |
| 5 — resumable speech jobs | Queue saved script dialogue using each attached character's selected voice; clip-level progress, retry, cancel, checkpoint, resume and idempotent audio manifests | **Prototype implementation and mock-CI complete; live operational sign-off pending.** Per-segment jobs snapshot script/voices, persist a plan and append-only artifact manifest, verify hashes before skipping completed clips, and recover stale `running` jobs. Notebook controls and interruption tests pass. No live T4/Drive test, story-quality claim, or Drive durability/multi-runtime claim. See `phase5.md`. |
| 6 — lip-sync | Rhubarb-derived timing/visemes and an explicit rig mapping, with jaw/static fallback when unsupported | **Prototype implementation and mocked tests complete; real-tool, language-quality and rig-compatibility sign-off pending.** The notebook can analyze a hash-verified completed WAV with an optional separately installed Rhubarb CLI, save cues, and apply a user-authored asset-hash-bound morph/jaw/static map to the interchange data. No real CLI, Hindi/Hinglish quality review, target existence check, Blender animation or live Colab/Drive test. See `phase6.md`. |
| 7 — scene assembly/render | Character/scene setup, staging/camera, background, restrained motion, headless Blender rendering and checkpointed chunks | **Prototype code and mock tests complete; real Blender Colab smoke harness implemented but unrun.** The notebook targets one attached, self-contained, user-trusted GLB, a short verified speech clip, bounded generated staging, a Blender 5.3.x child process, resource limits, GPU/CPU preflight/fallback, and hash-verified PNG chunks. The manual cell verifies official Blender 5.3.1, renders a generated tiny GLB for 2s at 480×270/12 FPS on CPU, and checks 24 PNGs. No real Blender/Colab render has been performed. These controls are not a security sandbox; untrusted/arbitrary assets remain out of scope. See `phase7.md` and `smoke-tests.md`. |
| 8 — audio/video export | Connect a completed Phase 7 render to its linked speech segment; optionally mix user-cleared music; build, validate and display/download a short MP4 | **Prototype code and mock tests complete; real FFmpeg/ffprobe Colab smoke harness implemented but unrun.** Encoder selection defaults to `libx264`, discovers encoders at runtime, and falls back to detected VP9/AV1; AAC is required. The manual cell installs FFmpeg through apt and verifies a real 10s test-pattern/tone MP4 with real ffprobe. No FFmpeg/Colab/Drive, media-quality or rights acceptance has been performed. See `phase8.md`, `smoke-tests.md`, and `LICENSES.md`. |
| Optional UI/platform adapters | Gradio local or eligible hosted service, beyond notebook UI | **Not part of free-Colab baseline.** Re-evaluate current platform terms and privacy/security before any deployment. |

## Phase 3 exit criteria

- The core imports and tests without Torch, Transformers, gated weights or network access.
- A Phase 2 character manifest without a voice still loads; a selected profile persists explicitly and survives reopening.
- Language/speaker/seed selection creates a bounded one-clip audition; generated PCM WAV is validated and cached under DATA_DIR; exact repeat requests reuse audio.
- Audition does not silently change the selected character voice; notebook requires an explicit save after listening.
- Core/UI tests use synthetic GLB/WAV and a mock backend. Optional backend has unit tests for lazy imports, tokenizer/revision arguments and exact direct dependency pins.
- A separate live acceptance run uses a fresh CUDA Colab runtime and user-approved gated access; it records Python/Torch/torchaudio/CUDA versions, `pip check`, GPU type/availability, generated sample duration and a human quality review. Never put a token in logs or a notebook file.
- Before commercial/monetized publishing, resolve the model card's GLOBE “CC V1”/annotation and output-rights questions with a suitable rights review. Apache-2.0 model weights alone are not a clearance of every training-data or output question.

## Phase 4 exit criteria

- The parser is UI-independent, deterministic, bounded, and only maps exact case-insensitive attached character names to UUIDs.
- The notebook preview is non-mutating; saving reparses against the current project attachments and cannot overwrite the saved source/parsed representation when invalid.
- Source and validated records are stored under DATA_DIR; existing version-1 projects without script records load with safe defaults.
- Long dialogue is split at sentence/word boundaries under the shared TTS text cap; unbreakable tokens fail clearly instead of splitting a potential grapheme cluster.
- Tests use synthetic projects/characters and do not invoke a TTS runtime. A live Colab/Drive test and user review of the chosen dialogue format remain operational follow-ups.
- Phase 4 does not generate audio or claim duration estimates; its historical boundary does not include the Phase 5 job service.

## Phase 5 exit criteria

- Queueing requires a saved script that reparses against current project attachments and a saved, compatible voice for every referenced character. Each job snapshots the bounded speech segments, UUID/name mapping, voice profiles, script hash and backend/runtime identity.
- `job.json`, immutable `plan.json`, and an append-only `audio_manifest.jsonl` live under DATA_DIR. Successful entries reference existing content-addressed WAVs and record relative path, cache key, measured WAV metadata and SHA-256. Audio stays in the Phase 3 cache rather than being copied into each job.
- Progress is checkpointed per segment. A failed clip can be retried without regenerating hash-verified completed clips; resume handles cancellation or interruption; stale `running` state is recovered only when the writer lock can be acquired. Cancellation is cooperative between clips.
- Notebook controls support queue, progress, retry, cancel, resume and refresh. Speech jobs are serialized to one active writer; multiple Colab runtimes or Drive/FUSE lock/durability behavior are not claimed safe.
- Tests use synthetic projects and mocked TTS/WAVs only. CPU CI does not download or import gated weights. Core dependencies remain light and optional model imports stay lazy.
- **Live acceptance remains open:** run a fresh CUDA Colab/Drive test with pinned dependency verification, record runtime/GPU versions, generate/listen to clips, and verify manifest/audio hashes after interruption/reconnect. No live model, T4 or Drive test is claimed. Rights review for monetized output remains a separate gate.
- Phase 5 creates segment WAVs and manifests only; it does not estimate pre-generation duration, concatenate a dialogue track, analyze lip-sync, render scenes, or export video. Phase 6 may separately analyze one completed segment and save cue JSON.

## Phase 6 exit criteria

- A bounded adapter invokes a separately installed Rhubarb CLI without shell interpolation, validates the documented JSON mouth-cue intervals, checks source audio and timing, and records tool/recognizer identity. The binary is not bundled or auto-downloaded; users must trust the executable they select.
- Only completed speech-job WAVs with valid paths and matching checkpoint SHA-256 are analyzed. Output is saved as a per-segment cue/action JSON document under the job; it does not modify the character or create Blender keyframes.
- Rig mappings are explicit per character and bound to the imported asset SHA-256. Named morph-target bindings, a manually named jaw control with normalized editable weights, and static fallback are supported. Partial or missing morph mappings fall back to static per cue. The app does not inspect glTF targets or assert arbitrary-rig compatibility.
- Notebook controls select a completed segment, choose a recognizer, load/save the mapping and analyze a WAV. Tests use a mocked runner/subprocess output, synthetic WAV/GLB data and no external executable, TTS weights or GPU.
- **Live acceptance remains open:** install and record an official Rhubarb version, confirm current licence/third-party notices, evaluate representative English and non-English audio with human review, inspect a real rights-cleared character rig externally, verify target names/weights and downstream JSON semantics, and test Drive persistence after reconnect. No Hindi/Hinglish quality is claimed.
- Phase 6 itself does not apply animation, interpolate transitions, render or export video. Phase 7 adds a narrowly bounded renderer that can set exact-name morph cues per frame, but it does not validate semantic rig behavior or provide a hardened Blender sandbox; unsupported cues stay static. Phase 8 separately offers a bounded, one-render/one-speech-segment MP4 prototype; it does not imply a general editor or live acceptance.

## Phase 7 exit criteria

- Phase 7 accepts only a bounded, self-contained GLB for Blender; `.gltf`/ZIP packages and out-of-profile GLB features are rejected. The worker rechecks staged asset hashes and paths. Screening is defense-in-depth, not malware scanning or an OS/container sandbox; only explicitly trusted assets/binaries are in scope.
- Scene plans are immutable and bound to the attached character asset hash, a completed speech-job audio hash/duration, bounded render options and an optional hash-matched Phase 6 cue document. Exact-name morph targets may be keyed; unsupported/missing targets and jaw actions remain static. No arbitrary-rig support is claimed.
- Headless Blender version/device preflight runs before the GLB is staged. Invocation uses bounded arguments/environment/time/resources and CPU/GPU preference with explicit-GPU behavior and `auto` CPU fallback. Hardware VRAM/driver safety is not promised.
- Each notebook action renders a bounded frame chunk. PNG dimensions/CRC and hashes are verified before a checkpoint is recorded; incomplete/corrupt frames are not presented as complete and can be retried. Render metadata and cumulative output storage are bounded.
- Ordinary service tests use a fake Blender runner, synthetic GLB/PNG data and mocked notebook flows; they do not require Blender, TTS, Rhubarb, GPU or network access. A separate manual Colab cell and opt-in real-binary test render a generated tiny GLB for 2s at 480×270/12 FPS on CPU and require 24 hash/dimension/CRC-verified frames. A separate fake-runner test only verifies smoke fixture/job wiring.
- **Live acceptance remains open:** as of 2026-12-18 the real Blender cell has not run. In a fresh user-approved Colab runtime, run it and return the full log plus `BLENDER_SMOKE_REPORT`; then install/record a trusted Blender 5.3.x build for a rights-cleared supported GLB, separately verify available GPU and auto CPU fallback; verify checkpoint resume after Drive reconnect; inspect staging/morph-cue quality; measure runtime, memory and disk. No Blender, T4, Drive, or operational acceptance is claimed.
- Phase 7 produces PNG sequences only. The Phase 8 prototype consumes one completed sequence and the render's linked verified speech WAV; earlier TTS/Rhubarb/human quality and rights gates remain open.

## Phase 8 exit criteria

- The source is one completed Phase 7 render job plus its linked, verified speech segment. Queue/run revalidate immutable render/audio plans, manifests and hashes; every PNG frame checkpoint is restaged under a private temporary directory before encoding.
- The output remains bounded to 1–10 seconds, at most 240 frames, 12/24 FPS, and the documented 16:9 resolutions. Video encoders are `libx264` by default, with runtime-detected `libvpx-vp9` or `libsvtav1` fallback; AAC and 48 kHz stereo output are required. Optional music is one hash-snapshotted user WAV (50 MiB/120 s cap) mixed at a bounded gain.
- FFmpeg/ffprobe are separately installed and user-trusted. Preflight records versions, requires AAC, and discovers actual supported video encoders; execution uses fixed argv/no shell, a minimized environment, bounded time/resources/logs, and a private `DATA_DIR` scratch directory. These are not a hardened sandbox.
- The generated MP4 is checked for container structure/fast-start order, probed codec/stream/timing/size metadata, and final SHA-256/size before playback/download. Jobs can recover interrupted/failing exports and reverify stored outputs.
- Notebook controls queue, run, refresh and play/link the verified output. CPU-only ordinary tests mock Blender and FFmpeg/ffprobe; mock MP4 boxes are not playable media and do not validate codec compatibility. A manual, non-mocked Colab cell installs FFmpeg via apt, runs `FFmpegRunner` on 10 seconds of generated test pattern plus tone, and validates video codec, duration, resolution, FPS and AAC audio with real ffprobe.
- **Live acceptance remains open:** as of 2026-12-18, neither the FFmpeg nor Blender Colab smoke has run. Run both cells in a fresh Colab runtime, and return the full logs plus `FFMPEG_SMOKE_REPORT`/`BLENDER_SMOKE_REPORT`; independently play/probe a rights-cleared project export, test optional music, review A/V synchronization/sound, verify resource behavior and Drive reconnect/resume, and resolve model/asset/music/output rights. No actual FFmpeg, Blender, Colab, Drive, GPU, quality or legal acceptance is claimed. Smoke tests are necessary, not sufficient, for any broader production-readiness statement.

## Change control

Do not implement deferred phases automatically because the interfaces exist. First inspect this roadmap, phase boundary notes, dependency/licence sources and current platform policies. Update scope and tests together; use live acceptance criteria for any model/GPU behavior. If a model is substituted, get an explicit project decision and review its weights, training data, dependencies, access terms and output rights rather than silently changing the backend.
