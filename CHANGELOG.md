# Changelog

This is a phase-by-phase project history. “Implemented” describes repository code and test harnesses only; it does not mean live Colab, Drive, GPU, quality, legal, or production acceptance has passed.

## Phase 8 — Bounded audio/video export prototype (current)

- Added runtime FFmpeg encoder discovery, `libx264` default selection, `libvpx-vp9`/`libsvtav1` fallback, explicit-codec availability errors, codec-specific ffmpeg args, and ffprobe validation of H.264/VP9/AV1 plus AAC output.
- Added `scripts/ffmpeg_smoke.py` and an opt-in real-binary pytest integration test. The real path generates 10 seconds of synthetic 480×270 color-bar PNGs and a tone WAV, uses the same project `FFmpegRunner` preflight/encode/probe path, and requires real ffprobe to validate codec, duration, resolution, frame rate and AAC audio.
- Added the manual Colab FFmpeg cell: apt-install, full FFmpeg version/encoder/build configuration and ffprobe version record, real MP4 output and unambiguous PASS/FAIL report.
- Added the manual Colab Blender cell and `scripts/blender_smoke.py`: official Blender 5.3.1 Linux archive with pinned SHA-256, generated tiny `.glb`, synthetic tone prerequisite, real 2-second 480×270/12 FPS CPU render, and verification of all 24 PNG checkpoints. The real binary test is opt-in; mock-only fixture-wiring test remains explicitly separate.
- Updated README's distinct real-tool-verified, mock-only and untested status lists; added exact Colab steps/expected output, official FFmpeg/x264 source links, output-vs-software redistribution distinction, trust/rights caveats, and the no-production-readiness gate to `LICENSES.md`, `docs/smoke-tests.md`, phase docs and roadmap.
- Local Python 3.13.18 validation for this update: **121 passed, 2 skipped** (the opt-in real FFmpeg and Blender integration tests); Ruff, Black, `compileall`, `pip check`, and notebook JSON/code-cell compilation passed.
- **Neither real-tool smoke test has been run.** Ordinary tests and the smoke-harness setup checks are mock-only; no FFmpeg/ffprobe, Blender/Colab/Drive, media-quality, licence, rights or production acceptance is claimed.

- Added a UI-independent export service that binds one completed Phase 7 render to its linked verified speech WAV, rechecks immutable plans/checkpoints/hashes, optionally snapshots one bounded PCM WAV music file, and records export/job manifests.
- Added a guarded FFmpeg/ffprobe runner with version/encoder preflight, fixed shell-free argv, restricted protocol inputs, minimized environment, private DATA_DIR scratch, time/resource/log/output caps, bounded MP4 container checks, strict ffprobe parsing and hash-verified atomic output storage.
- Added notebook queue/run/refresh controls, optional music/gain controls, rights/trust acknowledgement, verified playback/download link, and mocked service/runner/notebook coverage.
- Added Phase 8 acceptance and build/licence notes to README, roadmap, deferred scope, development guide, phase docs and the licence register. AAC and one supported video encoder are required; `libx264` is the default with detected VP9/AV1 fallback. External executables are not bundled.
- **Only mock-based validation has been run locally; real smoke harnesses remain unrun.** Fake MP4 box fixtures are not playable. No real FFmpeg/ffprobe/Blender binary, Colab, Drive, T4/GPU, A/V quality, or rights acceptance has been performed. See `docs/phase8.md` and `docs/smoke-tests.md`.

## Phase 7 — Bounded scene assembly and checkpointed rendering

- Added an explicit Phase 7 notebook flow from a verified completed speech segment and one attached character through immutable scene plans, device preflight, headless Blender chunk rendering, PNG checkpoints, refresh/resume and verified frame links.
- Added restrictive self-contained GLB structural screening, trust/rights acknowledgements, input and cue hash checks, private scratch/cache path checks, strict worker request/result validation, subprocess timeout/environment/resource controls and bounded output storage. These controls are defense-in-depth, not a malware/OS sandbox; untrusted assets remain out of scope.
- Added a standalone Blender 5.3.x worker for generated simple staging, camera/background/lights and restrained root motion, plus optional exact-name morph-cue keys. Unsupported/missing cues and jaw actions remain static.
- Added blank-scene Cycles device preflight, CPU/GPU selection and auto CPU fallback, PNG structure/dimension/CRC validation, per-chunk SHA-256 checkpointing, interrupted/corrupt-chunk recovery, and mocked service/runner/notebook tests.
- Marked the project-authored `bpy` worker GPL-3.0-or-later and included the full licence text. Blender is external and is not downloaded, bundled or installed.
- Full local validation on 2026-12-18 passed **101 tests**, Ruff, Black, `compileall`, `pip check`, and notebook JSON/code-cell checks. Tests are mocked and CPU-only.
- **No actual Blender executable/render, real GLB/rig, Colab/Drive/T4/GPU acceptance, image-quality review, or production sign-off has been performed.** See `docs/phase7.md` and the README for the trust boundary and remaining gates.

## Phase 6 — Lip-sync cue prototyping

- Added optional Rhubarb CLI invocation for one hash-verified completed speech-job WAV at a time; the external executable is neither bundled nor auto-downloaded.
- Added bounded/strict parsing of Rhubarb JSON (`A`–`H`/`X` mouth-cue intervals), WAV/source hash checks, recognizer/tool metadata, timeout and output-size limits, and validated cue-document persistence under each job.
- Added per-character, asset-SHA-bound explicit rig maps for named morph targets, a user-named jaw control with editable normalized openness values, and static fallback for absent/partial mappings.
- Added notebook controls to select a completed clip, choose the recognizer, load/save the mapping, analyze and link the JSON output.
- Added mocked parser, CLI-boundary, mapping, integrity, persistence and notebook tests. No actual Rhubarb executable, Hindi/Hinglish quality, target compatibility, Blender animation, or real-rig behavior was tested.

## Phase 5 — Resumable speech jobs

- Added immutable speech-job plans, bounded segment units, persisted job progress, append-only audio manifests, hash-checked resume/retry and cache repair, cooperative cancellation, interruption recovery and a single-writer guard.
- Integrated queue/progress/retry/cancel/resume controls into the notebook UI; generated WAVs remain in the shared content-addressed TTS cache.
- Added mocked interruption, tamper, lifecycle and UI tests. No live Colab/Drive/T4 generation or Drive durability acceptance.

## Phase 4 — Script workspace

- Added deterministic speaker-prefixed script parsing/validation, character-name-to-UUID resolution, bounded segment splitting, non-mutating notebook preview and explicit valid-save behavior.
- Persisted source text and parsed script lines in the project manifest; invalid drafts cannot overwrite the last valid saved script.

## Phase 3 — Voice profiles and short TTS auditions

- Added optional lazy-loaded Indic Parler TTS evaluation adapter, voice candidates, per-character voice profile save, audition playback and content-addressed WAV cache.
- Kept heavyweight ML packages and model downloads out of the core requirements; documented gated access, runtime compatibility, voice-quality and output-rights caveats.
- Tests use a fake backend; no live gated model or GPU acceptance.

## Phase 2 — Projects and shared character library

- Added user-owned GLB/glTF and bounded ZIP package import, structural path/container checks, a shared UUID-based character library, project attach/detach, and notebook upload controls.
- Tests use synthetic asset payloads. No full glTF validation, malware scanning, Blender sandbox or asset-rights review.

## Phase 1 — Notebook-first foundation

- Added versioned Pydantic models, explicit absolute `DATA_DIR` settings, JSON-backed project persistence and the thin Colab/ipwidgets launcher.
- Added development/CI scaffolding and safety, setup and platform-policy documentation.

## Phase 0 — Research and decisions

- Recorded a conditional free-Colab/notebook-first feasibility review for TTS, Rhubarb, Blender, FFmpeg, platform and licence questions.
- Kept TTS/model output rights and real-device operational testing as explicit acceptance gates; no live GPU claims.
