# AI Cartoon Studio — Phase 8 Bounded Export Prototype

Notebook-first prototype for user-owned cartoon projects. The cumulative repository includes a project/character library, validated scripts, optional gated TTS, resumable speech jobs, mock-tested Rhubarb cue/mapping, a **mock-tested, bounded Blender image-sequence prototype**, and a **mock-tested, bounded FFmpeg/ffprobe MP4 export prototype**. Manual, real-executable Colab smoke cells are included for Blender and FFmpeg/ffprobe but remain unrun. Read the current-status, asset-trust, licensing and acceptance caveats before running anything.

## Current status

### Real-tool verified

- **None as of 2026-12-18.** No real FFmpeg/ffprobe export or Blender render has been run for this project in Colab. The smoke scripts/notebook cells are implemented but have not passed a real environment run. An optional pytest integration test that skips by default is not acceptance.

### Mock-only verified (local)

- The ordinary Python suite exercises the project/storage/script, fake TTS/Rhubarb/Blender/FFmpeg services, UI adapters, and generated WAV/GLB/PNG fixtures. The fake MP4 box fixture is **not playable media**.
- **Phase 7 prototype:** bounded `.glb` screening, generated staging, Cycles request handling, fake Blender version/device preflight, PNG validation, hash-verified chunk checkpoints and resume. `tests/test_real_blender_smoke.py` also has a fake-runner fixture/job-wiring check; it is explicitly mock-only.
- **Phase 8 prototype:** immutable one-render/one-speech-segment export plan, optional PCM WAV music, mock FFmpeg/ffprobe command/preflight/probe validation, codec selection/fallback contract, fake output commit, and notebook controls. Mock tests do not validate actual encoders, produce a decodable MP4, or prove ffprobe/codec interoperability.
- These checks verify bounded code contracts only. See the [local test section](#local-development-and-mocked-tests) for the current count and checks.

### Untested / open acceptance

- **Real FFmpeg/ffprobe in Colab:** run the notebook's apt-install cell. It records full `ffmpeg -version`, `ffmpeg -encoders`, build configuration and `ffprobe -version`, creates a real 10-second 480×270 test-pattern-plus-tone MP4 via the project's `FFmpegRunner`, and verifies video codec, duration, dimensions, FPS and AAC audio with real ffprobe.
- **Real Blender in Colab:** run the notebook cell that downloads official Blender 5.3.1, verifies its pinned SHA-256, generates a tiny self-contained `.glb`, and uses a real Blender 5.3.x binary through the guarded renderer to render 2 seconds at 480×270/12 FPS on CPU, then validates 24 checkpointed PNGs.
- Neither smoke has been run. TTS dependency/model access, Rhubarb behavior, Hindi/Hinglish and audio/video quality, real-rig behavior, GPU/CPU behavior, Colab/Drive durability, performance, build licensing/codec-patent facts and model/asset/music/output rights also remain unvalidated. Trust, rights and sandbox caveats apply; see [smoke-test instructions](docs/smoke-tests.md), [Phase 7](docs/phase7.md), [Phase 8](docs/phase8.md), and [LICENSES.md](LICENSES.md).
- Multi-segment dialogue concatenation, multi-shot editing/assembly, subtitles, thumbnails, publishing automation, backups/restore and a hosted UI are not built. The intended UI remains notebook-first.

**This project is not production-ready. Do not call it production-ready unless both real-environment smoke tests pass on Colab.** Even then, those two smoke tests alone are necessary but not sufficient for broader quality, rights, security, reliability or production sign-off. Passing mocked tests is not real acceptance. No paid or hosted inference API is used.

## What the project does

The Colab launcher is a thin notebook front end over `ui_notebook` and `studio_core`:

```text
Colab launcher -> ipywidgets notebook UI -> UI-independent studio_core
                                             |-> DATA_DIR project/character data
                                             |-> optional local TTS backend/cache
                                             |-> optional local Rhubarb CLI
                                             |-> optional trusted Blender 5.3.x child process
                                             |-> optional trusted FFmpeg/ffprobe -> verified MP4
```

Persistent state uses an explicit absolute `DATA_DIR` (the notebook defaults it to mounted Google Drive). A fixed TTS seed/profile does not guarantee identical audio across model/runtime versions. Generated WAVs are retained and referenced by job manifests.

### Characters and scripts

- Import a user-created self-contained `.glb`/`.gltf`, or a `.zip` containing one glTF root plus relative sidecar files. Caps and path checks are documented in [Phase 2](docs/phase2.md). Structural checks are not full glTF validation, malware scanning, rights clearance, or a general Blender sandbox.
- Projects reference character UUIDs in the shared library; detach does not delete a shared asset.
- Script format is one utterance per nonblank line: `Exact Attached Character Name: dialogue`. Preview/validation is non-mutating; save explicitly. Limits are 1,000,000 source characters, 10,000 physical lines, 5,000 dialogue lines, 5,000 characters per utterance, and 1,500 characters per speech segment. See [Phase 4](docs/phase4.md).

### Optional voice auditions and resumable speech jobs

The current evaluation adapter targets gated [AI4Bharat Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts). This is not a production-approved model choice. To audition or synthesize, install `requirements-tts.txt` in a CUDA runtime, accept the model terms, and provide a read-only Hugging Face token when prompted. The optional dependencies are not in the lightweight core requirements. The first model download is large; check Drive space, GPU availability and `pip check`. The launcher constrains installation against the runtime's already-loaded Torch/torchaudio versions rather than silently replacing them.

The model card labels the weights Apache-2.0 but open training-data/annotation and generated-output rights questions remain. Do not publish monetized TTS output before an appropriate rights review. Hinglish is experimental; speaker names are model prompts, not verification of a real person's identity or consent. No voice cloning/reference-audio feature is included. See [Phase 3](docs/phase3.md) and [LICENSES.md](LICENSES.md).

Speech jobs require a saved valid script and a saved compatible voice for each speaker. They snapshot dialogue and profiles, create one cached WAV per bounded segment, and persist progress plus a hash-checked manifest. Retry/resume skips only verified artifacts; cancellation takes effect between TTS calls. Speech outputs remain separate WAV files: Phase 8 consumes the single segment linked to one completed render and does not concatenate a multi-segment script. See [Phase 5](docs/phase5.md).

### Phase 6: lip-sync cue analysis and manual rig mapping

Phase 6 works on **one completed speech-job WAV segment at a time**:

1. Install a trusted Rhubarb Lip Sync command-line release separately and enter its executable name/path in the notebook. It is not installed by pip, downloaded by this project, or bundled in the repository. Check the upstream release and preserve required notices if redistributing the executable: [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync) · [releases](https://github.com/DanielSWolf/rhubarb-lip-sync/releases) · [licence](https://github.com/DanielSWolf/rhubarb-lip-sync/blob/master/LICENSE.md).
2. Select a completed speech clip. The UI defaults to Rhubarb's `phonetic` recognizer. `PocketSphinx` is intended for English. Rhubarb documents `phonetic` as language-independent but less precise; **Hindi/Hinglish timing quality is not established by this project**. The optional English dialog hint should only be used when the supplied English text matches the spoken audio.
3. Choose a per-character mapping mode and explicitly save it. In morph-target mode, map native Rhubarb shapes (`A`–`H` and `X`) to exact names you inspected in your own asset. Jaw mode uses a manually named control and editable normalized 0–1 per-shape openness values (heuristics, not a validated rig curve). Static mode emits timing without a rig action.
4. Analyze the selected WAV. The app checks the speech-job artifact hash and writes JSON under `projects/<project-id>/jobs/<job-id>/lipsync/`. The per-character map is stored under `characters/<character-id>/lipsync/rig-map.json` and is tied to that asset's SHA-256. Missing or unmapped morph cues use static fallback.

The JSON contains intervals, Rhubarb shape, action/target/weight (where mapped), audio and character hashes, recognizer, and tool version. It is an **interchange cue document**, not a Blender action. Phase 6 itself does not inspect a rig, verify names against a GLB, or render. No Hindi/Hinglish or real-character quality assessment has been performed. Phase 7 may use saved morph cues only when an exact target name is present after import; it does not apply jaw controls or promise compatibility. See [Phase 6](docs/phase6.md).

**Executable warning:** Rhubarb and Blender are external executables. Only use binaries you obtained from sources you trust. Keep credentials out of the runtime and avoid running untrusted assets/binaries in a privileged notebook.

### Phase 7: bounded scene assembly and checkpointed rendering

The notebook's Phase 7 panel uses the selected completed speech segment and its character. It is intentionally a **single-character, one-shot prototype**, not a general scene editor:

1. Install a trusted **Blender 5.3.x** executable separately. Enter its command or absolute path. This repository does not download/install Blender. The user must acknowledge asset rights and trust for both the GLB and binary.
2. Queue a scene by selecting a completed segment, setting a short duration, 12/24 FPS, a bounded 16:9 resolution (480×270, 640×360 or 960×540), camera preset, background color, and `auto`/CPU/GPU preference. Optional saved Phase 6 cues are snapshotted into the immutable render plan.
3. Click **Preflight / render next chunk**. Before copying the GLB into Blender, the runner performs a blank-scene Cycles device probe. Blender is invoked in background/factory-startup mode with autoexec disabled, Blender offline mode, no shell, a secret-minimized environment, two render threads, a 300-second wall timeout, and Linux/POSIX CPU, address-space, file-size and core-dump limits. `auto` tries a usable Cycles GPU and falls back to CPU if the probe or a frame fails; explicit GPU mode fails instead of silently switching.
4. Each click renders **at most 24 frames** (12 by default), validates complete PNG chunks/dimensions/CRCs, hashes every output, and atomically stores a chunk checkpoint under `projects/<project-id>/frames/<render-job-id>/`. Click again for the next chunk. On resume, only hash-verified chunks are skipped; a missing/tampered chunk can be retried. A chunk timeout or process failure is not checkpointed.
5. The generated stage uses a user-selected GLB, a normalized character root, a generated floor/world/lights, one static camera preset, and very restrained root idle motion. If a validated saved cue document is selected, exact existing morph/shape-key names may be set per frame; unknown/unmapped cues and jaw actions stay static. There is no multi-character blocking, walking/gesture generation, rig auto-detection, audio playback, dialogue concatenation, video encoding, or MP4 output.

**Import boundary and resource limits:** only a self-contained `.glb` up to 100 MiB is accepted for rendering. The prototype rejects `.gltf`/ZIP packages, external resources, extensions, embedded animation/camera definitions, sparse accessors and oversized scene counts; it caps node/mesh/accessor/primitive/morph complexity, render time to 10 seconds/240 frames, samples to 16, resolution to 960×540, one chunk to 24 frames, each PNG to 64 MiB, checkpointed PNG bytes to 512 MiB per chunk and 1 GiB per job, and the worker's address space to 8 GiB / CPU time to 360 seconds / single-file size to 128 MiB. PNG caps are application-level bounds, not a filesystem quota; POSIX process limits are best-effort and GPU VRAM is not hard-capped. Structural screening is not full glTF validation, malware scanning, or an OS/container sandbox. **Do not submit an asset you do not trust.**

The `bpy` worker script is separately marked GPL-3.0-or-later; see [its licence text](licenses/blender_worker-GPL-3.0-or-later.txt) and [licence register](LICENSES.md). Blender itself is not bundled. Ordinary service tests use a mock runner; an opt-in real Blender Colab cell now exercises a generated tiny GLB for 2 seconds at 480×270/12 FPS and checks 24 real PNG checkpoints. It has **not** been run or accepted; no real character, GPU/CPU fallback, Drive behavior, or image-quality sign-off is claimed. See [Phase 7](docs/phase7.md) and the [smoke runbook](docs/smoke-tests.md).

### Phase 8: bounded MP4 export prototype

Phase 8 selects one completed Phase 7 render and its linked verified speech segment, then builds one short MP4 with AAC audio and a configurable video encoder: `libx264` by default, with runtime fallback to available `libvpx-vp9` or `libsvtav1`. Optional user-supplied PCM WAV music is supported. The core snapshots and rechecks source hashes, runs a separately installed FFmpeg/ffprobe pair with fixed options and bounded resources, validates the MP4 container and probed streams/timing, and stores a hash-checked artifact. The notebook exposes codec/music controls, rights/trust acknowledgement, queue/run/refresh controls, verified playback for files up to 48 MiB, and a file link.

The product UI does not auto-install or bundle FFmpeg/ffprobe; install a trusted pair yourself and review its exact build configuration. AAC and at least one supported video encoder are required. The optional **manual smoke cell** installs the runtime's FFmpeg package via apt, records version/encoder/build output, creates a real 10-second test-pattern-plus-tone MP4 via the project's `FFmpegRunner`, and checks it with real ffprobe. The smoke test is not accepted yet. See [Phase 8](docs/phase8.md), the [Colab smoke runbook](docs/smoke-tests.md), and [LICENSES.md](LICENSES.md). Mock tests do not create playable media or establish live Colab, Drive, GPU, A/V quality, licensing, or rights acceptance; subprocess limits are not a hardened sandbox.

## Colab launcher

Open `notebooks/colab_launcher.ipynb` in Colab and run its setup cells. After mounting Drive, the launcher accepts either a trusted GitHub HTTPS URL or the cumulative repository ZIP produced with this project. ZIP extraction rejects traversal paths, symlink entries and oversized archives. Review the code before running it. Keep normal project `DATA_DIR` on mounted Drive and use one runtime per data directory.

The product UI does not auto-install or bundle Rhubarb, Blender or FFmpeg/ffprobe. The notebook has two additional **manual smoke-test cells**: one installs FFmpeg via apt and verifies a real test-pattern/tone MP4 with ffprobe; the other downloads official Blender 5.3.1 after SHA-256 verification and renders a generated `.glb` for two seconds on CPU. Smoke-test data is under ephemeral `/content`, not Drive. Both remain untested until run in Colab; exact steps and required logs are in [docs/smoke-tests.md](docs/smoke-tests.md). Do not run a repository or executable you do not trust. Blender rendering and FFmpeg export require trust/rights acknowledgements, and subprocess controls are not a sandbox. Do not run the optional TTS installation cell unless you understand its runtime and rights caveats. Free GPU access/session lifetime are not guaranteed. See [platform policy](docs/platform-policy.md).

## Local development and mocked tests

Python 3.10+; core dependencies do not install Torch, Transformers, model weights, Rhubarb, Blender, FFmpeg or Gradio.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
pip check
ruff check .
black --check studio_core scripts tests ui_notebook
python -m compileall -q studio_core scripts ui_notebook tests
pytest -q
```

The ordinary suite uses fake TTS/Rhubarb/Blender/FFmpeg components plus synthetic WAV/GLB/PNG data and MP4-box fixtures. The optional `tests/test_real_ffmpeg_smoke.py` and `tests/test_real_blender_smoke.py` integration tests are explicitly gated and skip by default; running a skipped test is not acceptance. Only the manually run Colab cells exercise the real executables. Local fixtures do not download models, require a GPU, or create real playable MP4/Blender frames. On 2026-12-18, local Python 3.13.18 validation passed **121 tests**, with **2 opt-in real-binary integration tests skipped**; Ruff, Black, `compileall`, `pip check`, and notebook JSON/code-cell checks passed. These remain local/mock checks. GitHub Actions is configured for Python 3.10–3.12 but has not run remotely unless this repository is pushed to an accessible remote.

## Troubleshooting

- **`DATA_DIR` error:** set it to an absolute writable path and rerun initialization.
- **Widgets missing:** enable Colab's custom widget manager from the launcher.
- **Character import rejected:** use a self-contained glTF 2.0 asset or a ZIP with exactly one glTF root and referenced relative files.
- **Script rejected:** use `Exact Attached Character Name: dialogue`, attach the speaker, and keep within the documented limits.
- **Speech job cannot queue:** save the valid script and explicitly save a compatible voice for every speaker; install/verify optional TTS dependencies only if generating audio.
- **Speech job interrupted:** reopen/refresh in the single-writer runtime and use **Start / resume**; use **Retry failed clips** for a failed job.
- **Rhubarb not found:** install a trusted release separately and enter its executable name or full path; this code does not auto-download or install it.
- **Blender unavailable/version rejected:** provide a trusted executable reporting Blender 5.3.x; this prototype will not auto-install or download it.
- **GLB rejected by Phase 7:** use a user-trusted, self-contained `.glb` within the Phase 7 subset limits. `.gltf` packages, data-URI buffers, extensions, animations, cameras and some valid glTF features are deliberately unsupported.
- **Blender preflight or GPU fails:** try explicit CPU mode or `auto`; `auto` may fall back to CPU, which can be slow. Do not claim a T4/GPU render unless measured in a real runtime.
- **FFmpeg/ffprobe missing or preflight rejected:** normal Phase 8 export requires AAC and one supported video encoder (`libx264`, `libvpx-vp9` or `libsvtav1`). The default prefers `libx264`, then falls back to VP9/AV1 if detected. Install a trusted pair; review its exact build/configuration, licence and codec/patent facts. The product UI does not install binaries. For the real test, use the manual apt-install cell and follow [smoke-tests.md](docs/smoke-tests.md); share the full log if it fails.
- **MP4 export fails validation:** inspect the saved job error, verify the selected Phase 7 render and linked WAV still pass their hashes, and retry with the recorded FFmpeg/ffprobe versions. Only the short supported settings and trusted PCM WAV music are accepted.
- **Render interrupted:** refresh render jobs and continue the same job; only complete PNG chunks with matching hashes are reused. Keep independent Drive backups.
- **Mapping falls back to static:** inspect the asset's actual controls externally. Phase 7 only tries exact morph/shape-key names; jaw cues remain static.
- **Gated TTS error:** accept model terms, use a read-only Hugging Face token, and verify network/Drive quota; never place tokens in notebook source or logs.
- **CUDA/dependency error:** check the GPU runtime and existing Torch/torchaudio pairing. Do not overwrite Colab's CUDA build with a random Torch wheel.
- **Newer/corrupt manifests:** schemas are not auto-migrated; back up and restore rather than editing unknown versions blindly.

## Project notes

- [Roadmap and acceptance gates](docs/roadmap.md)
- [Deferred/unbuilt features](docs/deferred.md)
- [Phase 0 research and decisions](docs/phase0.md)
- [Phase 2 character library](docs/phase2.md)
- [Phase 3 voice audition](docs/phase3.md)
- [Phase 4 script workspace](docs/phase4.md)
- [Phase 5 resumable jobs](docs/phase5.md)
- [Phase 6 lip-sync cues and mappings](docs/phase6.md)
- [Phase 7 scene render prototype](docs/phase7.md)
- [Phase 8 MP4 export prototype](docs/phase8.md)
- [Real-tool Colab smoke runbook](docs/smoke-tests.md)
- [Changelog](CHANGELOG.md)
- [Licence register](LICENSES.md)
- [Colab platform policy](docs/platform-policy.md)
- [Development guide](docs/development.md)
