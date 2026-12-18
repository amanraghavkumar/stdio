# Real-tool Colab smoke tests (manual, not yet accepted)

## Current result

As of **2026-12-18**, neither real-tool smoke test has been run in Colab. The scripts and notebook cells are runnable, but the feature is still unaccepted. Mocked tests, local fixtures, or a successful compile are **not** substitutes for the real executable runs described here.

The smoke inputs are generated and synthetic: FFmpeg gets 120 CRC-valid color-bar PNG frames plus a 440 Hz PCM tone; Blender gets a generated, self-contained triangle `.glb` plus a synthetic tone required to satisfy the existing Phase 7 speech-job contract. No TTS model, user asset, GPU, or network access by the render worker is needed. The Blender cell downloads only the official Blender archive named below and checks its pinned SHA-256 before running it. The FFmpeg cell installs the runtime's apt package and records that exact build. Read the trust, rights and licensing caveats in [README](../README.md) and [LICENSES.md](../LICENSES.md) before running anything. These executables are not a security sandbox, and smoke success is not rights, quality, or production acceptance.

## Colab steps

1. Open the trusted repository's `notebooks/colab_launcher.ipynb` in a **fresh Google Colab runtime**. Run the initial setup cells so `repo` points at the checkout and its core requirements are installed. If asked to install optional TTS packages, answer **N**. The smoke tests use a synthetic WAV and do not need TTS. Do not provide private tokens. The Drive mount is not used by the smoke jobs; their generated data lives under `/content`.
2. Run the bottom notebook cell titled **Real FFmpeg/ffprobe acceptance smoke**. It runs `apt-get update`, installs `ffmpeg` from the Colab/Debian package source, records full `ffmpeg -version`, `ffmpeg -encoders`, `ffmpeg -buildconf`, and `ffprobe -version` output, then calls `scripts/ffmpeg_smoke.py`. The script calls the same project `FFmpegRunner.preflight()`, `encode()`, and `probe()` path as the Phase 8 exporter (no mocked subprocess). Default video selection is `libx264`; if it is not present the runner uses available `libvpx-vp9`, then `libsvtav1`. AAC is required. Real ffprobe must report the expected MP4 container, 10-second duration (within the exporter tolerance), video codec, 480×270 dimensions, 12 FPS, and a 48 kHz stereo AAC audio stream. A unique MP4 and data directory are created under `/content`.
3. Run the bottom notebook cell titled **Real Blender 5.3.1 acceptance smoke**. It installs the needed system libraries, downloads the official archive `https://download.blender.org/release/Blender5.3/blender-5.3.1-linux-x64.tar.xz`, verifies SHA-256 `32949925325bb85ee4273ea4c05841aa7abad81c5549c1543409f6824bc182fe`, and checks `blender --version`. It then calls `scripts/blender_smoke.py` with that real executable. Through `SceneRenderService` and the guarded `BlenderRunner`, it imports the generated `.glb` and renders **2.00 seconds at 12 FPS, 480×270, four Cycles samples on CPU**. Success requires a completed job and exactly 24 checkpointed PNGs passing the project's dimension/CRC/hash validation. The archive is about 406 MB; only run the cell if you trust the official source and are comfortable with the download/runtime package changes.
4. Do not interpret mocked test results or a partial cell run as a pass. Both cells must finish with their exact `REAL_*_SMOKE_CELL=PASS` line, exit code zero, and a `*_SMOKE_REPORT` JSON object whose `status` is `PASS`.

## Expected success output

FFmpeg begins with an unambiguous line similar to:

```text
PASS: real FFmpeg/ffprobe produced and validated a 10-second h264/AAC MP4 at 480x270 (... bytes).
FFMPEG_SMOKE_REPORT={"audio_channels": 2, "audio_codec": "aac", ... "duration_seconds": 10.0, ... "resolution": "480x270", "status": "PASS", ...}
REAL_FFMPEG_SMOKE_CELL=PASS
```

The selected video codec can instead be `vp9` or `av1` when `libx264` is not available; the report records requested and selected encoders. The printed encoder table and version/build configuration must be present in the cell output/log.

Blender begins with an unambiguous line similar to:

```text
Blender 5.3.1
PASS: real Blender rendered 2.00 seconds at 480x270/12 FPS; 24 checkpointed PNG frames passed hash/dimension validation using Blender 5.3.1 on CPU.
BLENDER_SMOKE_REPORT={"blender_version": "5.3.1", "completed_chunks": 1, "device": "CPU", "duration_seconds": 2.0, "frame_count": 24, "resolution": "480x270", "status": "PASS", ...}
REAL_BLENDER_SMOKE_CELL=PASS
```

Each notebook cell saves a complete text record to:

- `/content/phase8_ffmpeg_smoke.log`
- `/content/phase8_blender_smoke.log`

## What to send back

Send **both entire log files** or paste their complete contents, plus:

- the final `FFMPEG_SMOKE_REPORT=...` and `BLENDER_SMOKE_REPORT=...` lines;
- the final `REAL_FFMPEG_SMOKE_CELL=PASS` and `REAL_BLENDER_SMOKE_CELL=PASS` lines (or the full failure output);
- whether both cells were run in the same fresh Colab runtime, the runtime date/type, and whether the selected FFmpeg encoder was `libx264`, `libvpx-vp9`, or `libsvtav1`.

If either smoke fails, send that cell's **full log and traceback**, not just a summary. Do not send Drive credentials, Hugging Face tokens, or other secrets. A missing executable, hash mismatch, codec absence, timeout, or render/probe mismatch is a failed/unaccepted smoke test until resolved and rerun.

## Optional direct pytest invocation

These marked integration tests are skipped by default. On a machine/runtime where you have installed the real binaries, run:

```bash
AI_CARTO_RUN_REAL_FFMPEG_SMOKE=1 \
AI_CARTO_FFMPEG=/usr/bin/ffmpeg \
AI_CARTO_FFPROBE=/usr/bin/ffprobe \
python -m pytest -q -s tests/test_real_ffmpeg_smoke.py

AI_CARTO_RUN_REAL_BLENDER_SMOKE=1 \
AI_CARTO_BLENDER=/path/to/blender-5.3.1-linux-x64/blender \
python -m pytest -q -s tests/test_real_blender_smoke.py
```

Use the notebook for the requested Colab check. The FFmpeg integration test calls real FFmpeg/ffprobe through `FFmpegRunner`; the Blender integration test calls the actual Blender binary through `SceneRenderService`. A separate fake-runner Blender setup test exists only to test fixture/job wiring and is categorized as mock-only.
