# Phase 8 — bounded audio/video export prototype

## Status and scope

**Prototype code and mocked tests are in place; the real Colab smoke tests have not been run.** Phase 8 connects one completed Phase 7 render job to the single verified speech WAV segment already linked by that render plan. It builds one short MP4 and can optionally mix one user-supplied PCM WAV music file. It is not a general editor, multi-shot assembler, publishing service, FFmpeg distribution, or security sandbox.

The notebook offers controls to select a completed render, choose the requested video encoder, add optional music and bounded gain, acknowledge input rights/trust, queue an immutable export plan, run FFmpeg/ffprobe, refresh jobs, and play or link a verified artifact. Core validation, job storage, subprocess invocation, and MP4 validation live in `studio_core/video_export.py`; the widget layer is an adapter.

## User workflow

1. Complete one Phase 7 render job and select it in the Phase 7/8 panel. The export is tied to that render's immutable plan, verified PNG checkpoints, and the corresponding completed speech-job unit; it does not accept a manually chosen or unrelated WAV.
2. Optionally upload one PCM `.wav` you own or are licensed to use. Supported music is bounded to 50 MiB and 120 seconds, RIFF/WAVE PCM, 1–2 channels, 8–192 kHz, and 1–4 bytes per sample. The file is copied into the export job as an immutable hash-checked snapshot. It is looped or trimmed to the rendered shot, mixed at a gain from 0.00 through 0.30, and passed through a limiter. No music is bundled, downloaded, or cleared for the user.
3. Read and check the rights/trust acknowledgement. It covers the selected media, uploaded WAV, and separately installed FFmpeg/ffprobe; it does **not** resolve the upstream speech-model/training-data/generated-output questions. Do not queue or publish content without the necessary input and output rights.
4. Install a trusted FFmpeg build and `ffprobe` separately in the runtime. The product UI does not download or bundle either executable. Preflight runs `ffmpeg -version`, `ffprobe -version`, and `ffmpeg -encoders`; it requires AAC and records the supported video encoders found in that actual build. The default request is `libx264`; when unavailable, the exporter chooses `libvpx-vp9`, then `libsvtav1`, if present. If no supported video encoder exists, the run fails with a message naming the supported encoder set and detected alternatives. An explicitly requested VP9/AV1 encoder does not silently change to another codec. Interrupted jobs must resume with the same tool-version pair and resolved video encoder.
5. Choose **Validate & build MP4**. The runner checks versions/encoders before staging verified input snapshots in a private temporary folder under `DATA_DIR/cache`. It invokes a fixed argument vector without a shell or user-provided filter/options, validates the ISO BMFF container, probes the streams/metadata, checks the immutable plan, hashes the final artifact, and atomically saves `projects/<project-id>/exports/<export-id>/final.mp4`.
6. The notebook displays inline playback only for a verified MP4 of at most 48 MiB; otherwise it provides a file link without embedding the large media payload. The final file is rechecked against the saved size/hash and its MP4 box structure before display/download.

## Supported prototype bounds

| Area | Current bound |
|---|---|
| Source | One completed Phase 7 render job and exactly its linked verified speech segment; every PNG checkpoint, speech manifest reference, source hash and plan link is rechecked |
| Video | 12 or 24 FPS; 1–10 seconds; at most 240 frames; 480×270, 640×360, or 960×540 |
| Video encoders | `libx264` (default); automatic fallback for the default request to detected `libvpx-vp9`, then `libsvtav1`; a user-selected fallback must itself be present |
| Audio | AAC, 48 kHz stereo output; source dialogue must be a valid verified PCM WAV and cover the rendered frames |
| Optional music | One uploaded PCM WAV, maximum 50 MiB / 120 seconds; gain 0.00–0.30; looped/trimmed to the shot |
| Final file | MP4 container with `ftyp`, `moov`, `mdat` in fast-start order; maximum 128 MiB; output codec, dimensions, frame rate, optional frame count, duration, audio format, byte size and SHA-256 checked |
| Child process | No shell; minimized environment; FFmpeg/ffprobe wall timeout 300 seconds (preflight 30 seconds); POSIX CPU limit 360 seconds, address-space limit 4 GiB, output-file limit 128 MiB, zero core dump; bounded log and ffprobe JSON files |

These are application/process limits and best-effort defense-in-depth, **not** hard filesystem quotas, a container, or a security boundary. A trusted executable can still exercise system-level behavior outside these controls. Only use media and binaries you trust. Linux/POSIX resource limits are required by the guarded runner; Colab runtimes, kernels, and Drive/FUSE semantics can differ.

## Real FFmpeg smoke test and Colab instructions

The repository contains a deliberately **non-mocked** smoke path:

- `scripts/ffmpeg_smoke.py` makes 120 CRC-valid 480×270 color-bar/test-pattern PNGs and a 10-second, 48 kHz tone WAV, calls the same real `FFmpegRunner.preflight()`, `encode()`, and `probe()` methods used by the service, then checks MP4/container, video codec, AAC audio stream, 10-second duration, dimensions, frame rate, and audio sample metadata with the selected real `ffprobe` executable.
- `tests/test_real_ffmpeg_smoke.py` is opt-in (`AI_CARTO_RUN_REAL_FFMPEG_SMOKE=1`) and uses installed FFmpeg/ffprobe; it does not substitute fake subprocesses. The ordinary suite skips it.
- A manual cell in `notebooks/colab_launcher.ipynb` installs FFmpeg through `apt`, prints and saves full `ffmpeg -version`, `ffmpeg -encoders`, `ffmpeg -buildconf`, and `ffprobe -version` output, then runs the script. Runbook and expected output: [Real-tool Colab smoke tests](smoke-tests.md).

The real Colab run is currently **untested/unaccepted**. No actual FFmpeg executable was run for this project in the development workspace. Mock MP4-box fixtures are not decodable media and do not establish codec interoperability or user-visible quality.

## FFmpeg, x264, output and rights notes

This code starts an **external CLI** selected by the user; Python does not link to FFmpeg libraries and this repository does not bundle an FFmpeg, ffprobe, or x264 executable. The default `libx264` encoder may be absent; the code detects the exact build's encoder list and can use VP9/AV1 instead.

The [official FFmpeg legal page](https://www.ffmpeg.org/legal.html) describes FFmpeg's base LGPL-2.1-or-later licensing, optional GPL components, identifies `libx264` as a GPL library in its guidance, and discusses codec patent questions separately. The [VideoLAN x264 source `COPYING`](https://code.videolan.org/videolan/x264/-/blob/master/COPYING) and the [x264 LLC licensing page](https://x264.org/licensing/) describe upstream x264 licensing information. Inspect the exact FFmpeg package/build configuration, encoder implementation, notices/source terms if software is redistributed, and applicable patent/codec facts. Encoding an MP4 and redistributing or linking software are distinct factual questions; this document does not determine the legal status of a particular build, distribution, output, or use. No legal conclusion or legal advice is provided. See [LICENSES.md](../LICENSES.md).

The exported file does not establish rights to the character, scene, dialogue, model-generated speech, music, or codec use. The notebook acknowledgement is not a licence, permission, model-output clearance, or legal opinion. Only use media for which you have the relevant rights and obtain suitable review before monetized publishing.

## Storage, retry, and tests

Each export plan is immutable and records source IDs/hashes, rendered timing, optional-music hash/metadata and gain. Job progress, tool-version identities, and the selected video encoder are stored with the project. Export jobs are serialized with an advisory writer lock. A stale `running` job is recovered as interrupted; a failed/interrupted export may be rerun. Completed outputs are verified by size/hash/container before playback and can be rebuilt if corrupt. Scratch input snapshots are deleted with their temporary directory; the optional music source snapshot remains in the export job folder. No cleanup/quota manager is provided.

The ordinary automated suite uses mocked Blender and FFmpeg/ffprobe and synthetic WAV/PNG/MP4-box fixtures. The fake MP4 is **not a decodable MP4**; parser and service checks establish contract behavior only. It does not launch real FFmpeg or ffprobe, generate playable media, validate H.264/VP9/AV1/AAC interoperability, render Blender frames, or exercise Colab, Drive, or GPU behavior. Run the two Colab cells described in [smoke-tests.md](smoke-tests.md); the report lines and full logs are required for real-tool acceptance.

## Open acceptance gates

Before describing Phase 8 as operationally accepted:

- Run the real 10-second synthetic FFmpeg/ffprobe smoke in a fresh user-approved Colab runtime and return the full version/build/encoder log plus `FFMPEG_SMOKE_REPORT`.
- Run the real 2-second Blender smoke in Colab and return its full version/render log plus `BLENDER_SMOKE_REPORT`.
- Both smoke tests must report `PASS`; a mocked test, laptop-only test, partial run, or missing log is not a Colab pass. Even a pair of passing smoke tests is necessary, not sufficient, for any wider production-readiness statement.
- Separately run a rights-cleared Phase 7 project render through real FFmpeg/ffprobe; independently play/probe the result; test dialogue-only and optional-music mixes; review A/V synchronization and sound; verify time/RAM/disk, widget playback/download, interruption/retry and Drive reconnect/durability.
- Resolve the model/training-data/generated-speech rights and every character, scene, texture, and music input before monetized distribution. Review exact executable/build licensing and codec/patent facts for the intended use.

**No real FFmpeg/ffprobe or Blender render, Colab/Drive/GPU acceptance, media-quality review, rights review, or production sign-off has been performed here.** Mocked CI is not live sign-off.
