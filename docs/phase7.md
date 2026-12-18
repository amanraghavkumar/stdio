# Phase 7 — bounded scene assembly and checkpointed Blender rendering

## Status

**Implementation, mocked tests, and an opt-in real Blender smoke harness are in place; no real Blender binary has been run for acceptance.** This phase adds a notebook workflow for a single character, one completed speech clip, generated static staging/camera/background, subtle root idle motion, optional exact-name morph cue keys, and checkpointed PNG chunks. Ordinary render-service tests use a fake runner. Real Blender version/import/render compatibility, GPU/CPU behavior, Colab/Drive durability, user-visible quality and rights remain unaccepted until the manual smoke and later operational checks are run.

This is intentionally not a general-purpose Blender bridge. The Phase 0/2/6 trust boundaries still apply: only a bounded, self-contained GLB can reach Blender; do not submit arbitrary/untrusted user assets. The current structural screening and OS process limits are not a malware scanner or a hardened sandbox. Never use this on an asset/binary you do not trust.

## User workflow

1. Install a trusted Blender **5.3.x** release in the runtime separately. The repository does not bundle or download Blender. Enter its command or absolute executable path in the Phase 7 notebook controls.
2. Choose an attached character with a self-contained `.glb`, a completed speech-job segment for that character, and optionally a Phase 6 cue document whose audio and asset hashes match. The app requires an explicit trust/rights acknowledgement before queueing.
3. Set 1–10 seconds, 12 or 24 FPS, one of three 16:9 output resolutions (480×270, 640×360, 960×540), a camera preset, a background color, Cycles sample count up to 16, and `auto`, CPU, or GPU device preference. The immutable render plan records input hashes, options, and cue snapshot/hash. Blender's exact version is recorded in the job after preflight and must match on resume.
4. Click **Preflight / render next chunk**. Before providing the GLB to the worker, the Blender runner performs a blank-scene Cycles device probe. The worker validates its request, asset hash, Blender version and cue data, imports the GLB, creates a floor, camera, world/background and lights, stages a normalized character root, and renders the next bounded frame chunk.
5. Each invocation renders at most 24 frames (12 by default). Complete PNGs are checked for dimensions, chunk structure, CRC, size and total storage; a hash-verified checkpoint is atomically persisted. Refresh/reopen and invoke the same job for the next chunk. Incomplete/failed chunks are not marked complete; a damaged completed chunk can be removed and retried.
6. The UI links only to frames verified against the render checkpoint. Phase 7 itself has no audio playback or video export; Phase 8 separately adds a bounded prototype to combine one completed render with its linked speech segment.

## Supported prototype scope

- One selected attached character GLB and one associated completed speech segment per job.
- Blender 5.3.x, Cycles, factory-startup/background mode, offline operation, auto-execution disabled, fixed/small thread count, and no network-dependent scene resources.
- Self-contained GLB only. `.gltf`, ZIPs, external URI-backed buffers/resources, and glTF extensions are rejected for the Blender boundary. Embedded PNG/JPEG images may be stored in the GLB BIN buffer or as bounded PNG/JPEG data URIs.
- Generated simple stage, floor, world/background, lights and a fixed camera preset; conservative unit normalization and restrained root bob/turn only. No walk cycles, gestures, multi-character blocking, custom stage editor or imported animation playback.
- Optional Phase 6 cue snapshot. The worker supports only exact-name existing morph/shape keys when safe to find; cue intervals are applied as per-frame weights. Missing targets and jaw actions remain static. No jaw animation, retargeting, morph discovery, validation of semantic effect, key smoothing, or claim of compatibility with arbitrary rigs.
- 12/24 FPS, 1–10 seconds (maximum 240 frames), 480×270 / 640×360 / 960×540, samples up to 16, chunks of at most 24 frames, checkpointed PNG byte cap of 512 MiB per chunk and 1 GiB per render job, and per-frame PNG cap of 64 MiB. These are application-level checks, not a general filesystem quota.

The phase deliberately renders image sequences only. Dialogue remains separate WAVs. No audio/video mux, music, MP4/FFmpeg, playback or publishing flow is implemented until Phase 8.

## GLB import and resource safeguards

The service first screens a standalone GLB (maximum 100 MiB), verifies its declared GLB version and exact file/JSON/BIN layout, rejects duplicate JSON keys and unsupported extensions/resources, and checks bounded scenes, nodes, meshes, primitives, accessors, buffers, indices, morph targets and references. It requires a single embedded binary buffer and applies restrictive node/skin/scene reference and count checks. It rejects animation definitions, camera definitions, sparse accessors and features outside the prototype profile; structurally valid skin references are screened, but no rig behavior is certified. Embedded PNG/JPEG image data may use a data URI or bufferView; external URI-backed resources are rejected. This is a compatibility and resource gate, not comprehensive glTF conformance validation.

The worker re-hashes the staged asset and rejects unexpected request fields, paths, IDs, dimensions, device/sample/frame/chunk settings, and cue contents. Scratch/cache paths are checked for private-directory expectations, symlink/path containment and bounded cleanup. Output paths are contained under the job frame directory and PNGs are independently parsed/CRC checked before checkpointing. Stored render JSON/checkpoints have model-specific byte/count bounds; frame storage has a cumulative cap. Checkpoint indexes and frame/chunk metadata must be internally consistent. Completed chunks are re-hashed on access; corrupted completed output is removed from the index and can be rerendered.

The runner passes an explicit argument vector (no shell), uses Blender background/factory-startup flags, disables autoexec and network access, clears credential-bearing environment variables, limits threads, sets a finite wall timeout, and on POSIX applies CPU time (360 seconds), address space (8 GiB), output file size (128 MiB) and zero-core limits. A temporary worker request is private and removed. Blender is an independent process but not a security container; GPU VRAM/driver work is not strictly bounded, and OS limits vary by Colab/runtime. Do not treat these controls as permission to run hostile inputs.

## Device behavior

The standalone preflight asks Blender to enumerate usable Cycles devices without importing the user GLB. `auto` prefers an available supported GPU and otherwise uses CPU. If a GPU preflight or render fails, the runner can retry a bounded chunk on CPU; the selected effective device is recorded. Explicit GPU mode does not silently change to CPU. GPU/driver availability and fallback behavior are environment-dependent and have not been tested on real hardware. CPU rendering may be slow even for the small limits.

## Storage and resume

Render plans are immutable job snapshots stored under the project render-job directory. Output frames and checkpoint indexes are stored under the corresponding job frame directory. Each chunk records its contiguous frame range, Blender/device result and ordered frame records with sizes/hashes; the fixed dimensions are held in the immutable render plan and rechecked for every PNG. A successful chunk is first validated, then its checkpoint metadata is atomically written. Only completed, hash-matching chunks count toward progress or appear in the UI. Re-running a completed job verifies its frames; a changed/missing frame invalidates the chunk for retry. A failed worker, timeout, invalid PNG, or unverified partial chunk does not advance the checkpoint.

Local atomic writes and locks are not proof of Google Drive/FUSE durability, locking, reconnect recovery, or multi-runtime safety. Use one notebook runtime per `DATA_DIR`, maintain separate backups, and verify files after reconnect. No live Drive test was performed.

## Real Blender Colab smoke test

The notebook includes a manual cell that downloads the official Blender 5.3.1 Linux archive, checks the pinned upstream SHA-256, verifies `blender --version`, and runs `scripts/blender_smoke.py` with the actual executable. The script generates a tiny self-contained triangle `.glb` and synthetic two-second PCM tone, then submits them through the existing speech-job and `SceneRenderService` path to the guarded real `BlenderRunner`. It renders 2 seconds at 12 FPS, 480×270, four Cycles samples on CPU; success requires exactly 24 real PNG frames in one checkpoint, each validated for expected dimensions, PNG structure/CRC and recorded hash. The test does not run TTS or use a user-supplied asset.

Run the **Real Blender 5.3.1 acceptance smoke** cell at the bottom of `notebooks/colab_launcher.ipynb` in a fresh Colab runtime after the repository setup cells (answer `N` to optional TTS installation). Expected output includes `Blender 5.3.1`, an unambiguous `PASS: real Blender rendered 2.00 seconds at 480x270/12 FPS; 24 checkpointed PNG frames ...`, `BLENDER_SMOKE_REPORT={..."status": "PASS"...}`, and `REAL_BLENDER_SMOKE_CELL=PASS`. The complete captured output is saved to `/content/phase8_blender_smoke.log`. Exact steps, trust caveats, and failure reporting are in [smoke-tests.md](smoke-tests.md).

This harness is implemented but **has not been run in Colab**. A fake-runner setup test checks only project/fixture wiring; it is listed as mock-only and is not Blender acceptance. The subprocess/resource boundary remains defense-in-depth, not a hardened sandbox: run only the verified official executable and the generated test asset, never an untrusted `.glb` or binary.

## Blender licensing note

Blender is not bundled. The project-authored worker script which uses Blender's `bpy` API is marked **GPL-3.0-or-later** and its full text is in `licenses/blender_worker-GPL-3.0-or-later.txt`. See `LICENSES.md`. This notice does not grant rights to character assets or generated speech. Recheck the selected Blender release/licensing and upstream version compatibility before operational use.

## Tests and open acceptance gates

The ordinary suite checks strict GLB screening, immutable render plans, hash-bound jobs, checkpoint/index integrity, chunk progression/resume, corrupt/missing-frame repair, PNG dimension/chunk/CRC checks, timeouts, process argument/environment isolation, version/device preflight behavior, and a notebook flow from a completed fake speech clip to saved PNGs. These Blender service tests use a fake runner. `tests/test_real_blender_smoke.py` contains one mock-only setup test and one separately marked, opt-in real-binary integration test; the latter skips unless `AI_CARTO_RUN_REAL_BLENDER_SMOKE=1` and a Blender executable is configured. Neither a passing mock test nor skipped integration test counts as a real render.

The manual Colab cell uses a real Blender 5.3.1 executable and the tiny generated `.glb` described above. Its result remains **untested**. Before broader Phase 7 sign-off, run that smoke in a fresh user-approved Colab runtime, return the full log and `BLENDER_SMOKE_REPORT`, then separately test a rights-cleared project asset, available GPU and fallback behavior, notebook reconnect/resume and PNG integrity after Drive reconnect; inspect camera/staging/morph-cue quality; measure time, memory and disk; and confirm the selected binary plus asset rights. No such live acceptance has occurred. Earlier TTS/Rhubarb/rights gates also remain open. **No production-readiness claim is made.**
