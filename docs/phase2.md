# Phase 2 — Projects and user-created character library

## Delivered

- The notebook adapter can create/open a project and manage a shared character library, add a library character to a project, and detach it without deleting the shared asset.
- `studio_core.characters.CharacterStore` owns all character validation, persistence, lookup and project attachment operations. The ipywidgets layer only extracts the uploaded bytes and calls the core.
- Character folders use random UUIDs, contain `manifest.json` plus the original asset/package files, and live below `DATA_DIR/characters/`. Project metadata stores character UUID references so the same character can be reused across projects. Hashes record the original uploaded payload for future cache/checkpoint identity; they do not certify file safety or licence ownership.
- No new runtime package was added. Pydantic v2 and ipywidgets remain the direct dependencies.

## Input formats and safety limits

- A single self-contained `.glb` (glTF 2.0), or self-contained `.gltf` using embedded `data:` URIs.
- A `.zip` package containing exactly one `.gltf` root plus any relative `.bin`/texture dependencies it references. Paths are normalized and checked; archive traversal, absolute/ambiguous paths, symlinks, special files, encrypted/unsupported compression, duplicate paths and missing resources are rejected.
- Upload cap: 100 MiB. ZIP expanded-size cap: 300 MiB. ZIP entry cap: 256. glTF JSON root cap: 32 MiB. Only ZIP STORE/DEFLATE are accepted.
- Standard glTF buffer/image URIs are checked. Network URLs, absolute paths, and references escaping the ZIP root are rejected. A malformed/unknown schema or a missing manifest/asset is reported and skipped from library listing.

These checks are bounded structural validation, **not** full glTF schema validation, malware scanning, or proof of rig/shape-key compatibility. Do not import an untrusted model into an unsandboxed Blender process. The package must contain user-created assets or assets the user has the rights to use. A 3D preview, rig/morph inspection, character deletion, upload resume, multi-writer locking, full project backup/recovery and Drive durability are not part of Phase 2.

## Storage and operational caveats

All persistent files are written below configured `DATA_DIR`; the Colab launcher defaults this to mounted Google Drive. The upload widget temporarily holds bytes in notebook-process memory. Character import writes into a temporary directory under the shared library, validates it, then promotes it to a UUID directory; this limits partial entries but is not a distributed transaction. Google Drive FUSE may not provide local-filesystem atomicity/durability. Keep backups and verify files after reconnecting. The application remains single-writer; do not edit or operate the same data directory from concurrent runtimes.

## Test and run

```bash
pip install -r requirements-dev.txt
pip check
ruff check .
black --check studio_core tests ui_notebook
pytest -q
```

Open `notebooks/colab_launcher.ipynb`, mount Drive, clone a trusted repository and use a Drive-backed `DATA_DIR`. From the notebook: create/open a project; import a self-contained GLB/GLTF or ZIP bundle; optionally attach it; reuse it from the library in another project. No live Colab widget, Drive, Blender, or GPU test was run for this phase. Unit tests create small synthetic glTF fixtures and exercise upload rejection, zip-path safeguards, library persistence and project references.

## Subsequent phase boundary (historical note)

Phase 2 itself delivered no voice settings, TTS or script workflow. Later phases added optional short TTS auditions and per-character saved voices (Phase 3), validated scripts (Phase 4), resumable segment-level speech jobs (Phase 5), a mocked Phase 6 Rhubarb cue/explicit rig-mapping prototype, a bounded/mocked Phase 7 Blender image-sequence prototype, and a bounded/mocked Phase 8 one-shot MP4-export prototype. Phase 7 is not a general animation or hardened asset sandbox. No live Colab/Drive/T4, real Rhubarb/Blender/FFmpeg, real-rig, audio/video-quality, or rights acceptance is claimed.
