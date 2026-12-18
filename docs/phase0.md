# Phase 0: go/no-go and risks

Review date 2026-12-18. Documentation review only; no live Colab T4 test.

| Component | Licence and commercial status | Decision |
|---|---|---|
| Indic Parler-TTS weights | Apache-2.0 per [card](https://huggingface.co/ai4bharat/indic-parler-tts), gated access; training-data and monetized-output questions remain unresolved in LICENSES.md | Conditional go for engineering/evaluation only: naturalness, T4 RAM, dependency install and commercial output rights unverified |
| Rhubarb 1.14.0 | [MIT](https://github.com/DanielSWolf/rhubarb-lip-sync/blob/master/LICENSE.md), commercial use allowed, third-party notices apply | Go with quality caveat; phonetic recognizer for Hindi/Hinglish is less precise |
| Blender | [GPL-3.0-or-later binaries](https://www.blender.org/about/license/); commercial rendered artwork allowed, bpy code needs GPL-compatible distribution | Conditional go: headless Cycles OptiX/CUDA preflight required; EEVEE EGL may fail or use slow software rendering |
| FFmpeg | [LGPL/GPL depending on build](https://www.ffmpeg.org/legal.html); commercial use allowed with obligations; codec patents separate | Conditional go after checking actual binary, flags and encoders; avoid nonfree builds |

Speaker names on model card: Hindi Rohit, Divya, Aman, Rani (recommended Rohit, Divya); Indian English recommended Thoma, Mary. Hinglish quality is not guaranteed. The [Parler library setup](https://github.com/huggingface/parler-tts/blob/main/setup.py) currently constrains transformers to 4.46.1. Fixed seed and prompt do not promise perfect voice identity or cross-platform bitwise reproducibility; preserve generated audio and versions.

Rhubarb produces 2D mouth cues, not a universal 3D mapping. Morph targets need matching/authoring; a jaw bone can animate amplitude; if neither exists a mouth cannot move without mesh changes. Arbitrary skeletons/clips cannot automatically support reliable gestures or walking. Fallback is a simple talking-head style: static staging, camera cuts, supported mouth/jaw controls, restrained idle motion and no claimed lip-sync where controls are absent. Render short, checkpointed chunks with low-sample Cycles, reduced resolution/fps if necessary. Colab GPU availability, session lifespan and speed are not guaranteed; chunk checkpoints may still need partial redo. See platform-policy.md.

## Model-rights update from Phase 3 review (2026-12-18)

The current Indic Parler-TTS card labels the weights Apache-2.0 but now recommends Indic-Speak for better TTS. It also still has open questions from 2026-09-07 about the “CC V1” dataset row, the annotation layer and output-rights scope (card discussions [#30](https://huggingface.co/ai4bharat/indic-parler-tts/discussions/30) and [#31](https://huggingface.co/ai4bharat/indic-parler-tts/discussions/31)). This strengthens the earlier caveat: **conditional go for engineering/evaluation only; no monetized publication clearance pending rights review**. Parler remains the prototype's Phase 0 evaluation target, not a production-approved backend decision; no alternative model was silently adopted. See `docs/phase3.md` and `LICENSES.md`.
