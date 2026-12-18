"""Optional Indic Parler-TTS adapter; heavy/model imports are lazy and GPU-only."""

from __future__ import annotations

import importlib.metadata
import os
import platform
from io import BytesIO
from pathlib import Path
from typing import Any

from studio_core.models import VoiceProfile
from studio_core.tts import (
    INDIC_PARLER_ENGINE,
    INDIC_PARLER_MODEL_ID,
    INDIC_PARLER_REVISION,
    TTSError,
)

DESCRIPTION_TOKENIZER_ID = "google/flan-t5-large"
DESCRIPTION_TOKENIZER_REVISION = "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"
PARLER_LIBRARY_VERSION = "0.2.3"
TRANSFORMERS_VERSION = "4.46.1"
PINNED_TTS_PACKAGES = {
    "parler-tts": PARLER_LIBRARY_VERSION,
    "transformers": TRANSFORMERS_VERSION,
    "sentencepiece": "0.2.2",
    "protobuf": "4.25.9",
    "descript-audio-codec-unofficial": "1.0.0",
    "descript-audiotools-unofficial": "0.7.4",
    "argbind": "0.3.9",
    "randomname": "0.2.1",
    "soundfile": "0.14.0",
}


class IndicParlerBackend:
    """Loads the gated model on the current CUDA runtime and writes PCM WAV bytes.

    The Hugging Face token is kept only in memory. Model and tokenizer downloads
    use the supplied Drive-backed cache directory; no remote inference API is used.
    """

    engine_id = INDIC_PARLER_ENGINE
    model_id = INDIC_PARLER_MODEL_ID
    model_revision = INDIC_PARLER_REVISION

    def __init__(
        self,
        cache_dir: Path,
        token: str | None = None,
        *,
        data_root: Path | None = None,
    ) -> None:
        cache_path = Path(cache_dir).expanduser().absolute()
        self.data_root = Path(data_root or cache_path.parent).expanduser().absolute()
        try:
            cache_path.relative_to(self.data_root)
        except ValueError as exc:
            raise TTSError("Model cache must be located under the configured DATA_DIR.") from exc
        self.cache_dir = cache_path
        self._token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        self._model: Any | None = None
        self._prompt_tokenizer: Any | None = None
        self._description_tokenizer: Any | None = None
        self._torch: Any | None = None

    @property
    def cache_identity(self) -> str:
        """Include relevant loaded software and both immutable model revisions."""
        versions = []
        packages = (
            "torch",
            "torchaudio",
            "parler-tts",
            "transformers",
            "sentencepiece",
            "protobuf",
            "descript-audio-codec-unofficial",
            "descript-audiotools-unofficial",
            "argbind",
            "randomname",
            "soundfile",
            "numpy",
        )
        for package in packages:
            try:
                version = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                version = "missing"
            versions.append(f"{package}={version}")
        return "|".join(
            [
                f"python={platform.python_version()}",
                f"{self.model_id}@{self.model_revision}",
                f"{DESCRIPTION_TOKENIZER_ID}@{DESCRIPTION_TOKENIZER_REVISION}",
                *versions,
            ]
        )

    def _prepare_cache_dir(self) -> None:
        if self.data_root.is_symlink():
            raise TTSError("Model cache DATA_DIR must not be a symbolic link.")
        try:
            root_real = self.data_root.resolve(strict=True)
            relative = self.cache_dir.relative_to(self.data_root)
            current = self.data_root
            for segment in relative.parts:
                current = current / segment
                if current.is_symlink():
                    raise TTSError("Model cache path must not contain symbolic links.")
                current.mkdir(parents=False, exist_ok=True)
                current.resolve(strict=True).relative_to(root_real)
        except TTSError:
            raise
        except (OSError, ValueError) as exc:
            raise TTSError("Could not create a safe model cache directory under DATA_DIR.") from exc

    def validate_runtime_dependencies(self) -> None:
        """Check exact optional package versions without importing Torch or loading weights."""
        self._verify_pinned_packages()

    def _verify_pinned_packages(self) -> None:
        for package, expected in PINNED_TTS_PACKAGES.items():
            try:
                actual = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError as exc:
                raise TTSError(
                    f"Missing optional dependency {package}. Install requirements-tts.txt."
                ) from exc
            if actual != expected:
                raise TTSError(
                    f"TTS runtime requires {package}=={expected}; found {actual}. "
                    "Review requirements-tts.txt and restart the runtime."
                )

    def _load(self) -> None:
        if self._model is not None:
            return
        self._verify_pinned_packages()
        if not self._token:
            self._token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        if not self._token:
            raise TTSError(
                "Indic Parler-TTS is gated. Accept the model terms and set a read-only "
                "HF_TOKEN in this runtime; tokens are not saved by the studio."
            )
        try:
            import torch
            from parler_tts import ParlerTTSForConditionalGeneration
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise TTSError(
                "Optional TTS packages are missing. Install the pinned requirements-tts.txt "
                "in a CUDA Colab runtime, then restart the runtime."
            ) from exc
        if not torch.cuda.is_available():
            raise TTSError(
                "Indic Parler-TTS requires a CUDA GPU for this workflow. In Colab, select a "
                "GPU runtime; CPU inference is intentionally disabled."
            )
        try:
            self._prepare_cache_dir()
            model = ParlerTTSForConditionalGeneration.from_pretrained(
                self.model_id,
                revision=self.model_revision,
                cache_dir=str(self.cache_dir),
                token=self._token,
                torch_dtype=torch.float16,
            ).to("cuda:0")
            model.eval()
            prompt_tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                revision=self.model_revision,
                cache_dir=str(self.cache_dir),
                token=self._token,
            )
            description_repo = getattr(model.config.text_encoder, "_name_or_path", None)
            if description_repo != DESCRIPTION_TOKENIZER_ID:
                raise TTSError(
                    "The pinned model config refers to an unexpected description tokenizer; "
                    "review the model revision before continuing."
                )
            description_tokenizer = AutoTokenizer.from_pretrained(
                DESCRIPTION_TOKENIZER_ID,
                revision=DESCRIPTION_TOKENIZER_REVISION,
                cache_dir=str(self.cache_dir),
            )
        except TTSError:
            raise
        except Exception as exc:
            # Avoid displaying the underlying Hub exception: it may contain request details.
            raise TTSError(
                "Could not load the pinned TTS model/tokenizers. Check gated access, Drive quota, "
                "CUDA memory, and the optional dependency versions."
            ) from exc
        self._torch = torch
        self._model = model
        self._prompt_tokenizer = prompt_tokenizer
        self._description_tokenizer = description_tokenizer

    def synthesize_wav(self, text: str, profile: VoiceProfile) -> bytes:
        """Generate a single prompt using the model card's two-tokenizer API."""
        self._load()
        if profile.engine != self.engine_id or profile.model_revision != self.model_revision:
            raise TTSError("Voice profile does not match the pinned Indic Parler-TTS backend.")
        temperature = profile.settings.get("temperature", 1.0)
        max_new_tokens = profile.settings.get("max_new_tokens", 1024)
        if isinstance(temperature, bool) or not isinstance(temperature, (float, int)):
            raise TTSError("Voice temperature must be a number.")
        if not 0.1 <= float(temperature) <= 2.0:
            raise TTSError("Voice temperature must be between 0.1 and 2.0.")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise TTSError("max_new_tokens must be an integer.")
        if not 64 <= max_new_tokens <= 2048:
            raise TTSError("max_new_tokens must be between 64 and 2048.")

        try:
            torch = self._torch
            assert torch is not None
            description_inputs = self._description_tokenizer(
                profile.description, return_tensors="pt"
            ).to("cuda:0")
            prompt_inputs = self._prompt_tokenizer(text, return_tensors="pt").to("cuda:0")
            cuda_device = torch.cuda.current_device()
            with torch.inference_mode(), torch.random.fork_rng(devices=[cuda_device]):
                torch.manual_seed(profile.seed)
                torch.cuda.manual_seed_all(profile.seed)
                generation = self._model.generate(
                    input_ids=description_inputs.input_ids,
                    attention_mask=description_inputs.attention_mask,
                    prompt_input_ids=prompt_inputs.input_ids,
                    prompt_attention_mask=prompt_inputs.attention_mask,
                    do_sample=True,
                    temperature=float(temperature),
                    max_new_tokens=max_new_tokens,
                )
            waveform = generation.detach().float().cpu().numpy().squeeze()
            if waveform.ndim != 1 or waveform.size == 0:
                raise TTSError("The TTS model returned an empty or unsupported waveform.")
            import numpy as np
            import soundfile as sf

            if not np.isfinite(waveform).all():
                raise TTSError("The TTS model returned non-finite audio samples.")
            sampling_rate = int(self._model.config.sampling_rate)
            output = BytesIO()
            sf.write(output, waveform, sampling_rate, format="WAV", subtype="PCM_16")
            return output.getvalue()
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(
                "Indic Parler-TTS inference failed. Check GPU memory and use a shorter audition "
                "sample; completed audio is not saved if generation fails."
            ) from exc
