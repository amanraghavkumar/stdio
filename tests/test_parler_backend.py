from __future__ import annotations

import sys
import types
import wave
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from studio_core.models import VoiceProfile
from studio_core.parler_backend import (
    DESCRIPTION_TOKENIZER_ID,
    DESCRIPTION_TOKENIZER_REVISION,
    IndicParlerBackend,
    PINNED_TTS_PACKAGES,
)
from studio_core.tts import INDIC_PARLER_ENGINE, INDIC_PARLER_REVISION, TTSError


def _profile() -> VoiceProfile:
    return VoiceProfile(
        engine=INDIC_PARLER_ENGINE,
        language="hi",
        description="Divya's voice is clear, close and slightly fast.",
        speaker_name="Divya",
        seed=7,
        settings={"temperature": 1.0, "max_new_tokens": 128},
        model_revision=INDIC_PARLER_REVISION,
    )


def test_backend_is_lazy_and_does_not_import_optional_runtime_at_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    real_import = builtins.__import__
    attempted: list[str] = []

    def recording_import(name: str, *args: object, **kwargs: object):
        if name.split(".")[0] in {"torch", "parler_tts", "transformers", "soundfile"}:
            attempted.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", recording_import)
    backend = IndicParlerBackend(tmp_path / "models", token="runtime-token")
    assert backend.model_revision == INDIC_PARLER_REVISION
    assert attempted == []


def test_runtime_version_guard_matches_optional_requirements_file() -> None:
    requirements = Path(__file__).parents[1] / "requirements-tts.txt"
    declared = {}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            package, separator, version = line.partition("==")
            assert separator
            declared[package] = version
    assert declared == PINNED_TTS_PACKAGES


def test_optional_backend_enforces_exact_direct_dependency_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import studio_core.parler_backend as module

    backend = IndicParlerBackend(tmp_path / "models", token="runtime-token")
    monkeypatch.setattr(
        module.importlib.metadata,
        "version",
        lambda package: "4.45.0" if package == "transformers" else PINNED_TTS_PACKAGES[package],
    )
    with pytest.raises(TTSError, match=r"transformers==4.46.1"):
        backend._verify_pinned_packages()


def test_model_token_gating_is_checked_before_download(tmp_path: Path) -> None:
    backend = IndicParlerBackend(tmp_path / "models")
    backend._verify_pinned_packages = lambda: None  # type: ignore[method-assign]
    with pytest.raises(TTSError, match="gated"):
        backend._load()
    assert not (tmp_path / "models").exists()


def test_model_cache_rejects_symlinked_directory(tmp_path: Path) -> None:
    data_root = tmp_path / "drive"
    data_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    model_cache = data_root / "cache" / "huggingface"
    model_cache.parent.mkdir()
    model_cache.symlink_to(outside, target_is_directory=True)

    backend = IndicParlerBackend(model_cache, token="runtime-token", data_root=data_root)
    with pytest.raises(TTSError, match="symbolic link"):
        backend._prepare_cache_dir()
    assert list(outside.iterdir()) == []


def test_model_cache_rejects_paths_outside_data_dir(tmp_path: Path) -> None:
    data_root = tmp_path / "drive"
    data_root.mkdir()
    with pytest.raises(TTSError, match="under the configured DATA_DIR"):
        IndicParlerBackend(tmp_path / "outside-model-cache", data_root=data_root)


def test_generation_uses_two_tokenizers_and_pinned_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import studio_core.parler_backend as backend_module

    tokenizer_calls: list[tuple[str, dict[str, object]]] = []
    model_calls: list[tuple[str, dict[str, object]]] = []
    generate_calls: list[dict[str, object]] = []
    seeded: list[tuple[str, int]] = []

    class Batch:
        def __init__(self, label: str) -> None:
            self.input_ids = f"ids:{label}"
            self.attention_mask = f"mask:{label}"

        def to(self, device: str) -> Batch:
            assert device == "cuda:0"
            return self

    class FakeTokenizer:
        def __init__(self, repo: str) -> None:
            self.repo = repo

        def __call__(self, text: str, return_tensors: str) -> Batch:
            assert return_tensors == "pt"
            return Batch(f"{self.repo}:{text}")

    class FakeModel:
        config = SimpleNamespace(
            text_encoder=SimpleNamespace(_name_or_path=DESCRIPTION_TOKENIZER_ID),
            sampling_rate=24000,
        )

        def to(self, device: str) -> FakeModel:
            assert device == "cuda:0"
            return self

        def eval(self) -> None:
            return None

        def generate(self, **kwargs: object) -> object:
            generate_calls.append(kwargs)
            return FakeGeneration()

    class FakeGeneration:
        def detach(self) -> FakeGeneration:
            return self

        def float(self) -> FakeGeneration:
            return self

        def cpu(self) -> FakeGeneration:
            return self

        def numpy(self) -> FakeArray:
            return FakeArray()

    class FakeArray:
        ndim = 1
        size = 240

        def squeeze(self) -> FakeArray:
            return self

    class Finite:
        def all(self) -> bool:
            return True

    def soundfile_write(
        file: BytesIO, waveform: FakeArray, sample_rate: int, *, format: str, subtype: str
    ) -> None:
        assert format == "WAV"
        assert subtype == "PCM_16"
        with wave.open(file, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(b"\x00\x00" * waveform.size)

    def tokenizer_from_pretrained(repo: str, **kwargs: object) -> FakeTokenizer:
        tokenizer_calls.append((repo, kwargs))
        return FakeTokenizer(repo)

    def model_from_pretrained(repo: str, **kwargs: object) -> FakeModel:
        model_calls.append((repo, kwargs))
        return FakeModel()

    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "float16"
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        manual_seed_all=lambda seed: seeded.append(("cuda", seed)),
    )
    fake_torch.manual_seed = lambda seed: seeded.append(("cpu", seed))
    fake_torch.inference_mode = nullcontext
    fake_torch.random = SimpleNamespace(fork_rng=lambda devices: nullcontext())

    fake_parler = types.ModuleType("parler_tts")
    fake_parler.ParlerTTSForConditionalGeneration = SimpleNamespace(
        from_pretrained=model_from_pretrained
    )
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=tokenizer_from_pretrained)
    fake_numpy = types.ModuleType("numpy")
    fake_numpy.isfinite = lambda waveform: Finite()
    fake_soundfile = types.ModuleType("soundfile")
    fake_soundfile.write = soundfile_write

    monkeypatch.setattr(
        backend_module.IndicParlerBackend, "_verify_pinned_packages", lambda self: None
    )
    for name, module in (
        ("torch", fake_torch),
        ("parler_tts", fake_parler),
        ("transformers", fake_transformers),
        ("numpy", fake_numpy),
        ("soundfile", fake_soundfile),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    backend = IndicParlerBackend(tmp_path / "models", token="runtime-token")
    content = backend.synthesize_wav("नमस्ते", _profile())

    assert model_calls[0][0] == "ai4bharat/indic-parler-tts"
    assert model_calls[0][1]["revision"] == INDIC_PARLER_REVISION
    assert tokenizer_calls[0][0] == "ai4bharat/indic-parler-tts"
    assert tokenizer_calls[0][1]["revision"] == INDIC_PARLER_REVISION
    assert tokenizer_calls[1] == (
        DESCRIPTION_TOKENIZER_ID,
        {"revision": DESCRIPTION_TOKENIZER_REVISION, "cache_dir": str(backend.cache_dir)},
    )
    assert generate_calls == [
        {
            "input_ids": "ids:google/flan-t5-large:Divya's voice is clear, close and slightly fast.",
            "attention_mask": "mask:google/flan-t5-large:Divya's voice is clear, close and slightly fast.",
            "prompt_input_ids": "ids:ai4bharat/indic-parler-tts:नमस्ते",
            "prompt_attention_mask": "mask:ai4bharat/indic-parler-tts:नमस्ते",
            "do_sample": True,
            "temperature": 1.0,
            "max_new_tokens": 128,
        }
    ]
    assert seeded == [("cpu", 7), ("cuda", 7)]
    with wave.open(BytesIO(content), "rb") as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnframes() == 240
