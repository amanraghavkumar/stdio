import json
from pathlib import Path


def test_colab_launcher_notebook_is_valid_json_with_compilable_code() -> None:
    notebook_path = Path(__file__).parents[1] / "notebooks" / "colab_launcher.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["cells"]
    code = []
    for index, cell in enumerate(notebook["cells"]):
        assert cell["cell_type"] in {"markdown", "code"}
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            code.append(source)
            compile(source, f"{notebook_path}:cell-{index}", "exec")
    launcher = "\n".join(code)
    assert "requirements-tts.txt" in launcher
    assert "torch=={torch.__version__}" in launcher
    assert "torchaudio=={torchaudio.__version__}" in launcher
    assert "files.upload()" in launcher
    assert "ai-cartoon-studio-unpack" in launcher
    assert "PurePosixPath" in launcher and "stat.S_IFLNK" in launcher
    assert "extractall(" not in launcher
    assert "Rhubarb" in launcher
    assert "apt-get" in launcher and "ffmpeg_smoke.py" in launcher
    assert "-encoders" in launcher and "-buildconf" in launcher
    assert "FFMPEG_SMOKE_REPORT" in launcher and "REAL_FFMPEG_SMOKE_CELL=PASS" in launcher
    assert "blender_smoke.py" in launcher and "EXPECTED_SHA256" in launcher
    assert "BLENDER_SMOKE_REPORT" in launcher and "REAL_BLENDER_SMOKE_CELL=PASS" in launcher
    assert "two seconds" in launcher or "2s" in launcher
