from __future__ import annotations

from pathlib import Path

from scripts.smoke_assets import sine_wav_bytes, tiny_glb_bytes, write_test_pattern_png
from studio_core.characters import CharacterStore
from studio_core.config import Settings
from studio_core.render_jobs import _validate_png
from studio_core.storage import ProjectStore
from studio_core.video_export import _wav_metadata


def test_smoke_assets_are_valid_bounded_project_inputs(tmp_path: Path) -> None:
    settings = Settings(tmp_path / "data")
    projects = ProjectStore(settings)
    characters = CharacterStore(settings, projects)
    character = characters.add_character(
        name="Smoke Triangle",
        upload_name="phase8_smoke_triangle.glb",
        content=tiny_glb_bytes(),
    )
    assert character.asset_format == "glb"
    assert characters.get_asset_path(character.id).is_file()

    png_path = tmp_path / "pattern.png"
    write_test_pattern_png(png_path, 48, 27, 1)
    byte_size, digest = _validate_png(png_path, (48, 27))
    assert byte_size > 100
    assert len(digest) == 64

    sample_rate, channels, frames, duration = _wav_metadata(
        sine_wav_bytes(2.0),
        label="smoke tone",
        maximum_bytes=1024 * 1024,
        maximum_duration=2.0,
    )
    assert (sample_rate, channels, frames) == (48000, 1, 96000)
    assert duration == 2.0
