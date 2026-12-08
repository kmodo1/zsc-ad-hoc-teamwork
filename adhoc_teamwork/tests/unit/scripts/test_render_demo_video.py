"""Unit tests for scripts/render_demo_video.py. Drawing is tested in unit/demo/.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_render_demo_video.py
"""

import os

import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from adhoc_teamwork.demo.recording import save_recording  # noqa: E402
from adhoc_teamwork.demo.video import GRAPHICS  # noqa: E402
from adhoc_teamwork.scripts import render_demo_video as script  # noqa: E402
from adhoc_teamwork.tests.unit.demo.sample import make_recording  # noqa: E402


@pytest.fixture
def recording(tmp_path):
    if not os.path.isdir(GRAPHICS):
        pytest.skip("no Overcooked sprites")
    path = str(tmp_path / "demo.json.gz")
    save_recording(path, *make_recording(steps=3))
    return path


def test_arguments_have_defaults():
    args = script.parse_args(["demo.json.gz"])
    assert args.poster_step == 120 and args.mp4 is None and args.graphics_dir == GRAPHICS


def test_gif_frames_are_smaller_with_a_palette():
    frame = script.gif_frame(Image.new("RGB", (script.W, script.H), "#2453A6"))
    assert frame.size == script.GIF_SIZE and frame.mode == "P"


def test_only_a_poster_is_written_when_only_it_was_asked_for(recording, tmp_path):
    poster = tmp_path / "poster.png"
    script.main([recording, "--poster", str(poster), "--poster-step", "1"])
    assert Image.open(poster).size == (script.W, script.H)


def test_a_gif_is_animated_and_skips_the_title_card(recording, tmp_path, monkeypatch, capsys):
    images = [Image.new("RGB", (script.W, script.H), color) for color in ("red", "green", "blue")]
    monkeypatch.setattr(script, "INTRO_FRAMES", 2)
    monkeypatch.setattr(script, "video_frames", lambda *args: iter([images[0]] * 2 + [images[1], images[1], images[2]]))
    gif = tmp_path / "demo.gif"
    script.main([recording, "--gif", str(gif)])
    with Image.open(gif) as image:
        assert image.n_frames == 2, "every other frame after the intro"
    capsys.readouterr()
