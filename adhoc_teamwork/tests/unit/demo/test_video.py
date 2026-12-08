"""Unit tests for demo/video.py. Those that draw kitchens need the vendored ZSC-Eval
sprites, and all need Pillow.

Usage:
    pytest adhoc_teamwork/tests/unit/demo/test_video.py
"""

import os

import pytest

pytest.importorskip("PIL")

from PIL import Image, ImageChops, ImageDraw  # noqa: E402

from adhoc_teamwork.demo import video  # noqa: E402
from adhoc_teamwork.tests.unit.demo.sample import FIXED_REFERENCE, make_frame, make_recording  # noqa: E402


@pytest.fixture(scope="module")
def fonts():
    return video.Fonts()


@pytest.fixture(scope="module")
def sprites():
    if not os.path.isdir(video.GRAPHICS):
        pytest.skip("no Overcooked sprites")
    return video.Sprites(video.GRAPHICS)


@pytest.fixture
def draw():
    return ImageDraw.Draw(Image.new("RGB", (400, 400)))


def _different(a, b):
    # RGB, because for images with transparency getbbox looks only at the alpha channel.
    return ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox() is not None


# --- text ------------------------------------------------------------------------


def test_wrapping_keeps_every_word_within_the_width(draw, fonts):
    text = "one two three four five six seven eight nine ten"
    lines = video.wrap(draw, text, fonts.body, 120)
    assert " ".join(lines) == text and len(lines) > 1
    assert all(draw.textlength(line, font=fonts.body) <= 120 for line in lines)


def test_a_word_wider_than_the_line_gets_its_own_line(draw, fonts):
    assert video.wrap(draw, "a incomprehensibilities b", fonts.body, 30) == ["a", "incomprehensibilities", "b"]


def test_empty_text_has_no_lines(draw, fonts):
    assert video.wrap(draw, "", fonts.body, 100) == []


def test_wrapped_text_returns_the_y_below_it(draw, fonts):
    n_lines = len(video.wrap(draw, "one two three four", fonts.body, 60))
    assert video.wrapped(draw, 0, 10, "one two three four", fonts.body, "#000000", 60, 20) == 10 + 20 * n_lines


def test_rich_text_returns_where_it_ends(draw, fonts):
    parts = [("ab", fonts.body, "#000000"), ("cd", fonts.body_bold, "#000000")]
    expected = 5 + draw.textlength("ab", font=fonts.body) + draw.textlength("cd", font=fonts.body_bold)
    assert video.rich_text(draw, 5, 0, parts) == pytest.approx(expected)


def test_our_agent_wears_the_blue_hat():
    assert video.hat_colors(0) == ["blue", "orange"] and video.hat_colors(1) == ["orange", "blue"]


# --- kitchens --------------------------------------------------------------------


def test_every_sprite_the_kitchen_uses_exists(sprites):
    assert set(video.TILE_FRAMES.values()) <= set(sprites.sheets["terrain"])
    for direction in video.DIRECTIONS:
        assert {direction, f"{direction}-bluehat", f"{direction}-orangehat"} <= set(sprites.sheets["chefs"])
        assert {f"{direction}-{held}" for held in video.HELD.values()} <= set(sprites.sheets["chefs"])


def test_the_kitchen_is_one_tile_per_cell(sprites, fonts):
    meta, _ = make_recording()
    assert sprites.kitchen(meta, make_frame(), ["blue", "orange"], 30, fonts).size == (5 * 30, 3 * 30)


@pytest.mark.parametrize("objects", [[(2, 0, "s", 1, 0)], [(0, 1, "d", 0, 0)], [(0, 1, "s", 3, 20)]])
def test_objects_are_drawn(sprites, fonts, objects):
    meta, _ = make_recording()
    empty = sprites.kitchen(meta, make_frame(), ["blue", "orange"], 30, fonts)
    assert _different(empty, sprites.kitchen(meta, make_frame(objects=objects), ["blue", "orange"], 30, fonts))


def test_only_full_pots_are_timed(sprites):
    meta, _ = make_recording()
    image = Image.new("RGBA", (5 * video.UNSCALED_TILE, 3 * video.UNSCALED_TILE))
    assert sprites._draw_objects(image, meta, [(2, 0, "s", 2, 0)]) == []
    assert sprites._draw_objects(image, meta, [(2, 0, "s", 3, 7)]) == [(2, 0, 7)]
    assert sprites._draw_objects(image, meta, [(0, 1, "s", 3, 20)]) == [], "a served soup on a counter"


# --- frames and cards ------------------------------------------------------------


def test_an_episode_frame_has_the_videos_size(sprites, fonts):
    meta, teams = make_recording()
    assert video.episode_frame(meta, teams, 5, sprites, fonts).size == (video.W, video.H)


def test_frames_change_over_the_episode(sprites, fonts):
    meta, teams = make_recording()
    first, last = (video.episode_frame(meta, teams, t, sprites, fonts) for t in (0, 30))
    assert _different(first, last)


def test_steps_after_the_end_show_the_last_one(sprites, fonts):
    meta, teams = make_recording()
    end, beyond = (video.episode_frame(meta, teams, t, sprites, fonts) for t in (30, 99))
    assert not _different(end, beyond)


def test_cards_show_their_text(fonts):
    empty = video.card([], fonts, "Title")
    assert empty.size == (video.W, video.H)
    for style in ("body", "bold", "accent", "muted"):
        assert _different(empty, video.card([("Some text", style)], fonts, "Title"))


def test_the_end_card_shows_the_full_evaluation_when_there_is_one(fonts):
    plain = video.end_card(*make_recording(), fonts)
    assert _different(plain, video.end_card(*make_recording(reference=FIXED_REFERENCE), fonts))


def test_the_video_is_the_intro_the_episode_and_the_result(sprites, fonts):
    meta, teams = make_recording(steps=3)
    n = sum(1 for _ in video.video_frames(meta, teams, sprites, fonts))
    assert n == video.INTRO_FRAMES + 4 * video.SLOW_FACTOR + video.FPS + video.END_FRAMES
