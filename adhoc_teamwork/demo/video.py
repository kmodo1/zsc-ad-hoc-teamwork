"""Draws a recorded demo as video frames, with Overcooked's own sprites.

A title card, the episode (both kitchens, each step's input and output, points so
far, a caption), and a result card. The text comes from ``demo/captions.py``.
Needs Pillow.

Usage:
    meta, teams = load_recording("demo.json.gz")
    for image in video_frames(meta, teams, Sprites(GRAPHICS), Fonts()):
        writer.append_data(np.asarray(image))
"""

from __future__ import annotations

import json
import os
from typing import Iterator, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from adhoc_teamwork.demo import captions
from adhoc_teamwork.demo.recording import ACTION_LABELS, Teams, comparison_rows, member_label, overrides, soups

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRAPHICS = os.path.join(REPO, "ZSC-Eval", "zsceval", "envs", "overcooked", "overcooked_ai_py", "data", "graphics")
FONT_DIRS = ["/usr/share/fonts/dejavu-sans-fonts", "/usr/share/fonts/truetype/dejavu"]
W, H = 1280, 720
FPS = 20
INTRO_FRAMES = int(4.5 * FPS)
END_FRAMES = 9 * FPS
SLOW_STEPS, SLOW_FACTOR = 60, 3  # the first steps stay on screen longer
TILE = 56  # pixels per kitchen cell
# The presentation's palette.
BG, INK, BODY, MUTED, ACCENT, RULE, GREY = "#F7F5F0", "#1C1C1C", "#4A4A4A", "#7A7A7A", "#2453A6", "#D9D5CC", "#8C8A85"
BAR_BG = "#ECE9E2"
MEMBER_COLORS = [
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B",
    "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF", "#393B79", "#AD494A",
]  # fmt: skip
TILE_FRAMES = {" ": "floor", "X": "counter", "O": "onions", "T": "tomatoes", "P": "pot", "D": "dishes", "S": "serve"}
DIRECTIONS = ["NORTH", "SOUTH", "EAST", "WEST"]
HELD = {"o": "onion", "d": "dish", "s": "soup-onion"}
UNSCALED_TILE = 15


class Fonts:
    """The text styles, from Inter in ``font_dir`` if given, else DejaVu Sans."""

    def __init__(self, font_dir: Optional[str] = None):
        regular, bold = ["Inter-Regular.ttf", "DejaVuSans.ttf"], ["Inter-Bold.ttf", "DejaVuSans-Bold.ttf"]
        semibold = ["Inter-SemiBold.ttf"] + bold
        directories = [d for d in [font_dir] + FONT_DIRS if d]
        self.title = self._load(bold, 30, directories)
        self.card_title = self._load(bold, 40, directories)
        self.heading = self._load(semibold, 21, directories)
        self.body = self._load(regular, 18, directories)
        self.body_bold = self._load(semibold, 18, directories)
        self.small = self._load(regular, 15, directories)
        self.small_bold = self._load(semibold, 15, directories)
        self.timer = self._load(bold, 22, directories)
        self.big = self._load(bold, 26, directories)

    @staticmethod
    def _load(names: List[str], size: int, directories: List[str]):
        """The first of ``names`` that any directory has, else Pillow's own font."""
        for name in names:
            for directory in directories:
                path = os.path.join(directory, name)
                if os.path.exists(path):
                    return ImageFont.truetype(path, size)
        return ImageFont.load_default(size)


class Sprites:
    """Overcooked's sprite sheets, cut into named images."""

    def __init__(self, graphics_dir: str):
        self.sheets = {sheet: self._cut(graphics_dir, sheet) for sheet in ("terrain", "objects", "soups", "chefs")}

    @staticmethod
    def _cut(graphics_dir: str, sheet: str) -> dict:
        """{sprite name: image} of one sheet. Two JSON layouts are in use."""
        image = Image.open(os.path.join(graphics_dir, f"{sheet}.png")).convert("RGBA")
        with open(os.path.join(graphics_dir, f"{sheet}.json")) as f:
            spec = json.load(f)
        if "textures" in spec:
            frames = spec["textures"][0]["frames"]
        else:
            frames = [dict(v, filename=k) for k, v in spec["frames"].items()]
        sprites = {}
        for frame in frames:
            r = frame["frame"]
            sprites[frame["filename"].split(".")[0]] = image.crop((r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
        return sprites

    def _paste(self, image: Image.Image, sheet: str, name: str, x: int, y: int) -> None:
        image.alpha_composite(self.sheets[sheet][name], (x * UNSCALED_TILE, y * UNSCALED_TILE))

    def _draw_terrain(self, image: Image.Image, terrain: List[str]) -> None:
        for y, row in enumerate(terrain):
            for x, cell in enumerate(row):
                self._paste(image, "terrain", TILE_FRAMES.get(cell, "floor"), x, y)

    def _draw_players(self, image: Image.Image, players: list, hats: List[str]) -> None:
        for (x, y, direction, held), hat in zip(players, hats):
            facing = DIRECTIONS[direction]
            self._paste(image, "chefs", facing + (f"-{HELD[held]}" if held else ""), x, y)
            self._paste(image, "chefs", f"{facing}-{hat}hat", x, y)

    def _draw_objects(self, image: Image.Image, meta: dict, objects: list) -> List[Tuple[int, int, int]]:
        """Returns (x, y, cooking time) of every full pot, to label after scaling."""
        timers = []
        for x, y, kind, num_items, cook_time in objects:
            if kind != "s":
                self._paste(image, "objects", {"o": "onion", "d": "dish"}[kind], x, y)
                continue
            status = "done"
            if meta["terrain"][y][x] == "P":
                status = "cooked" if cook_time >= meta["cook_time"] else "idle"
                if num_items == meta["soup_size"]:
                    timers.append((x, y, cook_time))
            self._paste(image, "soups", f"soup_{status}_tomato_0_onion_{num_items}", x, y)
        return timers

    def kitchen(self, meta: dict, frame: dict, hats: List[str], tile: int, fonts: Fonts) -> Image.Image:
        """The kitchen as Overcooked's own visualizer draws it."""
        terrain = meta["terrain"]
        image = Image.new("RGBA", (len(terrain[0]) * UNSCALED_TILE, len(terrain) * UNSCALED_TILE), (155, 101, 0, 255))
        self._draw_terrain(image, terrain)
        self._draw_players(image, frame["players"], hats)
        timers = self._draw_objects(image, meta, frame["objects"])
        image = image.resize((image.width * tile // UNSCALED_TILE, image.height * tile // UNSCALED_TILE), Image.NEAREST)
        draw = ImageDraw.Draw(image)
        for x, y, cook_time in timers:  # elapsed cooking steps, drawn as the visualizer does
            text = str(cook_time)
            width = draw.textlength(text, font=fonts.timer)
            draw.text((x * tile + (tile - width) / 2, y * tile + tile * 0.62), text, font=fonts.timer, fill=(255, 0, 0))
        return image


def rich_text(draw, x: float, y: float, parts: List[tuple]) -> float:
    """Draws (text, font, colour) runs one after another on a line. Returns where it ends."""
    for text, font, color in parts:
        draw.text((x, y), text, font=font, fill=color)
        x += draw.textlength(text, font=font)
    return x


def wrap(draw, text: str, font, width_px: float) -> List[str]:
    """``text`` split into lines of at most ``width_px`` pixels."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=font) > width_px and line:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line] if line else lines


def wrapped(draw, x: float, y: float, text: str, font, color: str, width_px: float, line_height: float) -> float:
    """Draws wrapped text. Returns the y below it."""
    for line in wrap(draw, text, font, width_px):
        draw.text((x, y), line, font=font, fill=color)
        y += line_height
    return y


def hat_colors(position: int) -> List[str]:
    """Each player's hat: blue for our agent, orange for the partner."""
    return ["blue", "orange"] if position == 0 else ["orange", "blue"]


# --- the episode ---------------------------------------------------------------


def _draw_header(draw, meta: dict, t: int, fonts: Fonts) -> None:
    draw.text((40, 22), f"Our agent vs. {captions.versus_name(meta)}, same test partner", font=fonts.title, fill=INK)
    step = f"step {min(t, meta['horizon'])} / {meta['horizon']}"
    draw.text((W - 40 - draw.textlength(step, font=fonts.heading), 28), step, font=fonts.heading, fill=MUTED)
    seat = "player 1" if meta["position"] == 0 else "player 2"
    draw.text(
        (40, 64),
        f"Real Overcooked (ZSC-Eval), layout {meta['layout']}. Partner {meta['partner']} is a held-out test agent. "
        f"Ours plays as {seat}. Blue hat: our agent. Orange hat: partner.",
        font=fonts.small,
        fill=BODY,
    )


def _draw_kitchens(image, draw, meta, a, f, left, right, top, sprites, fonts) -> int:
    """Both kitchens and scores. Returns the y below the kitchens."""
    draw.text(
        (left, top - 30),
        f"Ours: {len(meta['names'])} {meta['member_kind']}, adaptive weights",
        font=fonts.heading,
        fill=ACCENT,
    )
    draw.text((right, top - 30), captions.right_label(meta), font=fonts.heading, fill=BODY)
    for x, frame in ((left, a), (right, f)):
        kitchen = sprites.kitchen(meta, frame, hat_colors(meta["position"]), TILE, fonts)
        image.paste(kitchen.convert("RGB"), (x, top))
    bottom = top + len(meta["terrain"]) * TILE
    for x, frame, color in ((left, a, ACCENT), (right, f, BODY)):
        draw.text((x, bottom + 8), f"{soups(frame['score'])} · {frame['score']:.0f} points", font=fonts.big, fill=color)
    return bottom


def _draw_top_member(draw, decided: List[dict], left: int, y: int, fonts: Fonts) -> None:
    """What the top-weighted member alone would do, and a badge when the blend differs."""
    now = decided[-1]
    differ, total = overrides(decided)
    x = rich_text(
        draw,
        left,
        y,
        [
            ("top-weighted member alone: ", fonts.small, BODY),
            (ACTION_LABELS[now["top_action"]], fonts.small_bold, INK),
            (f"   blend differed on {differ} of {total} steps", fonts.small, MUTED),
        ],
    )
    if now["top_action"] != now["ego_action"]:
        badge = "blend differs now"
        width = draw.textlength(badge, font=fonts.small_bold)
        draw.rounded_rectangle((x + 10, y - 1, x + 22 + width, y + 18), radius=4, fill=ACCENT)
        draw.text((x + 16, y), badge, font=fonts.small_bold, fill="#FFFFFF")


def _draw_weights(draw, meta: dict, weights: List[float], left: int, bars_top: int, fonts: Fonts) -> None:
    """One bar per member, the top one in bold."""
    n = len(weights)
    top_k = max(range(n), key=weights.__getitem__)
    row = min(15, (H - 6 - bars_top) // n)
    bar_x, bar_w = left + 84, 370
    for k, (name, w) in enumerate(zip([member_label(m) for m in meta["names"]], weights)):
        y = bars_top + k * row
        font, color = (fonts.small_bold, INK) if k == top_k else (fonts.small, BODY)
        draw.text((left, y - 2), name, font=font, fill=color)
        draw.rectangle((bar_x, y + 1, bar_x + bar_w, y + row - 3), fill=BAR_BG)
        if w > 0.002:
            draw.rectangle(
                (bar_x, y + 1, bar_x + max(2, int(w * bar_w)), y + row - 3), fill=MEMBER_COLORS[k % len(MEMBER_COLORS)]
            )
        draw.text((bar_x + bar_w + 10, y - 2), f"{100 * w:.0f}%", font=font, fill=color)


def _draw_decision(
    draw, meta: dict, decided: List[dict], prev_action: Optional[int], left: int, y0: int, fonts: Fonts
) -> None:
    """The method's input (the partner's last action) and output (weights and action)."""
    last = ACTION_LABELS[prev_action] if prev_action is not None else "none yet"
    rich_text(
        draw,
        left,
        y0,
        [
            ("INPUT  ", fonts.small_bold, ACCENT),
            ("our observation (the kitchen) + partner's last action: ", fonts.small, BODY),
            (last, fonts.small_bold, INK),
        ],
    )
    if not decided:
        return
    now = decided[-1]
    rich_text(
        draw,
        left,
        y0 + 22,
        [
            ("OUTPUT  ", fonts.small_bold, ACCENT),
            ("weights below, then the mix's most probable action: ", fonts.small, BODY),
            (ACTION_LABELS[now["ego_action"]], fonts.small_bold, INK),
        ],
    )
    bars_top = y0 + 48
    if now.get("top_action") is not None:
        _draw_top_member(draw, decided, left, y0 + 44, fonts)
        bars_top = y0 + 70
    _draw_weights(draw, meta, now["weights"], left, bars_top, fonts)


def _draw_points_chart(draw, meta: dict, teams: Teams, t: int, right: int, y0: int, fonts: Fonts) -> int:
    """Points over time for both teams. Returns the y of the chart's bottom."""
    ours, other = teams["adaptive"], teams["other"]
    cx0, cx1, cy0, cy1 = right + 40, W - 120, y0 + 30, y0 + 128
    final_max = max(ours[-1]["score"], other[-1]["score"], 100)
    y_max = 100 * -(-final_max // 100)  # rounded up to a multiple of 100
    draw.text((right, y0), "Points so far", font=fonts.small_bold, fill=INK)
    for value in (0, y_max // 2, y_max):
        y = cy1 - (cy1 - cy0) * value / y_max
        draw.line((cx0, y, cx1, y), fill=RULE, width=1)
        draw.text((right, y - 9), f"{value:.0f}", font=fonts.small, fill=MUTED)
    draw.text((cx0, cy1 + 4), "0", font=fonts.small, fill=MUTED)
    draw.text((cx1 - 26, cy1 + 4), str(meta["horizon"]), font=fonts.small, fill=MUTED)

    ends = {}
    for frames, color, label in ((other, GREY, meta["other_short"]), (ours, ACCENT, "ours")):
        points = [
            (cx0 + (cx1 - cx0) * s / meta["horizon"], cy1 - (cy1 - cy0) * frames[s]["score"] / y_max)
            for s in range(min(t, len(frames) - 1) + 1)
        ]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        ends[label] = (points[-1], color)
    gap = ends[meta["other_short"]][0][1] - ends["ours"][0][1]
    nudge = max(0, (18 - gap) / 2)  # keep the two end labels from overlapping
    for label, ((x, y), color) in ends.items():
        draw.text((x + 8, y - 9 + (-nudge if label == "ours" else nudge)), label, font=fonts.small_bold, fill=color)
    return cy1


def episode_frame(meta: dict, teams: Teams, t: int, sprites: Sprites, fonts: Fonts) -> Image.Image:
    """The whole picture at step ``t``."""
    ours, other = teams["adaptive"], teams["other"]
    a, f = ours[min(t, len(ours) - 1)], other[min(t, len(other) - 1)]
    decided = [fr for fr in ours[: t + 1] if fr["weights"] is not None]
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    left, right, top = 40, W - 40 - len(meta["terrain"][0]) * TILE, 122
    _draw_header(draw, meta, t, fonts)
    bottom = _draw_kitchens(image, draw, meta, a, f, left, right, top, sprites, fonts)
    y0 = bottom + 48
    _draw_decision(draw, meta, decided, a["prev_partner_action"], left, y0, fonts)
    chart_bottom = _draw_points_chart(draw, meta, teams, t, right, y0, fonts)
    wrapped(draw, right, chart_bottom + 30, captions.caption(meta, teams, t), fonts.small, INK, W - 40 - right, 21)
    return image


# --- the cards -----------------------------------------------------------------


def card(lines: List[Tuple[str, str]], fonts: Fonts, title: str) -> Image.Image:
    """A page of (text, style) lines under a title."""
    styles = {
        "body": (fonts.body, BODY, 30),
        "bold": (fonts.body_bold, INK, 30),
        "accent": (fonts.body_bold, ACCENT, 30),
        "muted": (fonts.small, MUTED, 24),
    }
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    draw.text((80, 70), title, font=fonts.card_title, fill=INK)
    y = 150
    for text, style in lines:
        if style == "gap":
            y += 16
            continue
        font, color, line_height = styles[style]
        y = wrapped(draw, 80, y, text, font, color, W - 160, line_height)
    return image


def intro_card(meta: dict, fonts: Fonts) -> Image.Image:
    """What the video shows."""
    return card(captions.intro_lines(meta), fonts, "Demo: one episode with a test partner")


def end_card(meta: dict, teams: Teams, fonts: Fonts) -> Image.Image:
    """Both teams' returns, context for them, and why."""
    other = meta["other_short"]
    image = card([], fonts, f"Result with {meta['partner']}")
    draw = ImageDraw.Draw(image)
    x_label, x_ours, x_other, y = 80, 820, 1040, 150
    draw.text((x_ours, y), "Ours", font=fonts.body_bold, fill=ACCENT)
    draw.text((x_other, y), other[0].upper() + other[1:], font=fonts.body_bold, fill=BODY)
    draw.text((x_label, y), "Points per episode (20 per soup)", font=fonts.body_bold, fill=INK)
    y += 38
    for label, ours_value, other_value in comparison_rows(meta, teams):
        draw.line((x_label, y - 8, W - 80, y - 8), fill=RULE, width=1)
        draw.text((x_label, y), label, font=fonts.body, fill=BODY)
        draw.text((x_ours, y), f"{ours_value:.1f}", font=fonts.body_bold, fill=ACCENT)
        draw.text((x_other, y), f"{other_value:.1f}", font=fonts.body_bold, fill=BODY)
        y += 38
    draw.line((x_label, y - 8, W - 80, y - 8), fill=RULE, width=1)
    y += 14
    context, why, note = captions.context_text(meta), captions.why_text(meta, teams), captions.selection_note(meta)
    if context:
        y = wrapped(draw, x_label, y, context, fonts.body, BODY, W - 160, 30)
    y += 18
    if why:
        y = wrapped(draw, x_label, y, why, fonts.body_bold, INK, W - 160, 30)
        y += 18
    if note:
        wrapped(draw, x_label, y, note, fonts.small, MUTED, W - 160, 24)
    return image


def video_frames(meta: dict, teams: Teams, sprites: Sprites, fonts: Fonts) -> Iterator[Image.Image]:
    """Every frame of the video, in order, at ``FPS``."""
    intro = intro_card(meta, fonts)
    for _ in range(INTRO_FRAMES):
        yield intro
    for t in range(max(len(frames) for frames in teams.values())):
        image = episode_frame(meta, teams, t, sprites, fonts)
        for _ in range(SLOW_FACTOR if t < SLOW_STEPS else 1):
            yield image
    for _ in range(FPS):  # hold the last step for a second
        yield image
    end = end_card(meta, teams, fonts)
    for _ in range(END_FRAMES):
        yield end
