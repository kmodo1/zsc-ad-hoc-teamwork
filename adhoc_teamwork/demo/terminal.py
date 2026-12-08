"""Draws the demo in a terminal, and plays it step by step.

Works on plain recorded data (see ``demo/recording.py``), so replaying needs only
the standard library. Set ``Style.color = False`` for terminals without colour.

Usage:
    meta, teams = load_recording("demo.json.gz")
    print(render(meta, teams))   # the latest frame of both kitchens, with the weights
    print(summary(meta, teams))  # the final comparison
"""

from __future__ import annotations

import re
import shutil
import signal
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional

from adhoc_teamwork.demo.recording import (
    ACTION_LABELS,
    SOUP_POINTS,
    Teams,
    comparison_rows,
    member_label,
    overrides,
    soups,
)

ARROWS = "↑↓→←"
# matplotlib's tab10 in the 256-colour palette, so the bars match the weight-trace plots.
MEMBER_COLORS = [32, 208, 34, 160, 97, 137, 175, 244, 142, 44]
OURS_BG, PARTNER_BG = 27, 214
COUNTER_BG, POT_BG, READY_BG, SERVE_BG, ONION_BG, DISH_BG = 238, 88, 28, 28, 178, 250
WHITE, BLACK = 231, 16
PARTIAL_BLOCKS = " ▏▎▍▌▋▊▉"
BAR_WIDTH = 40
LEFT_WIDTH = 46
SCREEN_WIDTH, SCREEN_HEIGHT = 96, 30
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class Style:
    """Drawing options, shared by every function here."""

    color = True


def paint(text: str, fg: Optional[int] = None, bg: Optional[int] = None, bold: bool = False) -> str:
    """``text`` with ANSI colours (256-colour indices), or unchanged without colour."""
    if not Style.color:
        return text
    codes = ["1"] if bold else []
    codes += [f"38;5;{fg}"] if fg is not None else []
    codes += [f"48;5;{bg}"] if bg is not None else []
    return f"\x1b[{';'.join(codes)}m{text}\x1b[0m" if codes else text


def pad(text: str, width: int) -> str:
    """Pad to ``width`` visible characters, ignoring colour codes."""
    return text + " " * max(0, width - len(ANSI.sub("", text)))


def pot_cell(meta: dict, obj: Optional[list]) -> str:
    """A pot: its number of onions, the steps left to cook (~N), or RDY."""
    if obj is None:
        return paint(" · " if Style.color else " P ", fg=WHITE, bg=POT_BG)
    _, _, _, items, cook_time = obj
    if items < meta["soup_size"]:
        return paint(f" {items} ", fg=WHITE, bg=POT_BG, bold=True)
    if cook_time < meta["cook_time"]:
        return paint(f"~{meta['cook_time'] - cook_time:<2d}", fg=WHITE, bg=POT_BG, bold=True)
    return paint("RDY", fg=WHITE, bg=READY_BG, bold=True)


def player_cell(ours: bool, direction: int, held: str) -> str:
    """A player: which way it faces and what it holds. A/B replace colour."""
    marker = " " if Style.color else ("A" if ours else "B")
    return paint(
        f"{marker}{ARROWS[direction]}{held or ' '}",
        fg=WHITE if ours else BLACK,
        bg=OURS_BG if ours else PARTNER_BG,
        bold=True,
    )


def terrain_cell(meta: dict, terrain: str, obj: Optional[list]) -> str:
    """Anything but a player: counters, pots, dispensers, serving windows, floor."""
    if terrain == "P":
        return pot_cell(meta, obj)
    if terrain == "X":
        return paint(f" {obj[2]} " if obj else ("   " if Style.color else " X "), fg=WHITE, bg=COUNTER_BG, bold=True)
    if terrain in ("O", "D"):
        return paint(f" {terrain} ", fg=BLACK, bg=ONION_BG if terrain == "O" else DISH_BG, bold=True)
    if terrain == "S":
        return paint(" S ", fg=WHITE, bg=SERVE_BG, bold=True)
    return "   "


def kitchen_lines(meta: dict, frame: dict) -> List[str]:
    """The kitchen, three characters per grid cell."""
    players = {(p[0], p[1]): (i == meta["position"], p[2], p[3]) for i, p in enumerate(frame["players"])}
    objects = {(o[0], o[1]): o for o in frame["objects"]}
    lines = []
    for y, row in enumerate(meta["terrain"]):
        cells = []
        for x, terrain in enumerate(row):
            if (x, y) in players:
                cells.append(player_cell(*players[(x, y)]))
            else:
                cells.append(terrain_cell(meta, terrain, objects.get((x, y))))
        lines.append("".join(cells))
    return lines


def weight_lines(names: List[str], weights: List[float]) -> List[str]:
    """One bar per member, the top one in bold."""
    top = max(range(len(weights)), key=weights.__getitem__)
    lines = []
    for k, (name, w) in enumerate(zip(names, weights)):
        cells = w * BAR_WIDTH
        full = min(int(cells), BAR_WIDTH)
        bar = "█" * full + (PARTIAL_BLOCKS[int((cells - full) * 8)] if full < BAR_WIDTH else "")
        label = paint(f"{name:>9}", bold=True) if k == top else f"{name:>9}"
        lines.append(
            f"   {label} {paint(bar.ljust(BAR_WIDTH), fg=MEMBER_COLORS[k % len(MEMBER_COLORS)])} {100 * w:3.0f}%"
        )
    return lines


def top_member_strip(history: List[List[float]], horizon: int, width: int) -> str:
    """One character per stretch of steps, coloured by the member with the most
    weight over that stretch (a digit for the member without colour)."""
    per = -(-horizon // width)  # steps per character, rounded up
    out = []
    for start in range(0, len(history), per):
        chunk = history[start : start + per]
        k = max(range(len(chunk[0])), key=lambda j: sum(w[j] for w in chunk))
        out.append(paint("█", fg=MEMBER_COLORS[k % len(MEMBER_COLORS)]) if Style.color else str(k % 10))
    return "".join(out)


def soups_line(score: float) -> str:
    """ "2 soups delivered · 40 points"."""
    return f"{paint(soups(score), bold=True)} delivered · {score:.0f} points"


def decision_lines(meta: dict, decided: List[dict]) -> List[str]:
    """The method's output: the weights, the action, and the top member's own choice."""
    now = decided[-1]
    lines = weight_lines([member_label(m) for m in meta["names"]], now["weights"])
    action = f"   our action: {paint(ACTION_LABELS[now['ego_action']], bold=True)}"
    if now.get("top_action") is not None:
        differ, total = overrides(decided)
        action += f"   top-weighted member alone: {ACTION_LABELS[now['top_action']]}   (blend differed on {differ} of {total} steps)"
    strip = top_member_strip([fr["weights"] for fr in decided], meta["horizon"], 50)
    return lines + [action, f"   top-weighted member so far: {strip}"]


def legend_lines() -> List[str]:
    """What the symbols mean."""
    ours = paint(" ↑ " if Style.color else "A↑ ", fg=WHITE, bg=OURS_BG, bold=True) + " our agent"
    partner = paint(" ↑ " if Style.color else "B↑ ", fg=BLACK, bg=PARTNER_BG, bold=True) + " partner"
    return [
        f" {ours}  {partner}   held/on counter: o onion, d dish, s soup · O/D piles · S serve",
        " pot: number of onions, ~N cooking (N steps left), RDY ready",
    ]


def render(meta: dict, teams: Teams) -> str:
    """The latest frame of each team's episode so far."""
    ours, other = teams["adaptive"], teams["other"]
    a, f = ours[-1], other[-1]
    decided = [fr for fr in ours if fr["weights"] is not None]
    step = min(len(ours) - 1, meta["horizon"])
    heading = paint(f"OURS: {len(meta['names'])} {meta['member_kind']}, adaptive weights", bold=True)
    out = [
        f" {paint('Real Overcooked', bold=True)} (ZSC-Eval) · layout {meta['layout']} · step {step:3d} / {meta['horizon']}",
        f" Partner: {paint(meta['partner'], bold=True)}, a held-out test partner that no part of our agent trained with",
        "",
        " " + pad(heading, LEFT_WIDTH) + paint(meta["other_label"].upper(), bold=True),
    ]
    for left, right in zip(kitchen_lines(meta, a), kitchen_lines(meta, f)):
        out.append("   " + pad(left, LEFT_WIDTH - 2) + right)
    out.append("   " + pad(soups_line(a["score"]), LEFT_WIDTH - 2) + soups_line(f["score"]))
    out.append("")
    prev = a["prev_partner_action"]
    last_action = ACTION_LABELS[prev] if prev is not None else "none yet"
    out.append(
        f" {paint('INPUT ', bold=True)}  our observation (the kitchen above) + partner's last action: {last_action}"
    )
    out.append(
        f" {paint('OUTPUT', bold=True)}  a weight for each member (sums to 1), then the most probable action of the mix"
    )
    if decided:
        out.extend(decision_lines(meta, decided))
    out.append("")
    return "\n".join(out + legend_lines())


def reference_lines(meta: dict) -> List[str]:
    """The full evaluation's returns for the same partner and seat."""
    ref = meta.get("reference")
    if not ref:
        return []
    rows = []
    if meta["versus"] != "fixed" and "pair_fixed" in ref:
        rows.append(("our members at fixed equal weights", ref["pair_fixed"]))
    if "pair_versus_family" in ref:
        rows.append((f"{ref['pair_versus_family'][0]} (mean of its trained agents)", ref["pair_versus_family"][1]))
    if "pair_best_agent" in ref:
        rows.append(
            (
                f"best of all {ref['n_existing_agents']} existing agents ({ref['pair_best_agent'][0]})",
                ref["pair_best_agent"][1],
            )
        )
    if "pair_learned_static" in ref:
        rows.append(("network weights frozen at their average", ref["pair_learned_static"]))
    if "pair_best_member" in ref:
        rows.append((f"best member alone ({ref['pair_best_member'][0]})", ref["pair_best_member"][1]))
    if "pair_best_baseline" in ref:
        rows.append((f"best existing method ({ref['pair_best_baseline'][0]})", ref["pair_best_baseline"][1]))
    return [f" {'Same partner and seat, ' + label:<74}{value:.1f}" for label, value in rows]


def summary(meta: dict, teams: Teams) -> str:
    """The closing comparison: this episode, and the full evaluation."""
    lines = ["", f" {f'Team return ({SOUP_POINTS} points per soup)':<48}{'ours':>10}{meta['other_short']:>16}"]
    lines += [f" {label:<48}{ours:>10.1f}{other:>16.1f}" for label, ours, other in comparison_rows(meta, teams)]
    differ, total = overrides(teams["adaptive"])
    if total:
        share = 100 * differ / total
        lines.append(
            f" Our blended action differed from the top-weighted member's on {differ} of {total} steps ({share:.0f}%)."
        )
    lines += reference_lines(meta)
    network = re.split(r"[\\/]runs[\\/]", meta["checkpoint"])[-1]
    lines.append(f" ({meta['action_rule']} actions; trained network: {network})")
    return "\n".join(lines)


@dataclass
class PlayOptions:
    """Pace of :func:`play`: slow steps first, then faster."""

    fps: float = 10
    slow_steps: int = 60
    fast_fps: float = 40
    draw: bool = True
    wait: bool = True  # for Enter on the first frame

    def seconds_per_step(self, step: int) -> float:
        """How long a step should stay on screen."""
        return 1.0 / (self.fps if step < self.slow_steps else self.fast_fps)


class EpisodeStepper:
    """Advances every team's episode together, keeping the frames seen so far."""

    def __init__(self, sources: Dict[str, Iterator[dict]]):
        self.teams: Teams = {team: [] for team in sources}
        self._steps = zip(*sources.values())

    def advance(self) -> bool:
        """One step of every team; False at the end."""
        frames = next(self._steps, None)
        if frames is None:
            return False
        for team, frame in zip(self.teams, frames):
            self.teams[team].append(frame)
        return True


def _show_first_frame(meta: dict, teams: Teams, options: PlayOptions) -> None:
    width, height = shutil.get_terminal_size((SCREEN_WIDTH, SCREEN_HEIGHT))
    sys.stdout.write("\x1b[2J\x1b[H" + render(meta, teams) + "\n")  # clear the screen
    if width < SCREEN_WIDTH or height < SCREEN_HEIGHT:
        print(
            f"\n Terminal is {width}x{height}; the demo is drawn for about {SCREEN_WIDTH}x{SCREEN_HEIGHT}. Zoom out or enlarge the window."
        )
    if options.wait:
        input("\n Press Enter to play...")
    sys.stdout.write("\x1b[2J\x1b[?25l")  # clear, and hide the cursor


def play(meta: dict, sources: Dict[str, Iterator[dict]], options: PlayOptions) -> Teams:
    """Steps every team's episode together, drawing each step unless told not to.
    The first Ctrl-C stops drawing but lets the episodes finish; a second quits.
    Returns every team's recorded frames.
    """
    stepper = EpisodeStepper(sources)
    teams = stepper.teams
    stepper.advance()
    if options.draw:
        _show_first_frame(meta, teams, options)

    skip: List[bool] = []

    def on_interrupt(_signum, _frame):
        skip.append(True)
        signal.signal(signal.SIGINT, signal.default_int_handler)

    previous_handler = signal.signal(signal.SIGINT, on_interrupt)
    try:
        while True:
            start = time.time()
            if not stepper.advance():
                break
            if options.draw and not skip:
                sys.stdout.write("\x1b[H" + render(meta, teams) + "\x1b[J")
                sys.stdout.flush()
                remaining = options.seconds_per_step(len(teams["adaptive"]) - 1) - (time.time() - start)
                time.sleep(max(0.0, remaining))
            elif options.draw and len(skip) == 1:
                skip.append(True)
                sys.stdout.write("\n Skipping to the end of the episode...")
                sys.stdout.flush()
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if options.draw:
            sys.stdout.write("\x1b[H" + render(meta, teams) + "\x1b[J\x1b[?25h\n")  # and show the cursor again
            sys.stdout.flush()
    return teams
