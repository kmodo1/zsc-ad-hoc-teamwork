"""The text of the demo video: episode captions, and the title and result cards.

Everything is derived from one recording (see ``demo/recording.py``), so the text
always matches the numbers in it. Standard library only; ``demo/video.py`` draws it.

Usage:
    meta, teams = load_recording("demo.json.gz")
    caption(meta, teams, t=120)      # what the weights are doing at step 120
    intro_lines(meta)                # [(text, style), ...] of the title card
    why_text(meta, teams)            # the result card's explanation
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from adhoc_teamwork.demo.recording import Teams, comparison_rows, lock_step, overrides

START_STEPS = 30  # how long the opening caption stays
BLEND_STEPS = 220  # until when a blending episode's caption describes the blend
LOCK_STEPS, HOLD_STEPS = 12, 140  # how long, after locking on, the next two captions stay
SMALL_GAIN = 10  # points below which adapting "adds little"


def _reference(meta: dict) -> dict:
    """The full evaluation's returns, {} if the recording has none."""
    return meta.get("reference") or {}


def versus_name(meta: dict) -> str:
    """The other team, for titles."""
    return "fixed equal weights" if meta["versus"] == "fixed" else meta["other_short"]


def versus_is_best_existing(meta: dict) -> bool:
    """Whether the other team is the best existing agent with this partner and seat."""
    best = _reference(meta).get("pair_best_agent", [None])[0]
    return meta["versus"] != "fixed" and best == meta["other_short"]


def right_label(meta: dict) -> str:
    """The right-hand kitchen's heading."""
    if versus_is_best_existing(meta):
        return f"{meta['other_short']}: best existing agent with this partner"
    return meta["other_label"][0].upper() + meta["other_label"][1:]


def so_far(meta: dict, teams: Teams, t: int) -> str:
    """Scores at step ``t``, and the full evaluation's."""
    other = meta["other_short"]
    a, b = (teams[team][min(t, len(teams[team]) - 1)]["score"] for team in ("adaptive", "other"))
    text = f"So far: ours {a:.0f} points, {other} {b:.0f}."
    rows = comparison_rows(meta, teams)
    if len(rows) > 1:
        text += (
            f" Over the full evaluation with this partner and seat: ours {rows[1][1]:.0f}, {other} {rows[1][2]:.0f}."
        )
    return text


def _blending_caption(meta: dict, teams: Teams, t: int) -> str:
    """For an episode whose weights stay spread out: the action is a blend."""
    frames, n, kind = teams["adaptive"], len(meta["names"]), meta["member_kind"]
    if t < START_STEPS:
        alone = f"; {meta['other_short']} plays alone" if meta["versus"] != "fixed" else ""
        return f"Both teams start from the same state. Ours mixes {n} {kind} with learned weights{alone}."
    if t < BLEND_STEPS:
        top = max(frames[min(t, len(frames) - 2)]["weights"])
        differ, total = overrides(frames[: t + 1])
        return (
            f"The weights stay spread over several {kind}: the largest is {100 * top:.0f}% right now. The members mostly agree; "
            f"so far the blended action differed from the top-weighted member's on {differ} of {total} steps."
        )
    return so_far(meta, teams, t)


def _locking_caption(meta: dict, frames: List[dict], lock: int, k: int) -> str:
    """Up to shortly after the weights settle on member ``k`` at step ``lock``."""
    names, start = meta["names"], frames[0]["weights"]
    first = frames[lock]["weights"][k]
    top0 = sorted(range(len(start)), key=lambda j: -start[j])[:2]
    return (
        f"Step 0: before the partner has moved, the weights are spread out ({names[top0[0]]} {100 * start[top0[0]]:.0f}%, "
        f"{names[top0[1]]} {100 * start[top0[1]]:.0f}%). By step {lock} the network puts {100 * first:.0f}% on {names[k]}."
    )


def _holding_caption(meta: dict, k: int) -> str:
    """While the weights stay on member ``k``."""
    names = meta["names"]
    best, average = _reference(meta).get("pair_best_member"), meta.get("average_weights")
    text = f"It keeps most of the weight on {names[k]}"
    if best and best[0] == names[k]:
        text += ", the member that does best with this partner on its own"
    if average:
        text += f". Averaged over its training partners it gives {names[k]} only {100 * average[k]:.0f}%, so this choice is specific to this partner"
    return text + "."


def caption(meta: dict, teams: Teams, t: int) -> str:
    """What the weights are doing, from the recording; changes three times."""
    ref, frames, n = _reference(meta), teams["adaptive"], len(meta["names"])
    lock, k = lock_step(frames)
    if lock is None:
        return _blending_caption(meta, teams, t)
    if t < lock + LOCK_STEPS:
        return _locking_caption(meta, frames, lock, k)
    if t < lock + HOLD_STEPS:
        return _holding_caption(meta, k)
    best = ref.get("pair_best_member")
    if meta["versus"] == "fixed" and best and ref.get("pair_fixed") is not None:
        return (
            f"With equal weights, {best[0]} gets 1/{n} of the say. Over the full evaluation that mix scores "
            f"{ref['pair_fixed']:.0f} with this partner, {best[0]} alone {best[1]:.0f}, and ours {ref['pair_adaptive']:.0f}."
        )
    return so_far(meta, teams, t)


def intro_lines(meta: dict) -> List[Tuple[str, str]]:
    """The title card, as (text, style) lines."""
    n, kind = len(meta["names"]), meta["member_kind"]
    if meta["versus"] == "fixed":
        right = f"Right: the same {n} {kind} with fixed equal weights."
    elif versus_is_best_existing(meta):
        count = _reference(meta)["n_existing_agents"]
        right = f"Right: {meta['other_short']}, the existing ZSC agent that scores best with this partner (best of {count} agents from 7 methods)."
    else:
        right = f"Right: {meta['other_label']}."
    return [
        (f"Left: our agent. {n} frozen {kind}, weighted every step by the trained network.", "body"),
        (right, "body"),
        (
            f"Both teams play with {meta['partner']}, a test partner never used in training, from the same start.",
            "body",
        ),
        ("", "gap"),
        ("Input each step: our observation and the partner's last action.", "accent"),
        ("Output each step: one weight per member, then the most probable action of the weighted mix.", "accent"),
        ("", "gap"),
        (f"Real Overcooked from the ZSC-Eval benchmark, layout {meta['layout']}, one 400-step episode.", "muted"),
    ]


def context_text(meta: dict) -> Optional[str]:
    """Other returns with the same partner and seat, for the result card."""
    ref, n, kind = _reference(meta), len(meta["names"]), meta["member_kind"]
    context = []
    if meta["versus"] == "fixed":
        if "pair_best_member" in ref:
            context.append(f"{ref['pair_best_member'][0]} alone {ref['pair_best_member'][1]:.1f}")
        if "pair_learned_static" in ref:
            context.append(f"the network's average weights, held fixed, {ref['pair_learned_static']:.1f}")
        if "pair_best_baseline" in ref:
            context.append(f"best existing method ({ref['pair_best_baseline'][0]}) {ref['pair_best_baseline'][1]:.1f}")
    else:
        versus_family = ref.get("pair_versus_family", [None])
        if "pair_versus_family" in ref:
            context.append(f"{versus_family[0]}, mean of its trained agents, {versus_family[1]:.1f}")
        if "pair_best_baseline" in ref and ref["pair_best_baseline"][0] != versus_family[0]:
            context.append(
                f"best existing method on average ({ref['pair_best_baseline'][0]}) {ref['pair_best_baseline'][1]:.1f}"
            )
        if "pair_fixed" in ref:
            context.append(f"our {n} {kind} at fixed equal weights {ref['pair_fixed']:.1f}")
    return "Same partner and seat, for comparison: " + "; ".join(context) + "." if context else None


def _why_choosing(meta: dict, lock: int, name: str) -> str:
    """The network settled on the member that works best with this partner."""
    text = (
        f"Why: after {lock} step{'' if lock == 1 else 's'} the network puts most of the weight on {name}, the member that "
        f"works best with this partner. Equal weights give {name} 1/{len(meta['names'])} of the say, and the team stalls."
    )
    if "pair_learned_static" in _reference(meta):
        text += " Holding the network's average weights fixed doesn't fix it either: the choice has to be made for this partner."
    return text


def _why_blending(meta: dict, share_differing: float) -> str:
    """The weights stayed spread out, so the gain comes from the mix."""
    ref, n = _reference(meta), len(meta["names"])
    text = (
        f"Why: ours mixes {n} existing agents with spread-out weights. They mostly agree; on {100 * share_differing:.0f}% of "
        "steps the blended action differs from what the top-weighted member alone would do."
    )
    best = ref.get("pair_best_agent")
    if best and ref["pair_adaptive"] > best[1]:
        member = f", including {meta['other_short']}, one of our own members" if meta.get("versus_is_member") else ""
        text += f" With this partner the blend scores above every single existing agent{member}."
    if "pair_fixed" in ref:
        gain = ref["pair_adaptive"] - ref["pair_fixed"]
        if gain <= 0:
            text += f" Adapting the weights doesn't help with this partner (fixed equal weights: {ref['pair_fixed']:.1f}); the gain comes from blending."
        elif gain < SMALL_GAIN:
            text += f" Adapting the weights adds little here ({gain:+.0f} over fixed equal weights); most of the gain comes from blending."
        else:
            text += f" Adapting the weights adds {gain:+.0f} over fixed equal weights."
    return text


def why_text(meta: dict, teams: Teams) -> Optional[str]:
    """Why our agent scored what it did, when the recording shows it."""
    ref = _reference(meta)
    lock, k = lock_step(teams["adaptive"])
    differ, total = overrides(teams["adaptive"])
    if k is not None and "pair_best_member" in ref and ref["pair_best_member"][0] == meta["names"][k]:
        return _why_choosing(meta, lock, meta["names"][k])
    if k is None and total and ref:
        return _why_blending(meta, differ / total)
    return None


def selection_note(meta: dict) -> Optional[str]:
    """That this partner was picked because the difference is large, and what it is overall."""
    ref = _reference(meta)
    if not ref:
        return None
    if meta["versus"] == "fixed":
        gain = ref["all_adaptive"] - ref["all_fixed"]
        return f"This partner is one of those where adapting helps most. Across all test partners the gain over fixed weights is {gain:+.0f} points."
    return (
        f"This partner is one where our lead is largest. Across all {ref['n_partners']} test partners: "
        f"ours {ref['all_adaptive']:.1f}, {meta['other_short']} {ref['all_versus']:.1f}."
    )
