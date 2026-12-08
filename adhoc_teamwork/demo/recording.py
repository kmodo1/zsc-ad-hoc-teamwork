"""The demo's recording format, and facts derived from one recording.

A recording is ``{"meta": {...}, "teams": {"adaptive": [frame, ...], "other": [...]}}``,
gzipped JSON. ``meta`` describes the run (layout, partner, members, terrain, the full
evaluation's returns under ``reference``). A frame is one step of one team's episode:

* ``players``: [x, y, direction, held item] per player, and ``objects``: [x, y, kind,
  number of items, cooking time];
* ``score`` so far, ``prev_partner_action``, ``ego_action``;
* ``weights``: one per member, and ``top_action``: what the top-weighted member alone
  would do. Both are None for a team without weights and in the final frame.

Everything here needs only the standard library, so a recording can be replayed on
a machine without torch or ZSC-Eval.

Usage:
    meta, teams = load_recording("demo_bias6_mid_seat1.json.gz")
    for label, ours, other in comparison_rows(meta, teams):
        print(label, ours, other)
"""

from __future__ import annotations

import gzip
import json
from typing import Dict, List, Optional, Tuple

Teams = Dict[str, List[dict]]

SOUP_POINTS = 20
# Overcooked's action indices: the four directions, then stay and interact.
ACTION_LABELS = ["up ↑", "down ↓", "right →", "left ←", "stay", "interact"]
BASELINE_NAMES = {
    "mappo": "MAPPO",
    "traj": "TrajeDi",
    "hsp": "HSP",
    "fcp": "FCP",
    "mep": "MEP",
    "cole": "COLE",
    "e3t": "E3T",
}


def upgrade(meta: dict, teams: Teams) -> None:
    """Fill in, in place, what recordings made before ``--versus`` lack. They called
    the comparison team "fixed"."""
    if "fixed" in teams:
        teams["other"] = teams.pop("fixed")
    n = len(meta["names"])
    meta.setdefault("member_kind", "specialists")
    meta.setdefault("other_label", f"same {n} {meta['member_kind']}, fixed equal weights")
    meta.setdefault("other_short", "fixed weights")
    meta.setdefault("versus", "fixed")


def load_recording(path: str) -> Tuple[dict, Teams]:
    """(meta, teams) of a saved run."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        saved = json.load(f)
    meta, teams = saved["meta"], saved["teams"]
    upgrade(meta, teams)
    return meta, teams


def save_recording(path: str, meta: dict, teams: Teams) -> None:
    """Write a run for :func:`load_recording`."""
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump({"meta": meta, "teams": teams}, f)


def agent_label(name: str) -> str:
    """fcp_s36_3 -> FCP seed 3; mappo_sp4_final -> MAPPO sp4; e3t_2 -> E3T seed 2."""
    family = BASELINE_NAMES.get(name.split("_")[0], name)
    if name.startswith("mappo_"):
        return f"{family} {name.split('_')[1]}"
    return f"{family} seed {name.rsplit('_', 1)[1]}"


def member_label(name: str) -> str:
    """traj_s36_1 -> TrajeDi 1; specialist names such as hsp98 stay as they are."""
    parts = name.split("_")
    if len(parts) == 3 and parts[1].startswith("s") and parts[0] in BASELINE_NAMES:
        return f"{BASELINE_NAMES[parts[0]]} {parts[2]}"
    return name


def member_kind(population: str) -> str:
    """What to call a population's members."""
    if population in ("hsp-w1", "hsp-w1-new"):
        return "specialists"
    if population == "s2-mix":
        return "generalists"
    return "TrajeDi agents" if population.startswith("traj") else "members"


def soups(score: float) -> str:
    """40.0 -> "2 soups"."""
    n = int(round(score / SOUP_POINTS))
    return f"{n} soup{'' if n == 1 else 's'}"


def overrides(frames: List[dict]) -> Tuple[int, int]:
    """(steps where the blended action differed from the top-weighted member's, steps recorded)."""
    known = [fr for fr in frames if fr.get("top_action") is not None]
    return sum(fr["ego_action"] != fr["top_action"] for fr in known), len(known)


def lock_step(frames: List[dict], threshold: float = 0.5, hold: int = 20) -> Tuple[Optional[int], Optional[int]]:
    """First step from which one member keeps at least ``threshold`` of the weight
    for ``hold`` steps, and that member's index; (None, None) if there is none."""
    weights = [f["weights"] for f in frames if f["weights"] is not None]
    for t in range(len(weights) - hold):
        k = max(range(len(weights[t])), key=weights[t].__getitem__)
        if all(w[k] >= threshold for w in weights[t : t + hold]):
            return t, k
    return None, None


def comparison_rows(meta: dict, teams: Teams) -> List[Tuple[str, float, float]]:
    """(label, ours, other) for the terminal summary and the video's result card."""
    rows = [("This episode", teams["adaptive"][-1]["score"], teams["other"][-1]["score"])]
    ref = meta.get("reference")
    if ref:
        other = "fixed" if meta["versus"] == "fixed" else "versus"
        if f"pair_{other}" in ref:
            rows.append(
                (f"Same partner and seat, {ref['runs']} runs x 20 episodes", ref["pair_adaptive"], ref[f"pair_{other}"])
            )
            rows.append(
                (f"All {ref['n_partners']} biased test partners, both seats", ref["all_adaptive"], ref[f"all_{other}"])
            )
    return rows
