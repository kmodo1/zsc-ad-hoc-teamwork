"""Looks up the full evaluation's returns, to put next to one demo episode.

Reads the result files of ``scripts/benchmark_overcooked.py`` under
``<scratch>/runs/<layout>/``, if they are on this machine. Only biased partners are
read. Standard library only.

Usage:
    reference = stored_results(scratch, "unident_s", "hsp-w1", "actor_critic-sp+biased",
                               partner="bias6_mid", position=1, argmax=True)
    reference["pair_adaptive"]  # mean return with that partner and seat
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional, Tuple

from adhoc_teamwork.demo.recording import BASELINE_NAMES, agent_label

Cell = Tuple[str, int]  # (partner, position)
Cells = Dict[Cell, float]  # mean return of each


def mean(values) -> float:
    """Mean of a non-empty list."""
    return sum(values) / len(values)


def read_cells(path: str) -> Dict[str, Cells]:
    """{method: {(partner, position): mean return}}, biased partners only; {} without the file."""
    scores: Dict[str, Cells] = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r["partner"].startswith("bias"):
                    scores.setdefault(r["method"], {})[(r["partner"], r["position"])] = mean(r["returns"])
    return scores


def existing_agent_scores(scratch: str, layout: str, argmax: bool) -> Dict[str, Cells]:
    """:func:`read_cells` for every existing agent (the baselines)."""
    folder = "baselines_argmax" if argmax else "baselines"
    return read_cells(os.path.join(scratch, "runs", layout, folder, "results.jsonl"))


def best_existing_agent(existing: Dict[str, Cells], cell: Cell) -> Optional[str]:
    """The existing agent that scored highest with this partner and seat."""
    in_cell = {name: scores[cell] for name, scores in existing.items() if cell in scores}
    return max(in_cell, key=in_cell.get) if in_cell else None


def _family(name: str) -> str:
    """fcp_s36_3 -> fcp_s36: all training seeds of one method."""
    return name.rsplit("_", 1)[0]


def _best_member(population: Dict[str, Cells], cell: Cell, argmax: bool) -> Optional[list]:
    """[name, return] of the member that does best on its own with this partner and seat."""
    prefix = "subargmax_" if argmax else "sub_"
    members = {
        method[len(prefix) :]: cells[cell]
        for method, cells in population.items()
        if method.startswith(prefix) and cell in cells
    }
    if not members:
        return None
    best = max(members, key=members.get)
    return [best.replace("_w1", ""), members[best]]


def _best_family(existing: Dict[str, Cells], cell: Cell) -> Optional[list]:
    """[method, return] of the existing method that does best, averaged over its seeds."""
    families: Dict[str, List[float]] = {}
    for name, cells in existing.items():
        if cell in cells:
            families.setdefault(_family(name), []).append(cells[cell])
    if not families:
        return None
    best = max(families, key=lambda name: mean(families[name]))
    return [BASELINE_NAMES.get(best.split("_")[0], best), mean(families[best])]


def _versus_results(existing: Dict[str, Cells], versus: str, cell: Cell) -> dict:
    """The comparison agent's results, its method's, and the best existing agent's."""
    family = [cells[cell] for name, cells in existing.items() if _family(name) == _family(versus) and cell in cells]
    in_cell = [name for name, cells in existing.items() if cell in cells]
    best = best_existing_agent(existing, cell)
    return {
        "pair_versus": existing[versus][cell],
        "all_versus": mean(list(existing[versus].values())),
        "pair_versus_family": [BASELINE_NAMES.get(versus.split("_")[0], versus), mean(family)],
        "pair_best_agent": [agent_label(best), existing[best][cell]],
        "n_existing_agents": len(in_cell),
    }


def stored_results(
    scratch: str,
    layout: str,
    population: str,
    arm: str,
    partner: str,
    position: int,
    argmax: bool,
    versus: str = "fixed",
) -> Optional[dict]:
    """Means from the full evaluation, or None if its files are not on this machine.

    Keys starting with ``pair_`` are for this partner and seat, ``all_`` for all biased
    partners in both seats (the all-partner means are the ones in docs/RESULTS.md).
    """
    root = os.path.join(scratch, "runs", layout, population)
    fixed_path = os.path.join(root, "population_eval", "results.jsonl")
    adaptive_paths = sorted(glob.glob(os.path.join(root, arm, "seed*", "eval", "results.jsonl")))
    if not os.path.exists(fixed_path) or not adaptive_paths:
        return None
    suffix = "_argmax" if argmax else ""
    cell = (partner, position)

    population_cells = read_cells(fixed_path)
    runs = [read_cells(path) for path in adaptive_paths]
    fixed = population_cells.get("static_ensemble" + suffix, {})
    adaptive = [run.get("adaptive_ensemble" + suffix, {}) for run in runs]
    # The network's weights averaged over its training partners, then held fixed.
    averaged = [run.get("learned_static_ensemble" + suffix, {}) for run in runs]
    if cell not in fixed or any(cell not in run for run in adaptive):
        return None

    reference = {
        "runs": len(adaptive),
        "n_partners": len({p.split("_")[0] for p, _ in fixed}),
        "pair_fixed": fixed[cell],
        "pair_adaptive": mean([run[cell] for run in adaptive]),
        "all_fixed": mean(list(fixed.values())),
        "all_adaptive": mean([v for run in adaptive for v in run.values()]),
    }
    if all(cell in run for run in averaged):
        reference["pair_learned_static"] = mean([run[cell] for run in averaged])
        reference["all_learned_static"] = mean([v for run in averaged for v in run.values()])

    # Context for the same partner and seat, with the same action rule.
    existing = existing_agent_scores(scratch, layout, argmax)
    for key, value in (
        ("pair_best_member", _best_member(population_cells, cell, argmax)),
        ("pair_best_baseline", _best_family(existing, cell)),
    ):
        if value is not None:
            reference[key] = value
    if versus != "fixed" and cell in existing.get(versus, {}):
        reference.update(_versus_results(existing, versus, cell))
    return reference
