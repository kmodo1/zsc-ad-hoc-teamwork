#!/usr/bin/env python
"""Split each population's gain on the held-out biased partners into steps:
single member -> uniform ensemble -> argmax actions -> weights from the current
state (no memory) -> memory of the partner's trajectory.

Reads, for each <results>/<layout>/<population>/:
  population_steps.json  ensembling and argmax, from analyze_overcooked
  summary.json           the two weighting steps, from analyze_overcooked

The steps depend on their order, because argmax and weighting overlap, so the
weighting steps are shown for both sampled and argmax actions.

Layouts without trained ensembles only appear in the tables that need none.

Usage:
    python -m adhoc_teamwork.scripts.gain_breakdown [--results adhoc_teamwork/results/overcooked]
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

LAYOUTS = ("unident_s", "random0_medium", "random0", "random1", "random3", "small_corridor")
# The training partners the main results (docs/RESULTS.md) use for each population.
POPULATION_ARMS = {
    "traj-full10": "actor_critic-sp",
    "s2-mix": "actor_critic-sp+biased",
    "hsp-w1": "actor_critic-sp+biased",
}


@dataclass
class Row:
    """One layout and population's analysis."""

    layout: str
    population: str
    arm: str
    summary: dict  # summary.json
    data: dict  # population_steps.json


def weighting_steps(summary: dict, arm: str, method: str) -> Dict[str, Optional[dict]]:
    """Uniform -> memoryless -> complete encoder, for one action rule. Without a
    memoryless run, only the total of the two can be reported."""
    uniform = "static_ensemble_argmax" if method.endswith("_argmax") else "static_ensemble"
    memoryless = f"{arm}-memoryless/{method}"
    all_weights = summary["comparisons"][f"{arm}/{method}"].get(uniform)
    if memoryless not in summary["comparisons"]:
        return {"state_weights": None, "memory": None, "all_weights": all_weights}
    return {
        "state_weights": summary["comparisons"][memoryless].get(uniform),
        "memory": summary["ablations"].get(memoryless),
        "all_weights": all_weights,
    }


def fmt(step: Optional[dict]) -> str:
    """A difference with its interval."""
    if step is None:
        return "not run"
    return f"{step['mean_difference']:+.1f} [{step['ci95_low']:+.1f}, {step['ci95_high']:+.1f}]"


def load_rows(results_dir: str) -> List[Row]:
    """Every layout and population that has been analyzed."""
    rows = []
    for layout in LAYOUTS:
        for population, arm in POPULATION_ARMS.items():
            directory = os.path.join(results_dir, layout, population)
            steps_path = os.path.join(directory, "population_steps.json")
            if not os.path.exists(steps_path):
                continue
            with open(os.path.join(directory, "summary.json")) as f:
                summary = json.load(f)
            with open(steps_path) as f:
                data = json.load(f)
            rows.append(Row(layout, population, arm, summary, data))
    return rows


def row_label(row: Row) -> str:
    """The first two cells of a row."""
    return f"| `{row.layout}` | `{row.population}` | "


def ensembling_table(rows: List[Row]) -> List[str]:
    """What ensembling and argmax contribute; needs no trained network."""
    lines = [
        "| Layout | Population | Ensembling, sampled | Argmax on the ensemble | Argmax on one member | Difference |\n|---|---|---:|---:|---:|---:|"
    ]
    for row in rows:
        keys = ("ensembling_sampled", "argmax_on_ensemble", "argmax_on_single", "argmax_interaction")
        lines.append(row_label(row) + " | ".join(fmt(row.data["steps"].get(k)) for k in keys) + " |")
    return lines


def weighting_table(rows: List[Row]) -> List[str]:
    """What state-based weights and memory contribute, for both action rules."""
    lines = ["\n| Layout | Population | Actions | State-based weights | Memory | Both |\n|---|---|---|---:|---:|---:|"]
    for row in rows:
        if f"{row.arm}/adaptive_ensemble" not in row.summary["comparisons"]:
            continue
        for label, method in (("Sampled", "adaptive_ensemble"), ("Argmax", "adaptive_ensemble_argmax")):
            w = weighting_steps(row.summary, row.arm, method)
            lines.append(
                row_label(row) + f"{label} | {fmt(w['state_weights'])} | {fmt(w['memory'])} | {fmt(w['all_weights'])} |"
            )
    return lines


def vote_table(rows: List[Row]) -> List[str]:
    """Majority vote against the mean's most probable action."""
    lines = ["\n| Layout | Population | Mean argmax | Vote | Vote minus mean argmax |\n|---|---|---:|---:|---:|"]
    for row in rows:
        means = row.data["means"]
        if "static_ensemble_vote" in means:
            difference = fmt(row.data["steps"].get("vote_vs_mean_argmax"))
            lines.append(
                row_label(row)
                + f"{means['static_ensemble_argmax']:.1f} | {means['static_ensemble_vote']:.1f} | {difference} |"
            )
    return lines


def baseline_cells(data: dict, ensemble: str) -> List[str]:
    """The uniform ensemble's mean, the best baseline, and their difference."""
    comparisons = data.get("vs_baselines", {}).get(ensemble, {})
    if not comparisons:
        return ["-", "not run", "-"]
    best = max(comparisons, key=lambda f: data["baseline_means"][f])
    return [f"{data['means'][ensemble]:.1f}", f"{best} ({data['baseline_means'][best]:.1f})", fmt(comparisons[best])]


def baseline_table(rows: List[Row]) -> List[str]:
    """The uniform ensemble against the best baseline, like for like."""
    lines = [
        "\n| Layout | Population | Uniform, argmax | Best baseline, argmax | Difference | Uniform, sampled "
        "| Best baseline, sampled | Difference |\n|---|---|---:|---|---:|---:|---|---:|"
    ]
    for row in rows:
        cells = baseline_cells(row.data, "static_ensemble_argmax") + baseline_cells(row.data, "static_ensemble")
        lines.append(row_label(row) + " | ".join(cells) + " |")
    return lines


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line arguments (``argv`` defaults to ``sys.argv``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="adhoc_teamwork/results/overcooked")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Print the four tables."""
    rows = load_rows(parse_args(argv).results)
    for table in (ensembling_table, weighting_table, vote_table, baseline_table):
        print("\n".join(table(rows)))


if __name__ == "__main__":
    main()
