#!/usr/bin/env python
"""Summarize a real-Overcooked experiment directory into tables and plots.

Reads what ``slurm/submit_overcooked.sh`` produced (see ``evaluation/analysis.py``
for the layout), prints markdown tables, and writes to --out:

    summary.json               every mean and paired comparison
    population_steps.json      what ensembling and argmax contribute on their own
    method_comparison_biased.png, weight_traces_<arm>.png

Safe to run while jobs are still going: unfinished methods are left out.

Usage:
    python -m adhoc_teamwork.scripts.analyze_overcooked --root $ADHOC_SCRATCH/runs \
        --layout unident_s --population hsp-w1
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import List, Optional

import numpy as np

from adhoc_teamwork.evaluation.analysis import (
    PRIMARY_GROUP,
    Experiment,
    build_population_steps,
    build_summary,
    load_experiment,
    rounded,
)
from adhoc_teamwork.evaluation.plotting import plot_family_comparison, plot_weight_trace_grid


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line arguments (``argv`` defaults to ``sys.argv``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="experiment directory, holding <layout>/<population>/...")
    parser.add_argument("--layout", required=True)
    parser.add_argument("--population", default="traj-s10")
    parser.add_argument("--out", default=None, help="default: <root>/<layout>/<population>/analysis")
    return parser.parse_args(argv)


def _difference_cells(c: dict) -> str:
    """The last columns of a comparison row."""
    interval = f"[{c['ci95_low']:+.1f}, {c['ci95_high']:+.1f}]"
    return f"{c['mean_difference']:+.1f} | {interval} | {c['partners_better']}/{c['n_partners']} |"


def markdown_report(summary: dict) -> str:
    """Mean returns by partner group, then the primary group's comparisons and ablations."""
    lines = []
    for group, rows in summary["groups"].items():
        n_partners = len(summary["partner_groups"][group])
        lines += [f"\n## {summary['layout']} / {summary['population']} / partners: {group} ({n_partners})\n"]
        lines += ["| method | mean return | std across seeds | seeds |\n|---|---:|---:|---:|"]
        for family, row in rows.items():
            lines.append(f"| {family} | {row['mean']:.1f} | {row['std_across_seeds']:.1f} | {row['n_seeds']} |")
    interval = "95% bootstrap CI over distinct partner agents"
    if summary["comparisons"]:
        lines.append(f"\n## Differences on biased partners (ours - reference, {interval})\n")
        lines.append("| ours | reference | difference | 95% CI | partners better |\n|---|---|---:|---|---:|")
        for family, comparisons in summary["comparisons"].items():
            lines += [f"| {family} | {ref} | {_difference_cells(c)}" for ref, c in comparisons.items()]
    if summary["ablations"]:
        lines.append(f"\n## Ablations on biased partners (complete encoder - ablated, {interval})\n")
        lines.append("| ablated run | difference | 95% CI | partners better |\n|---|---:|---|---:|")
        lines += [f"| {family} | {_difference_cells(c)}" for family, c in summary["ablations"].items()]
    return "\n".join(lines)


def make_plots(experiment: Experiment, summary: dict, out: str) -> None:
    """Returns by method, and each arm's weights over an episode with each partner."""
    plot_family_comparison(
        summary["groups"][PRIMARY_GROUP],
        os.path.join(out, "method_comparison_biased.png"),
        title=f"{experiment.layout}: mean return with held-out biased partners",
    )
    members = [m[len("sub_") :] for m in experiment.population_table if m.startswith("sub_")]
    for arm in experiment.arms:
        traces = sorted(glob.glob(os.path.join(experiment.directory, arm, "seed*", "eval", "weight_traces.npz")))
        if traces:
            data = np.load(traces[0])
            plot_weight_trace_grid(
                {k: data[k] for k in experiment.partner_groups[PRIMARY_GROUP] if k in data.files},
                members,
                os.path.join(out, f"weight_traces_{arm.replace('/', '_')}.png"),
                title=f"{arm}: ensemble weights over an episode",
            )


def main(argv: Optional[List[str]] = None) -> None:
    """Analyze one layout and population."""
    args = parse_args(argv)
    experiment = load_experiment(args.root, args.layout, args.population)
    summary = build_summary(experiment)
    out = args.out or os.path.join(experiment.directory, "analysis")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(rounded(summary), f, indent=1)
    with open(os.path.join(out, "population_steps.json"), "w") as f:
        json.dump(build_population_steps(experiment, summary), f, indent=2)
    print(markdown_report(summary))
    make_plots(experiment, summary, out)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
