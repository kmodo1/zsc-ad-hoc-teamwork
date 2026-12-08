#!/usr/bin/env python
"""Measure how concentrated a trained ensemble's weights are, and how often
blending changes the action (see ``evaluation/blending.py``).

Plays argmax episodes of each training run with every biased test partner in both
seats, and appends one line per (run, partner, seat) to ``--out``, so it resumes
after preemption. Prints a summary at the end.

Usage (real Overcooked, CPU is enough):
    python -m adhoc_teamwork.scripts.blending_stats --layout unident_s --population hsp-w1 \
        --out $ADHOC_SCRATCH/runs/unident_s/hsp-w1/actor_critic-sp+biased/blending.jsonl
"""

from __future__ import annotations

import argparse
import functools
import json
import os
from typing import List, Optional, Set, Tuple

import numpy as np
import torch

from adhoc_teamwork import experiment
from adhoc_teamwork.ensemble.adaptive_ensemble_agent import RecordingEnsembleAgent
from adhoc_teamwork.ensemble.checkpoint import load_ensemble_checkpoint
from adhoc_teamwork.envs.vec_env import VecEnv
from adhoc_teamwork.envs.zsceval_adapter import make_overcooked_env
from adhoc_teamwork.evaluation.blending import blending_statistics
from adhoc_teamwork.policies.nn_agent import NNAgent
from adhoc_teamwork.population.zsceval_pool import benchmark_partner_paths, default_pool_root, load_pool

CELL_KEYS = ("run", "partner", "position")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line arguments (``argv`` defaults to ``sys.argv``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", required=True)
    parser.add_argument("--population", required=True)
    parser.add_argument("--arm", default="actor_critic-sp+biased", help="training run folder")
    parser.add_argument("--run-seeds", type=int, nargs="+", default=[0, 1, 2], help="which of the arm's training runs")
    parser.add_argument("--partners", nargs="+", default=None, help="default: every biased test partner")
    parser.add_argument("--episodes", type=int, default=4, help="per (run, partner, seat)")
    parser.add_argument("--pool-root", default=default_pool_root())
    parser.add_argument("--out", required=True, help=".jsonl, appended to")
    return parser.parse_args(argv)


def read_rows(path: str) -> List[dict]:
    """Rows already measured, [] if there are none."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def finished_cells(path: str) -> Set[Tuple[int, str, int]]:
    """(run, partner, position) of every row already measured."""
    return {tuple(row[key] for key in CELL_KEYS) for row in read_rows(path)}


def mean_statistics(rows: List[dict]) -> dict:
    """Mean of every statistic over runs, partners and seats."""
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0] if key not in CELL_KEYS}


def main(argv: Optional[List[str]] = None) -> None:
    """Measure every cell that is not in ``--out`` yet, then summarize."""
    args = parse_args(argv)
    torch.set_num_threads(1)
    device = torch.device("cpu")
    load = functools.partial(load_pool, layout=args.layout, pool_root=args.pool_root, device=device)
    population = load(experiment.population_paths(args.population, args.layout, args.pool_root))
    members = [population[name] for name in population.names()]
    partner_paths = benchmark_partner_paths(args.layout)
    if args.partners:
        partner_paths = {name: partner_paths[name] for name in args.partners}
    partners = load(partner_paths)
    done = finished_cells(args.out)
    scratch = os.environ.get("ADHOC_SCRATCH", os.path.expanduser("~/adhoc_teamwork"))
    vec_env = VecEnv(lambda: make_overcooked_env(args.layout), args.episodes)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    for run in args.run_seeds:
        checkpoint = os.path.join(scratch, "runs", args.layout, args.population, args.arm, f"seed{run}", "ensemble.pt")
        encoder, weighting_net, held_in = load_ensemble_checkpoint(checkpoint, device=device)
        assert list(held_in) == population.names(), f"{checkpoint} was trained on {held_in}"
        for name in partners.names():
            for position in (0, 1):
                if (run, name, position) in done:
                    continue
                ego = RecordingEnsembleAgent(members, encoder, weighting_net, device=device, argmax_actions=True)
                stats = blending_statistics(
                    vec_env, ego, NNAgent(partners[name], device), position, seed=1000 * run + 7
                )
                with open(args.out, "a") as f:
                    f.write(json.dumps({"run": run, "partner": name, "position": position, **stats}) + "\n")
                print(run, name, position, {k: round(v, 3) for k, v in stats.items()}, flush=True)

    print("\nmean over runs, partners and seats:")
    for key, value in mean_statistics(read_rows(args.out)).items():
        print(f"  {key:40} {value:.3f}")


if __name__ == "__main__":
    main()
