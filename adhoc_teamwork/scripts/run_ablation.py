#!/usr/bin/env python
"""Ablation: learned (adaptive) weighting vs. uniform weighting over the
same sub-policy ensemble.

Usage:
    python -m adhoc_teamwork.scripts.run_ablation \
        --population results/population --ensemble results/ensemble/ensemble.pt \
        --out results/ablation
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List, Optional

from adhoc_teamwork.ensemble.checkpoint import load_ensemble_checkpoint
from adhoc_teamwork.envs.gridworld_overcooked import OvercookedGridworld
from adhoc_teamwork.evaluation.ablation import run_ablation, summarize
from adhoc_teamwork.evaluation.plotting import plot_method_comparison
from adhoc_teamwork.evaluation.run_evaluation import held_out_partners
from adhoc_teamwork.population.policy_pool import PolicyPool


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line arguments (``argv`` defaults to ``sys.argv``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--population", type=str, default="results/population")
    parser.add_argument("--ensemble", type=str, default="results/ensemble/ensemble.pt")
    parser.add_argument("--out", type=str, default="results/ablation")
    parser.add_argument("--horizon", type=int, default=150)
    parser.add_argument("--n-episodes-per-partner", type=int, default=5)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Run the ablation and write results and a plot to ``--out``."""
    args = parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    pool = PolicyPool.load(args.population)
    encoder, weighting_net, held_in = load_ensemble_checkpoint(args.ensemble)
    sub_policies = [pool[name] for name in held_in]

    env = OvercookedGridworld(horizon=args.horizon)
    results = run_ablation(
        env,
        sub_policies,
        encoder,
        weighting_net,
        held_out_partners(),
        n_episodes_per_partner=args.n_episodes_per_partner,
    )
    summary = summarize(results)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    plot_method_comparison(results, os.path.join(args.out, "ablation.png"), title="Adaptive vs. uniform weighting")

    print(json.dumps(summary, indent=2))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
