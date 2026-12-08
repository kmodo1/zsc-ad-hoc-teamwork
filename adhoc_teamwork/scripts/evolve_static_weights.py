#!/usr/bin/env python
"""Learn one fixed set of ensemble weights with CMA-ES (the learned-static baseline).

The weights are found by direct search for the highest mean return over the same
training partners the adaptive ensemble trains with, and never change afterwards.
See ``training/evolve_static_weights.py`` for the method.

Writes to --out:
    config.json    the arguments
    state.json     every generation's scores; a restarted run resumes from it
    weights.json   the result: {"members": [...], "weights": [...], "action_rule": ...}

Usage (gridworld, population from scripts/train_population.py):
    python -m adhoc_teamwork.scripts.evolve_static_weights \
        --population adhoc_teamwork/results/population --out results/static \
        --n-generations 20 --episodes-per-candidate 8 --partners-per-generation 4

Usage (real Overcooked, population named in experiment.py; see slurm/):
    python -m adhoc_teamwork.scripts.evolve_static_weights --env overcooked --layout unident_s \
        --population hsp-w1 --train-partners sp+biased --action-rule argmax --device cuda --out <dir>

Evaluate the result with ``scripts/benchmark_overcooked.py --what static``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import List, Optional

import numpy as np
import torch

from adhoc_teamwork.training.evolve_static_weights import ACTION_RULES, EvolutionConfig, evolve_static_weights
from adhoc_teamwork.training.setup import make_gridworld_setup, make_overcooked_setup

_DEFAULTS = EvolutionConfig()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line arguments (``argv`` defaults to ``sys.argv``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", choices=["gridworld", "overcooked"], default="gridworld")
    parser.add_argument("--layout", default="unident_s", help="Overcooked layout (--env overcooked)")
    parser.add_argument("--pool-root", default=None, help="ZSC-Eval policy pool (--env overcooked)")
    parser.add_argument("--train-partners", default="sp", help="partner set from experiment.py (--env overcooked)")
    parser.add_argument("--population", required=True, help="directory (gridworld) or population name (overcooked)")
    parser.add_argument(
        "--action-rule",
        choices=ACTION_RULES,
        default=_DEFAULTS.action_rule,
        help="how the ensemble acts while being scored",
    )
    parser.add_argument("--horizon", type=int, default=None, help="default: 150 on gridworld, 400 on overcooked")
    parser.add_argument("--n-generations", type=int, default=_DEFAULTS.n_generations)
    parser.add_argument("--candidates", type=int, default=_DEFAULTS.candidates, help="weight vectors per generation")
    parser.add_argument("--episodes-per-candidate", type=int, default=_DEFAULTS.episodes_per_candidate)
    parser.add_argument("--partners-per-generation", type=int, default=_DEFAULTS.partners_per_generation)
    parser.add_argument(
        "--sigma0", type=float, default=_DEFAULTS.sigma0, help="initial standard deviation of the weight logits"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Run the search and write its results to ``--out``."""
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device(args.device)
    if args.env == "overcooked":
        setup = make_overcooked_setup(
            args.layout, args.population, args.train_partners, args.pool_root, args.horizon, device
        )
    else:
        setup = make_gridworld_setup(args.population, args.horizon)
    members = setup.pool.names()
    cfg = EvolutionConfig(
        n_generations=args.n_generations,
        candidates=args.candidates,
        episodes_per_candidate=args.episodes_per_candidate,
        partners_per_generation=args.partners_per_generation,
        sigma0=args.sigma0,
        action_rule=args.action_rule,
    )

    t0 = time.time()
    weights, history = evolve_static_weights(
        setup.env_fn,
        [setup.pool[name] for name in members],
        setup.sample_partner,
        cfg,
        seed=args.seed,
        device=device,
        state_path=os.path.join(args.out, "state.json"),
        verbose=not args.quiet,
    )
    with open(os.path.join(args.out, "weights.json"), "w") as f:
        json.dump(
            {
                "members": members,
                "weights": weights.tolist(),
                "action_rule": args.action_rule,
                "generations": len(history),
            },
            f,
            indent=2,
        )
    print(f"Evolved weights in {time.time() - t0:.0f}s: {dict(zip(members, np.round(weights, 3).tolist()))}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
