#!/usr/bin/env python
"""Train the partner trajectory encoder + adaptive weighting network on top
of a subset ("held-in") of the trained population (Section 7 deliverables:
"a partner trajectory encoder" and "an adaptive ensemble weighting model").

Usage (gridworld, population from scripts/train_population.py):
    python -m adhoc_teamwork.scripts.train_adaptive_ensemble \
        --population results/population --held-in policy_0 policy_1 \
        --out results/ensemble --n-iterations 150

Usage (real Overcooked, population named in experiment.py; see slurm/):
    python -m adhoc_teamwork.scripts.train_adaptive_ensemble --env overcooked --layout unident_s \
        --population traj-s10 --train-partners sp --out <dir> --n-iterations 1000 \
        --episodes-per-iteration 64 --partners-per-iteration 8 --advantage actor_critic
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import List, Optional

import torch

from adhoc_teamwork.training.action_rules import ACTION_RULES
from adhoc_teamwork.training.setup import (
    GRIDWORLD_HORIZON,
    OVERCOOKED_HORIZON,
    make_gridworld_setup,
    make_overcooked_setup,
)
from adhoc_teamwork.training.train_adaptive_ensemble import (
    EnsembleTrainConfig,
    EnsembleTrainStats,
    train_adaptive_ensemble,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line arguments (``argv`` defaults to ``sys.argv``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", choices=["gridworld", "overcooked"], default="gridworld")
    parser.add_argument("--layout", type=str, default="unident_s", help="Overcooked layout (--env overcooked)")
    parser.add_argument("--pool-root", type=str, default=None, help="ZSC-Eval policy pool (--env overcooked)")
    parser.add_argument(
        "--train-partners", type=str, default="sp", help="partner set from experiment.py (--env overcooked)"
    )
    parser.add_argument(
        "--population",
        type=str,
        default="results/population",
        help="directory (gridworld) or population name (overcooked)",
    )
    parser.add_argument(
        "--held-in", type=str, nargs="+", default=None, help="policy names to use as sub-policies (default: all)"
    )
    parser.add_argument("--out", type=str, default="results/ensemble")
    parser.add_argument("--horizon", type=int, default=None, help="default: 150 on gridworld, 400 on overcooked")
    parser.add_argument("--n-iterations", type=int, default=150)
    parser.add_argument("--episodes-per-iteration", type=int, default=4)
    parser.add_argument("--partners-per-iteration", type=int, default=None, help="default: a new partner per episode")
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--encoder-hidden", type=int, default=32)
    parser.add_argument("--weighting-hidden", type=int, default=32)
    parser.add_argument(
        "--encoder-ablation",
        choices=["none", "no_partner_action", "memoryless", "static"],
        default="none",
        help="no_partner_action: hide the partner's actions from the encoder. memoryless: also remove its memory, so weights depend only on the current state. "
        "static: replace the weighting network by one learned constant vector, so weights depend on nothing (the encoder then only informs the critic).",
    )
    parser.add_argument("--advantage", choices=["reinforce", "actor_critic"], default="reinforce")
    parser.add_argument(
        "--action-rule",
        choices=ACTION_RULES,
        default="sample",
        help="how the ensemble acts while training, matching an evaluation method: sample (adaptive_ensemble), argmax "
        "(adaptive_ensemble_argmax), select (policy_selection), select_argmax (policy_selection_argmax) or anneal (sample "
        "from the mixture at a temperature annealed towards argmax; evaluated as adaptive_ensemble_argmax)",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-entropy-coef", type=float, default=0.01)
    parser.add_argument(
        "--temperature-start",
        type=float,
        default=1.0,
        help="anneal rule: actions are sampled from softmax(log(mixture) / T); T at the first iteration",
    )
    parser.add_argument(
        "--temperature-end",
        type=float,
        default=0.3,
        help="anneal rule: T at the end of the anneal. Below 1 trains towards the argmax rule",
    )
    parser.add_argument(
        "--temperature-anneal-fraction",
        type=float,
        default=1.0,
        help="anneal rule: fraction of the iterations over which T moves linearly from start to end",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="start from the networks of another run's train_state.pt (same population and sizes)",
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def encoder_options(ablation: str) -> dict:
    """The encoder's flags for ``--encoder-ablation``. "static" replaces the weighting
    network instead, so the encoder (which still informs the critic) is complete."""
    return {"use_partner_actions": ablation in ("none", "static"), "use_memory": ablation != "memoryless"}


def train_config(args: argparse.Namespace, reward_scale: float) -> EnsembleTrainConfig:
    """Optimization settings from the command line."""
    return EnsembleTrainConfig(
        lr=args.lr,
        weight_entropy_coef=args.weight_entropy_coef,
        advantage=args.advantage,
        reward_scale=reward_scale,
        action_rule=args.action_rule,
        temperature_start=args.temperature_start,
        temperature_end=args.temperature_end,
        temperature_anneal_fraction=args.temperature_anneal_fraction,
    )


def save_run(
    args: argparse.Namespace,
    encoder,
    weighting_net,
    held_in: List[str],
    encoder_kwargs: dict,
    stats: EnsembleTrainStats,
) -> None:
    """Write the checkpoint (read by ``ensemble/checkpoint.py``) and training curves."""
    torch.save(
        {
            "encoder_state_dict": encoder.state_dict(),
            "weighting_state_dict": weighting_net.state_dict(),
            "held_in": held_in,
            "action_rule": args.action_rule,
            "embed_dim": args.embed_dim,
            "encoder_hidden": encoder.hidden_size,
            **encoder_kwargs,
            "weighting_hidden": args.weighting_hidden,
            "static_weights": args.encoder_ablation == "static",
            "obs_dim": encoder.obs_dim,
            "num_actions": encoder.num_actions,
        },
        f"{args.out}/ensemble.pt",
    )
    with open(f"{args.out}/train_returns.txt", "w") as f:
        f.write("\n".join(str(r) for r in stats.returns))
    with open(f"{args.out}/train_stats.json", "w") as f:
        json.dump(vars(stats), f)


def main(argv: Optional[List[str]] = None) -> None:
    """Train, then save the checkpoint and training statistics to ``--out``."""
    args = parse_args(argv)

    device = torch.device(args.device)
    random.seed(args.seed)
    args.horizon = args.horizon or (OVERCOOKED_HORIZON if args.env == "overcooked" else GRIDWORLD_HORIZON)
    if args.env == "overcooked":
        setup = make_overcooked_setup(
            args.layout, args.population, args.train_partners, args.pool_root, args.horizon, device
        )
    else:
        setup = make_gridworld_setup(args.population, args.horizon)
    pool = setup.pool
    partner_rng = random.Random(args.seed)

    held_in = args.held_in or pool.names()
    sub_policies = [pool[name] for name in held_in]

    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/config.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    encoder_kwargs = encoder_options(args.encoder_ablation)
    t0 = time.time()
    encoder, weighting_net, stats = train_adaptive_ensemble(
        setup.env_fn,
        sub_policies,
        lambda: setup.sample_partner(partner_rng),
        embed_dim=args.embed_dim,
        encoder_hidden=args.encoder_hidden,
        weighting_hidden=args.weighting_hidden,
        n_iterations=args.n_iterations,
        episodes_per_iteration=args.episodes_per_iteration,
        partners_per_iteration=args.partners_per_iteration,
        cfg=train_config(args, setup.reward_scale),
        device=device,
        seed=args.seed,
        verbose=not args.quiet,
        log_every=max(1, args.n_iterations // 100),
        checkpoint_path=f"{args.out}/train_state.pt",
        encoder_kwargs=encoder_kwargs,
        init_from=args.init_from,
        static_weights=args.encoder_ablation == "static",
    )
    save_run(args, encoder, weighting_net, held_in, encoder_kwargs, stats)
    print(f"Trained adaptive ensemble on sub-policies {held_in} in {time.time() - t0:.1f}s")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
