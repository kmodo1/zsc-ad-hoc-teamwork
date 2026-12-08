#!/usr/bin/env python
"""Evaluate methods against the held-out partners on real Overcooked.

Four kinds of method, split so each is only evaluated as often as needed:

  --what population   each sub-policy alone and the uniform static ensemble,
                      each sampling and with argmax actions (once per layout
                      and population). The per-partner best
                      sub-policy shows what perfect per-partner selection from
                      this population would achieve. It is a reference rather
                      than a strict bound: switching within an episode could
                      in principle exceed it.
  --what baselines    MAPPO, TrajeDi, HSP, FCP, MEP, COLE, E3T (once per layout).
  --what ensemble     the trained adaptive ensemble, the policy-selection
                      baseline, and learned_static_ensemble (once per training
                      run), each sampling and with argmax actions. The latter
                      fixes the weights at their average over the *training*
                      partners, separating the benefit of adapting to the
                      partner from the benefit of simply favoring the better
                      sub-policies. Also records how the weights evolve over an
                      episode against each partner.
  --what static       evolved_static_ensemble: fixed weights that were learned
                      directly, by scripts/evolve_static_weights.py (once per
                      training run), sampling and with argmax actions.

Baselines are evaluated on every partner group; anything built from a population
only on the groups held out from it (``experiment.heldout_partner_groups``).
Each partner's episode seeds depend only on its place in
``experiment.all_partner_groups``, so they are the same in every file.

Resumable; see evaluation/benchmark.py.

Usage:
    python -m adhoc_teamwork.scripts.benchmark_overcooked --what baselines --layout unident_s --out <dir>
    python -m adhoc_teamwork.scripts.benchmark_overcooked --what population --layout unident_s \
        --population hsp-w1 --out <dir>
    python -m adhoc_teamwork.scripts.benchmark_overcooked --what ensemble --layout unident_s \
        --population hsp-w1 --ensemble <run>/ensemble.pt --out <run>/eval
    python -m adhoc_teamwork.scripts.benchmark_overcooked --what static --layout unident_s \
        --population hsp-w1 --weights <run>/weights.json --out <run>/eval
"""

from __future__ import annotations

import argparse
import functools
import json
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from adhoc_teamwork import experiment
from adhoc_teamwork.baselines.policy_selection import PolicySelectionAgent
from adhoc_teamwork.baselines.static_ensemble import StaticEnsembleAgent, VoteEnsembleAgent
from adhoc_teamwork.ensemble.adaptive_ensemble_agent import AdaptiveEnsembleAgent
from adhoc_teamwork.ensemble.checkpoint import load_ensemble_checkpoint
from adhoc_teamwork.envs.vec_env import VecEnv
from adhoc_teamwork.envs.zsceval_adapter import make_overcooked_env
from adhoc_teamwork.evaluation.aggregate import method_family
from adhoc_teamwork.evaluation.benchmark import AgentFactories, run_benchmark
from adhoc_teamwork.evaluation.rollout import run_episodes_batched
from adhoc_teamwork.policies.nn_agent import NNAgent
from adhoc_teamwork.population.policy_pool import PolicyPool
from adhoc_teamwork.population.zsceval_pool import default_pool_root, load_pool


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line arguments (``argv`` defaults to ``sys.argv``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--what", required=True, choices=["population", "baselines", "ensemble", "static"])
    parser.add_argument("--layout", required=True)
    parser.add_argument("--population", default="traj-s10", choices=experiment.POPULATIONS)
    parser.add_argument(
        "--ensemble", default=None, help="checkpoint from train_adaptive_ensemble (for --what ensemble)"
    )
    parser.add_argument("--weights", default=None, help="weights.json from evolve_static_weights (for --what static)")
    parser.add_argument(
        "--argmax-actions",
        action="store_true",
        help="baselines take their most probable action, to compare like for like with the argmax ensemble",
    )
    parser.add_argument(
        "--baseline-families",
        nargs="+",
        default=None,
        help="evaluate only these baselines, e.g. cole_s75 e3t (default: all)",
    )
    parser.add_argument(
        "--partner-groups",
        nargs="+",
        default=None,
        help="evaluate only these partner groups, e.g. biased (default: all)",
    )
    parser.add_argument("--pool-root", default=default_pool_root())
    parser.add_argument("--n-episodes", type=int, default=20, help="episodes per (method, partner, position)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args(argv)
    if args.what == "ensemble" and not args.ensemble:
        parser.error("--what ensemble needs --ensemble")
    if args.what == "static" and not args.weights:
        parser.error("--what static needs --weights")
    return args


# --- methods: {name: function making a fresh agent} ------------------------------


def with_both_action_rules(name: str, make_agent: Callable[..., object]) -> AgentFactories:
    """``name`` sampling its actions, and ``name``_argmax taking the most probable one."""
    return {name: make_agent, f"{name}_argmax": functools.partial(make_agent, argmax_actions=True)}


def baseline_methods(pool: PolicyPool, device: torch.device, argmax_actions: bool) -> AgentFactories:
    """Every existing agent on its own."""
    return {
        name: functools.partial(NNAgent, pool[name], device, argmax_actions=argmax_actions) for name in pool.names()
    }


def population_methods(pool: PolicyPool, device: torch.device) -> AgentFactories:
    """Every member on its own, and the uniform ensembles."""
    sub_policies = [pool[name] for name in pool.names()]
    methods = {f"sub_{name}": functools.partial(NNAgent, pool[name], device) for name in pool.names()}
    methods.update(
        {
            f"subargmax_{name}": functools.partial(NNAgent, pool[name], device, argmax_actions=True)
            for name in pool.names()
        }
    )
    methods.update(
        with_both_action_rules("static_ensemble", functools.partial(StaticEnsembleAgent, sub_policies, device=device))
    )
    methods["static_ensemble_vote"] = functools.partial(VoteEnsembleAgent, sub_policies, device=device)
    return methods


def ensemble_methods(pool: PolicyPool, checkpoint: str, device: torch.device) -> AgentFactories:
    """The trained network, blending (adaptive ensemble) and selecting (policy selection)."""
    encoder, weighting_net, held_in = load_ensemble_checkpoint(checkpoint, device=device)
    assert list(held_in) == pool.names(), f"checkpoint was trained on {held_in}"
    shared = ([pool[name] for name in pool.names()], encoder, weighting_net)
    return {
        **with_both_action_rules("adaptive_ensemble", functools.partial(AdaptiveEnsembleAgent, *shared, device=device)),
        **with_both_action_rules("policy_selection", functools.partial(PolicySelectionAgent, *shared, device=device)),
    }


def static_methods(name: str, pool: PolicyPool, weights: np.ndarray, device: torch.device) -> AgentFactories:
    """The members at fixed ``weights``."""
    sub_policies = [pool[member] for member in pool.names()]
    return with_both_action_rules(
        name, functools.partial(StaticEnsembleAgent, sub_policies, weights=weights, device=device)
    )


# --- fixed weights ---------------------------------------------------------------


def load_static_weights(path: str, members: List[str]) -> np.ndarray:
    """Weights saved by ``scripts/evolve_static_weights.py``, checked against the population."""
    with open(path) as f:
        saved = json.load(f)
    if list(saved["members"]) != list(members):
        raise ValueError(f"{path} holds weights for {saved['members']}, not {members}")
    return np.array(saved["weights"], dtype=np.float32)


def mean_weights_on_training_partners(
    args: argparse.Namespace, make_adaptive: Callable, vec_env: VecEnv, device: torch.device, load: Callable
) -> np.ndarray:
    """The trained network's average weights over the partners it trained with.
    Cached, since a preempted job restarts from the top of the script.
    """
    run_dir = os.path.dirname(args.ensemble)
    cache = os.path.join(args.out, "learned_static_weights.json")
    if os.path.exists(cache):
        with open(cache) as f:
            return np.array(json.load(f), dtype=np.float32)
    with open(os.path.join(run_dir, "config.json")) as f:
        train_partners = json.load(f)["train_partners"]
    pool = load(experiment.train_partner_paths(train_partners, args.layout, args.pool_root))
    traces = []
    for name in pool.names():
        for position in (0, 1):
            pair = [make_adaptive(), NNAgent(pool[name], device)]
            if position == 1:
                pair.reverse()
            result = run_episodes_batched(vec_env, pair, seed=args.seed, ego_index=position, record_weights=True)
            traces.append(result.ego_weights.mean(axis=(0, 1)))
    weights = np.mean(traces, axis=0).astype(np.float32)
    weights = weights / weights.sum()
    with open(cache, "w") as f:
        json.dump(weights.tolist(), f)
    return weights


def save_weight_traces(
    path: str, vec_env: VecEnv, make_adaptive: Callable, partners: AgentFactories, seed: int
) -> None:
    """{partner: (T, K) weights over an episode, averaged over episodes}, as an .npz."""
    traces = {}
    for name, make_partner in partners.items():
        result = run_episodes_batched(vec_env, [make_adaptive(), make_partner()], seed=seed, record_weights=True)
        traces[name] = result.ego_weights.mean(axis=1)
    np.savez(path, **traces)


# --- partners --------------------------------------------------------------------


def select_partner_groups(args: argparse.Namespace) -> Dict[str, Dict[str, str]]:
    """{group: {partner: path}} that ``--what`` is evaluated on."""
    if args.what == "baselines":
        groups = experiment.all_partner_groups(args.layout)
    else:
        groups = experiment.heldout_partner_groups(args.population, args.layout)
    return {group: groups[group] for group in args.partner_groups} if args.partner_groups else groups


def fixed_partner_seeds(layout: str, partners: List[str], seed: int) -> Dict[str, int]:
    """Episode seeds that depend only on a partner's place among all partners."""
    order = [name for group in experiment.all_partner_groups(layout).values() for name in group]
    return {name: seed + 1000 * order.index(name) for name in partners}


def main(argv: Optional[List[str]] = None) -> None:
    """Evaluate one kind of method and append its results to ``--out``/results.jsonl."""
    args = parse_args(argv)
    device = torch.device(args.device)
    load = functools.partial(load_pool, layout=args.layout, pool_root=args.pool_root, device=device)

    partner_groups = select_partner_groups(args)
    partner_pool = load({name: path for group in partner_groups.values() for name, path in group.items()})
    partners = {name: functools.partial(NNAgent, partner_pool[name], device) for name in partner_pool.names()}
    vec_env = VecEnv(lambda: make_overcooked_env(args.layout), args.n_episodes)
    os.makedirs(args.out, exist_ok=True)

    if args.what == "baselines":
        paths = experiment.baseline_paths(args.layout)
        if args.baseline_families:
            paths = {name: path for name, path in paths.items() if method_family(name) in args.baseline_families}
        methods = baseline_methods(load(paths), device, args.argmax_actions)
    else:
        population = load(experiment.population_paths(args.population, args.layout, args.pool_root))
        if args.what == "population":
            methods = population_methods(population, device)
        elif args.what == "static":
            weights = load_static_weights(args.weights, population.names())
            print(f"[benchmark] evolved static weights: {np.round(weights, 3).tolist()}", flush=True)
            methods = static_methods("evolved_static_ensemble", population, weights, device)
        else:
            methods = ensemble_methods(population, args.ensemble, device)
            weights = mean_weights_on_training_partners(args, methods["adaptive_ensemble"], vec_env, device, load)
            print(f"[benchmark] learned static weights: {np.round(weights, 3).tolist()}", flush=True)
            methods.update(static_methods("learned_static_ensemble", population, weights, device))

    with open(os.path.join(args.out, "partner_groups.json"), "w") as f:
        json.dump({group: sorted(paths) for group, paths in partner_groups.items()}, f, indent=2)
    partner_seeds = fixed_partner_seeds(args.layout, list(partners), args.seed)
    run_benchmark(
        vec_env, methods, partners, os.path.join(args.out, "results.jsonl"), seed=args.seed, partner_seeds=partner_seeds
    )
    if args.what == "ensemble":
        save_weight_traces(
            os.path.join(args.out, "weight_traces.npz"), vec_env, methods["adaptive_ensemble"], partners, args.seed
        )


if __name__ == "__main__":
    main()
