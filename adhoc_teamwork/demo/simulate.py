"""Plays the demo's two episodes on real Overcooked. Needs torch and ZSC-Eval.

Our agent (a population weighted by its trained network) and another team each play
with the same held-out partner, in the same seat. Every step is yielded as a frame
(see ``demo/recording.py``).

Usage:
    meta, sources = prepare(DemoConfig(partner="bias6_mid", position=1))
    for frame in sources["adaptive"]:
        ...
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Tuple

from adhoc_teamwork.demo.recording import agent_label, member_kind
from adhoc_teamwork.demo.stored_results import best_existing_agent, existing_agent_scores, stored_results

# Orientation (dx, dy) -> index, as in Overcooked's Direction.INDEX_TO_DIRECTION.
DIRECTION_INDEX = {(0, -1): 0, (0, 1): 1, (1, 0): 2, (-1, 0): 3}


class DemoError(Exception):
    """A request that cannot be played, with a message for the user."""


@dataclass
class DemoConfig:
    """Which episode to play. ``scripts/demo.py`` documents each option."""

    layout: str = "unident_s"
    population: str = "hsp-w1"
    partner: str = "bias6_mid"
    position: int = 1
    arm: str = "actor_critic-sp+biased"
    run_seed: int = 0
    ensemble: Optional[str] = None  # checkpoint path, instead of arm and run_seed
    pool_root: Optional[str] = None
    seed: int = 0
    versus: str = "fixed"  # "fixed", an existing agent, or "best"
    sampled: bool = False

    @property
    def argmax(self) -> bool:
        """Whether both teams take their most probable action."""
        return not self.sampled


def scratch_dir() -> str:
    """Where the training runs are."""
    return os.environ.get("ADHOC_SCRATCH", os.path.expanduser("~/adhoc_teamwork"))


def checkpoint_path(cfg: DemoConfig) -> str:
    """The trained network to demonstrate."""
    run = os.path.join(scratch_dir(), "runs", cfg.layout, cfg.population, cfg.arm, f"seed{cfg.run_seed}")
    return cfg.ensemble or os.path.join(run, "ensemble.pt")


def snapshot(state) -> dict:
    """Players and loose objects of an Overcooked state, as plain data."""
    players = []
    for p in state.players:
        held = p.held_object.name[0] if p.held_object is not None else ""
        players.append([p.position[0], p.position[1], DIRECTION_INDEX[tuple(p.orientation)], held])
    objects = []
    for pos, obj in state.objects.items():
        if obj.name == "soup":
            _, num_items, cook_time = obj.state
            objects.append([pos[0], pos[1], "s", int(num_items), int(cook_time)])
        else:
            objects.append([pos[0], pos[1], obj.name[0], 0, 0])
    return {"players": players, "objects": objects}


def episode(env, ego, partner, position: int, seed: int) -> Iterator[dict]:
    """Yields one frame per step: what the agents saw before step ``t`` and what
    our agent did at it. The last frame is the final state.
    """
    agents = [ego, partner] if position == 0 else [partner, ego]
    for agent in agents:
        agent.reset()
    obs = env.reset(seed=seed)
    score, prev_partner, done = 0.0, None, False
    while not done:
        frame = snapshot(env.raw_env.base_env.state)
        legal = env.legal_actions()
        actions = [agents[i].act(obs[i], available_actions=legal[i]) for i in range(2)]
        weights = getattr(ego, "last_weights", None)
        sub_probs = getattr(ego, "last_sub_probs", None)
        top_action = None
        if weights is not None and sub_probs is not None:
            top_action = int(
                sub_probs[0, int(weights.argmax())].argmax()
            )  # what the top-weighted member alone would do
        frame.update(
            score=score,
            ego_action=int(actions[position]),
            top_action=top_action,
            prev_partner_action=prev_partner,
            weights=None if weights is None else [round(float(w), 4) for w in weights],
        )
        yield frame
        result = env.step(actions)
        agents[0].observe_partner_action(actions[1])
        agents[1].observe_partner_action(actions[0])
        score += result.team_reward
        prev_partner = int(actions[1 - position])
        obs, done = result.obs, result.done
    final = snapshot(env.raw_env.base_env.state)
    final.update(score=score, ego_action=None, prev_partner_action=prev_partner, weights=None)
    yield final


def resolve_versus(cfg: DemoConfig) -> str:
    """``cfg.versus`` with "best" replaced by the agent that scored highest with this partner and seat."""
    if cfg.versus != "best":
        return cfg.versus
    best = best_existing_agent(
        existing_agent_scores(scratch_dir(), cfg.layout, cfg.argmax), (cfg.partner, cfg.position)
    )
    if best is None:
        raise DemoError("--versus best needs the stored baseline results for this layout")
    return best


def _load_one(paths: Dict[str, str], name: str, what: str, cfg: DemoConfig):
    """One named policy, or a message listing the names there are."""
    from adhoc_teamwork.population.zsceval_pool import load_pool

    if name not in paths:
        raise DemoError(f"{name!r} is not {what}; choose from:\n  " + " ".join(sorted(paths)))
    return load_pool({name: paths[name]}, cfg.layout, cfg.pool_root)[name]


def _make_other(cfg: DemoConfig, versus: str, members: list):
    """The comparison team's agent: the same members at equal weights, or an existing agent."""
    from adhoc_teamwork import experiment
    from adhoc_teamwork.baselines.static_ensemble import StaticEnsembleAgent
    from adhoc_teamwork.policies.nn_agent import NNAgent

    if versus == "fixed":
        return StaticEnsembleAgent(members, argmax_actions=cfg.argmax)
    policy = _load_one(experiment.baseline_paths(cfg.layout), versus, "an existing agent", cfg)
    return NNAgent(policy, argmax_actions=cfg.argmax)


def _average_weights(checkpoint: str) -> Optional[list]:
    """The network's weights averaged over its training partners, if they were evaluated."""
    path = os.path.join(os.path.dirname(checkpoint), "eval", "learned_static_weights.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def build_meta(cfg: DemoConfig, names: list, versus: str, env, checkpoint: str) -> dict:
    """The recording's description of the run."""
    kind = member_kind(cfg.population)
    mdp = env.raw_env.base_env.mdp
    reference = None
    if not cfg.ensemble:
        reference = stored_results(
            scratch_dir(), cfg.layout, cfg.population, cfg.arm, cfg.partner, cfg.position, cfg.argmax, versus
        )
    return {
        "layout": cfg.layout,
        "population": cfg.population,
        "partner": cfg.partner,
        "position": cfg.position,
        "seed": cfg.seed,
        "action_rule": "argmax" if cfg.argmax else "sampled",
        "checkpoint": checkpoint,
        "names": [name.replace("_w1", "") for name in names],
        "terrain": ["".join(row) for row in mdp.terrain_mtx],
        "cook_time": int(mdp.soup_cooking_time),
        "soup_size": int(mdp.num_items_for_soup),
        "horizon": int(env.horizon),
        "reference": reference,
        "average_weights": _average_weights(checkpoint),
        "member_kind": kind,
        "versus": versus,
        "other_label": f"same {len(names)} {kind}, fixed equal weights"
        if versus == "fixed"
        else f"{agent_label(versus)}, an existing ZSC agent",
        "other_short": "fixed weights" if versus == "fixed" else agent_label(versus),
        "versus_is_member": versus in names,
    }


def prepare(cfg: DemoConfig) -> Tuple[dict, Dict[str, Iterator[dict]]]:
    """Loads everything; returns the run's metadata and each team's episode."""
    import torch

    from adhoc_teamwork import experiment
    from adhoc_teamwork.ensemble.adaptive_ensemble_agent import RecordingEnsembleAgent
    from adhoc_teamwork.ensemble.checkpoint import load_ensemble_checkpoint
    from adhoc_teamwork.envs.zsceval_adapter import make_overcooked_env
    from adhoc_teamwork.policies.nn_agent import NNAgent
    from adhoc_teamwork.population.zsceval_pool import load_pool

    torch.set_num_threads(1)
    partner_paths = {}
    for group in experiment.heldout_partner_groups(cfg.population, cfg.layout).values():
        partner_paths.update(group)
    partner = _load_one(partner_paths, cfg.partner, f"a held-out partner for {cfg.population} on {cfg.layout}", cfg)

    checkpoint = checkpoint_path(cfg)
    print(
        f" Loading the {cfg.population} members, partner {cfg.partner} and the trained network {checkpoint}...",
        flush=True,
    )
    population = load_pool(
        experiment.population_paths(cfg.population, cfg.layout, cfg.pool_root), cfg.layout, cfg.pool_root
    )
    names = population.names()
    members = [population[name] for name in names]
    encoder, weighting_net, held_in = load_ensemble_checkpoint(checkpoint)
    if list(held_in) != names:
        raise DemoError(f"{checkpoint} was trained on {held_in}, not {names}")

    versus = resolve_versus(cfg)
    agents = {
        "adaptive": RecordingEnsembleAgent(members, encoder, weighting_net, argmax_actions=cfg.argmax),
        "other": _make_other(cfg, versus, members),
    }
    print(" Building the kitchens...", flush=True)
    envs = {team: make_overcooked_env(cfg.layout) for team in agents}
    meta = build_meta(cfg, names, versus, envs["adaptive"], checkpoint)
    # Both episodes start from the same seed. Their partners then draw from one
    # random stream in turn, so the two teams do not see identical partner noise.
    sources = {
        team: episode(envs[team], agent, NNAgent(partner), cfg.position, cfg.seed) for team, agent in agents.items()
    }
    return meta, sources
