"""Assembles what a training run needs: environment, population and partners.

The training scripts (``scripts/train_adaptive_ensemble.py`` and
``scripts/evolve_static_weights.py``) learn different things in the same setting.
Building that setting in one place keeps them comparable: same population, same
training partners, sampled the same way.

Usage:
    from adhoc_teamwork.training.setup import make_gridworld_setup, make_overcooked_setup

    setup = make_overcooked_setup("unident_s", population="hsp-w1", train_partners="sp+biased")
    sub_policies = [setup.pool[name] for name in setup.pool.names()]
    partner = setup.sample_partner(random.Random(0))
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from adhoc_teamwork.envs.base import TwoAgentEnv
from adhoc_teamwork.envs.gridworld_overcooked import OvercookedGridworld
from adhoc_teamwork.policies.agent_api import Agent
from adhoc_teamwork.policies.biased_agent import ScriptedBiasedAgent
from adhoc_teamwork.policies.nn_agent import NNAgent
from adhoc_teamwork.population.policy_pool import PolicyPool
from adhoc_teamwork.training.partner_sampling import make_partner_sampler

GRIDWORLD_HORIZON = 150
OVERCOOKED_HORIZON = 400

# The gridworld's *training* partners (moderately noisy scripted roles) are
# deliberately narrower than what it is evaluated against (scripts/evaluate.py),
# so the final numbers measure generalization to unseen partners rather than
# memorization of the training distribution.
TRAIN_PARTNER_ROLES = [("onion_runner", 0.0), ("onion_runner", 0.1), ("pot_tender", 0.0), ("pot_tender", 0.1)]


@dataclass
class TrainingSetup:
    """Everything a training run needs to know about its setting."""

    env_fn: Callable[[], TwoAgentEnv]
    pool: PolicyPool  # the frozen sub-policies, by name
    sample_partner: Callable[[random.Random], Agent]
    reward_scale: float  # what one delivered soup is worth, to make losses unit-free


def make_gridworld_setup(population_dir: str, horizon: Optional[int] = None) -> TrainingSetup:
    """The small gridworld, with a population saved by ``scripts/train_population.py``."""
    horizon = horizon or GRIDWORLD_HORIZON

    def sample_partner(rng: random.Random) -> Agent:
        role, noise = rng.choice(TRAIN_PARTNER_ROLES)
        return ScriptedBiasedAgent(role, noise=noise)

    return TrainingSetup(
        lambda: OvercookedGridworld(horizon=horizon), PolicyPool.load(population_dir), sample_partner, reward_scale=1.0
    )


def make_overcooked_setup(
    layout: str,
    population: str,
    train_partners: str,
    pool_root: Optional[str] = None,
    horizon: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
) -> TrainingSetup:
    """Real Overcooked, with a population and partner set named in ``experiment.py``."""
    # Imported here so that the gridworld needs neither ZSC-Eval nor a policy pool.
    from adhoc_teamwork import experiment
    from adhoc_teamwork.envs.zsceval_adapter import SOUP_DELIVERY_REWARD, make_overcooked_env
    from adhoc_teamwork.population.zsceval_pool import load_pool

    horizon = horizon or OVERCOOKED_HORIZON
    pool = load_pool(experiment.population_paths(population, layout, pool_root), layout, pool_root, device)
    partner_pool = load_pool(
        experiment.train_partner_paths(train_partners, layout, pool_root), layout, pool_root, device
    )
    agents_by_generator = {
        generator: [NNAgent(partner_pool[name], device) for name in paths]
        for generator, paths in experiment.train_partner_groups(train_partners, layout, pool_root).items()
    }
    sample_partner = make_partner_sampler(
        agents_by_generator, balanced=experiment.balanced_over_generators(train_partners)
    )
    return TrainingSetup(
        lambda: make_overcooked_env(layout, horizon=horizon), pool, sample_partner, reward_scale=SOUP_DELIVERY_REWARD
    )
