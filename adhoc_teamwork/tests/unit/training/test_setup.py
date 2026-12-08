"""Unit tests for training/setup.py.

Usage:
    pytest adhoc_teamwork/tests/unit/training/test_setup.py
"""

import random

import pytest

from adhoc_teamwork.envs.gridworld_overcooked import OvercookedGridworld
from adhoc_teamwork.policies.biased_agent import ScriptedBiasedAgent
from adhoc_teamwork.policies.networks import ActorCritic
from adhoc_teamwork.population.policy_pool import PolicyPool
from adhoc_teamwork.training.setup import (
    GRIDWORLD_HORIZON,
    OVERCOOKED_HORIZON,
    TRAIN_PARTNER_ROLES,
    make_gridworld_setup,
    make_overcooked_setup,
)


@pytest.fixture
def population_dir(tmp_path):
    pool = PolicyPool()
    for name in ("policy_0", "policy_1"):
        pool.add(name, ActorCritic(24, 6, hidden_size=8))
    pool.save(str(tmp_path))
    return str(tmp_path)


def test_gridworld_environment_and_population(population_dir):
    setup = make_gridworld_setup(population_dir)
    env = setup.env_fn()
    assert isinstance(env, OvercookedGridworld) and env.horizon == GRIDWORLD_HORIZON
    assert setup.pool.names() == ["policy_0", "policy_1"]
    assert setup.reward_scale == 1.0


def test_the_horizon_can_be_overridden(population_dir):
    assert make_gridworld_setup(population_dir, horizon=7).env_fn().horizon == 7


def test_every_environment_is_a_new_one(population_dir):
    setup = make_gridworld_setup(population_dir)
    assert setup.env_fn() is not setup.env_fn()


def test_gridworld_partners_are_the_scripted_training_roles(population_dir):
    sample, rng = make_gridworld_setup(population_dir).sample_partner, random.Random(0)
    partners = [sample(rng) for _ in range(100)]
    assert all(isinstance(p, ScriptedBiasedAgent) for p in partners)
    assert {(p.role, p.noise) for p in partners} == set(TRAIN_PARTNER_ROLES)


def test_overcooked_setup_loads_the_named_population_and_partners(monkeypatch):
    pytest.importorskip("zsceval")
    from adhoc_teamwork import experiment
    from adhoc_teamwork.population import zsceval_pool

    loaded = []

    def fake_load(paths, layout, pool_root=None, device=None):
        loaded.append(list(paths))
        pool = PolicyPool()
        for name in paths:
            pool.add(name, f"policy {name}")
        return pool

    monkeypatch.setattr(zsceval_pool, "load_pool", fake_load)
    setup = make_overcooked_setup("unident_s", population="s2-mix", train_partners="sp")
    assert loaded == [
        list(experiment.population_paths("s2-mix", "unident_s")),
        list(experiment.train_partner_paths("sp", "unident_s")),
    ]
    partner = setup.sample_partner(random.Random(0))
    assert partner.policy in {f"policy {name}" for name in loaded[1]}
    assert setup.reward_scale == 20.0
    assert setup.env_fn().horizon == OVERCOOKED_HORIZON
