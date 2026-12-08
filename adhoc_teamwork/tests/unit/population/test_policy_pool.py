"""Unit tests for population/policy_pool.py.

Usage:
    pytest adhoc_teamwork/tests/unit/population/test_policy_pool.py
"""

import pytest
import torch

from adhoc_teamwork.policies.networks import ActorCritic
from adhoc_teamwork.population.policy_pool import PolicyPool, train_population
from adhoc_teamwork.tests.helpers import TargetActionEnv
from adhoc_teamwork.training.ppo_trainer import PPOConfig


def _pool(*names):
    pool = PolicyPool()
    for name in names:
        pool.add(name, ActorCritic(4, 3, hidden_size=8))
    return pool


def test_names_keep_the_order_policies_were_added_in():
    assert _pool("b", "a").names() == ["b", "a"]
    assert len(_pool("b", "a")) == 2


def test_policies_are_found_by_name():
    pool = PolicyPool()
    policy = ActorCritic(4, 3)
    pool.add("p", policy)
    assert pool["p"] is policy
    with pytest.raises(KeyError):
        pool["q"]


def test_adding_a_name_again_replaces_it():
    pool, policy = _pool("p"), ActorCritic(4, 3)
    pool.add("p", policy)
    assert len(pool) == 1 and pool["p"] is policy


def test_pools_do_not_share_their_policies():
    _pool("p")
    assert len(PolicyPool()) == 0


def test_saving_and_loading_restores_every_policy(tmp_path):
    pool = _pool("a", "b")
    pool.save(str(tmp_path))
    loaded = PolicyPool.load(str(tmp_path))
    assert loaded.names() == ["a", "b"]
    for name in pool.names():
        assert all(torch.equal(x, y) for x, y in zip(pool[name].parameters(), loaded[name].parameters()))


def test_loading_ignores_other_files(tmp_path):
    _pool("a").save(str(tmp_path))
    (tmp_path / "notes.txt").write_text("not a policy")
    assert PolicyPool.load(str(tmp_path)).names() == ["a"]


def test_a_trained_population_has_different_members():
    cfg = PPOConfig(hidden_size=8, n_epochs=1)
    pool = train_population(TargetActionEnv(horizon=3), n_policies=2, n_iterations=1, episodes_per_iteration=1, cfg=cfg)
    assert pool.names() == ["policy_0", "policy_1"]
    a, b = pool["policy_0"], pool["policy_1"]
    assert not all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
