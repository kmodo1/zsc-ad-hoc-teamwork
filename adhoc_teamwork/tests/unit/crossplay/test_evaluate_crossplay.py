"""Unit tests for crossplay/evaluate_crossplay.py.

Usage:
    pytest adhoc_teamwork/tests/unit/crossplay/test_evaluate_crossplay.py
"""

import math

import numpy as np

from adhoc_teamwork.crossplay.evaluate_crossplay import build_crossplay_matrix, self_play_vs_cross_play_gap
from adhoc_teamwork.population.policy_pool import PolicyPool
from adhoc_teamwork.tests.helpers import TargetActionEnv, one_hot_policy


def _pool(actions):
    pool = PolicyPool()
    for action in actions:
        pool.add(f"takes_{action}", one_hot_policy(action))
    return pool


def _env(**kwargs):
    return TargetActionEnv(target_action=1, horizon=3, **kwargs)


def test_each_cell_is_the_mean_return_of_its_pair():
    # Each player taking action 1 earns 1 on each of 3 steps.
    result = build_crossplay_matrix(_env, _pool([0, 1]), n_episodes=2)
    assert result["names"] == ["takes_0", "takes_1"]
    assert result["matrix"].tolist() == [[0.0, 3.0], [3.0, 6.0]]


def test_rows_play_slot_zero_and_columns_slot_one():
    result = build_crossplay_matrix(lambda: _env(rewarded_player=0), _pool([0, 1]), n_episodes=1)
    assert result["matrix"].tolist() == [[0.0, 0.0], [3.0, 3.0]]


def test_deliveries_are_reported_too():
    result = build_crossplay_matrix(_env, _pool([1]), n_episodes=2)
    assert result["delivered"].tolist() == [[6.0]]


def test_a_column_pool_makes_the_matrix_rectangular():
    result = build_crossplay_matrix(_env, _pool([0]), n_episodes=1, column_pool=_pool([0, 1, 2]))
    assert result["matrix"].shape == (1, 3)
    assert result["column_names"] == ["takes_0", "takes_1", "takes_2"]


def test_an_environment_instance_works_as_well_as_a_constructor():
    assert build_crossplay_matrix(_env(), _pool([1]), n_episodes=1)["matrix"].tolist() == [[6.0]]


def test_the_gap_compares_the_diagonal_with_the_rest():
    gap = self_play_vs_cross_play_gap({"matrix": np.array([[10.0, 2.0], [4.0, 20.0]])})
    assert gap == {"self_play_mean": 15.0, "cross_play_mean": 3.0, "gap": 12.0}


def test_one_policy_has_no_cross_play():
    gap = self_play_vs_cross_play_gap({"matrix": np.array([[10.0]])})
    assert gap["self_play_mean"] == 10.0 and math.isnan(gap["cross_play_mean"]) and math.isnan(gap["gap"])
