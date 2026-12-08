"""Unit tests for evaluation/run_evaluation.py.

Usage:
    pytest adhoc_teamwork/tests/unit/evaluation/test_run_evaluation.py
"""

import torch

from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder
from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting
from adhoc_teamwork.evaluation.run_evaluation import (
    HELD_OUT_PARTNER_SPECS,
    evaluate_methods_against_partners,
    held_out_partners,
    summarize,
)
from adhoc_teamwork.tests.helpers import FixedActionAgent, TargetActionEnv, one_hot_policy
from adhoc_teamwork.training.setup import TRAIN_PARTNER_ROLES


def test_held_out_partners_were_not_trained_with():
    assert not set(HELD_OUT_PARTNER_SPECS) & set(TRAIN_PARTNER_ROLES)
    assert [(p.role, p.noise) for p in held_out_partners()] == HELD_OUT_PARTNER_SPECS


def _evaluate():
    weighting = ConstantWeighting(2)
    weighting.free_logits.data = torch.tensor([-30.0, 30.0])  # the member taking the rewarded action 1
    members = [one_hot_policy(0), one_hot_policy(1)]
    return evaluate_methods_against_partners(
        TargetActionEnv(target_action=1, horizon=20),
        members,
        TrajectoryEncoder(4, 3),
        weighting,
        [FixedActionAgent(0)] * 2,
        self_play_policy=members[0],
        n_episodes_per_partner=3,
    )


def test_every_method_plays_every_partner_and_episode():
    results = _evaluate()
    assert set(results) == {"self_play", "static_ensemble", "policy_selection", "adaptive_ensemble"}
    assert all(len(returns) == 6 for returns in results.values())


def test_each_method_acts_as_itself():
    results = _evaluate()
    assert results["self_play"] == [0.0] * 6, "that policy never takes the rewarded action"
    assert results["adaptive_ensemble"] == results["policy_selection"] == [20.0] * 6
    assert all(0.0 < r < 20.0 for r in results["static_ensemble"])


def test_summarize_reports_mean_spread_and_count():
    assert summarize({"m": [1.0, 3.0]}) == {"m": {"mean": 2.0, "std": 1.0, "n": 2}}
