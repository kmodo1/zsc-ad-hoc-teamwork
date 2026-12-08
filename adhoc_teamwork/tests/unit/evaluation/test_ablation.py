"""Unit tests for evaluation/ablation.py.

Usage:
    pytest adhoc_teamwork/tests/unit/evaluation/test_ablation.py
"""

import torch

from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder
from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting
from adhoc_teamwork.evaluation.ablation import run_ablation, summarize
from adhoc_teamwork.tests.helpers import FixedActionAgent, TargetActionEnv, one_hot_policy


def _run(**kwargs):
    """Learned weights that always pick the member taking the rewarded action 1."""
    weighting = ConstantWeighting(2)
    weighting.free_logits.data = torch.tensor([-30.0, 30.0])
    members = [one_hot_policy(0), one_hot_policy(1)]
    return run_ablation(
        TargetActionEnv(target_action=1, horizon=20),
        members,
        TrajectoryEncoder(4, 3),
        weighting,
        [FixedActionAgent(0)] * 2,
        **kwargs,
    )


def test_both_variants_play_every_partner_and_episode():
    results = _run(n_episodes_per_partner=3)
    assert {name: len(returns) for name, returns in results.items()} == {
        "adaptive_weighting": 6,
        "uniform_weighting": 6,
    }


def test_learned_weights_act_on_what_they_learned_and_uniform_ones_do_not():
    results = _run(n_episodes_per_partner=2)
    assert results["adaptive_weighting"] == [20.0] * 4
    assert all(0.0 < r < 20.0 for r in results["uniform_weighting"])


def test_summarize_averages_each_variant():
    assert summarize({"a": [1.0, 3.0], "b": [5.0]}) == {"a": 2.0, "b": 5.0}
