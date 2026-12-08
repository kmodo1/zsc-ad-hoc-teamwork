"""Unit tests for evaluation/blending.py.

Usage:
    pytest adhoc_teamwork/tests/unit/evaluation/test_blending.py
"""

import numpy as np
import pytest
import torch

from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder
from adhoc_teamwork.ensemble.adaptive_ensemble_agent import RecordingEnsembleAgent
from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting
from adhoc_teamwork.envs.vec_env import VecEnv
from adhoc_teamwork.evaluation.blending import (
    blending_statistics,
    effective_members,
    summarize_steps,
    top_member_actions,
)
from adhoc_teamwork.tests.helpers import ConstantPolicy, FixedActionAgent, TargetActionEnv


@pytest.mark.parametrize(
    "weights, expected", [([0.25] * 4, 4.0), ([1.0, 0.0, 0.0, 0.0], 1.0), ([0.5, 0.5, 0.0, 0.0], 2.0)]
)
def test_effective_members(weights, expected):
    assert torch.allclose(effective_members(torch.tensor([weights])), torch.tensor([expected]))


def test_the_top_members_action_is_its_own_most_probable_one():
    weights = torch.tensor([[0.6, 0.4], [0.1, 0.9]])
    sub_probs = torch.tensor([[[0.2, 0.8], [1.0, 0.0]]] * 2)
    assert top_member_actions(weights, sub_probs).tolist() == [1, 0]


def test_steps_are_summarized_over_time_and_episodes():
    stats = summarize_steps(
        top_weight=[np.array([0.95, 0.4]), np.array([0.5, 0.6])],
        effective=[np.array([1.0, 3.0]), np.array([2.0, 2.0])],
        overridden=[np.array([True, False]), np.array([False, False])],
        returns=np.array([10.0, 20.0]),
    )
    assert stats["share_steps_top_weight_over_0.9"] == 0.25
    assert stats["share_steps_top_weight_under_0.5"] == 0.25
    assert stats["mean_effective_members"] == 2.0
    assert stats["share_steps_blend_overrides_top_member"] == 0.25
    assert stats["mean_return"] == 15.0


def _ego(members, weights):
    weighting = ConstantWeighting(len(members))
    weighting.free_logits.data = torch.log(torch.tensor(weights))
    return RecordingEnsembleAgent(members, TrajectoryEncoder(4, 3), weighting, argmax_actions=True)


@pytest.mark.parametrize("position", [0, 1])
def test_a_blend_that_outvotes_the_top_member_is_counted(position):
    # The top member takes action 0; the two others together make action 1 more probable.
    members = [ConstantPolicy([1.0, 0.0, 0.0]), ConstantPolicy([0.0, 1.0, 0.0]), ConstantPolicy([0.0, 1.0, 0.0])]
    vec_env = VecEnv(lambda: TargetActionEnv(target_action=1, rewarded_player=position, horizon=3), 2)
    stats = blending_statistics(vec_env, _ego(members, [0.4, 0.3, 0.3]), FixedActionAgent(0), position, seed=0)
    assert stats["share_steps_blend_overrides_top_member"] == 1.0
    assert stats["mean_return"] == 3.0 and np.isclose(stats["mean_top_weight"], 0.4)


def test_a_dominant_member_is_never_overridden():
    members = [ConstantPolicy([1.0, 0.0, 0.0]), ConstantPolicy([0.0, 1.0, 0.0])]
    vec_env = VecEnv(lambda: TargetActionEnv(horizon=3), 2)
    stats = blending_statistics(vec_env, _ego(members, [0.9, 0.1]), FixedActionAgent(0), 0, seed=0)
    assert stats["share_steps_blend_overrides_top_member"] == 0.0
