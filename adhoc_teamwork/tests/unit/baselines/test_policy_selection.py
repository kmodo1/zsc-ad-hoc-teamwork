"""Unit tests for baselines/policy_selection.py.

Usage:
    pytest adhoc_teamwork/tests/unit/baselines/test_policy_selection.py
"""

import numpy as np
import torch

from adhoc_teamwork.baselines.policy_selection import PolicySelectionAgent
from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder
from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting
from adhoc_teamwork.tests.helpers import ConstantPolicy

OBS = np.zeros((2, 4), dtype=np.float32)
MEMBERS = [ConstantPolicy([0.9, 0.1]), ConstantPolicy([0.3, 0.7])]


class _PerRowWeighting(ConstantWeighting):
    """Row i of the batch prefers member i."""

    def forward(self, embedding):
        return torch.tensor([[0.6, 0.4], [0.4, 0.6]])[: embedding.shape[0]]


def _agent(weighting, **kwargs):
    agent = PolicySelectionAgent(MEMBERS, TrajectoryEncoder(4, 2), weighting, **kwargs)
    agent.reset(batch_size=2)
    return agent


def _favoring(member):
    weighting = ConstantWeighting(2)
    weighting.free_logits.data[member] = 0.1  # barely ahead
    return weighting


def test_it_acts_only_with_the_top_weighted_member():
    assert np.allclose(_agent(_favoring(0)).probs_batch(OBS).numpy(), [[0.9, 0.1]] * 2)
    assert np.allclose(_agent(_favoring(1)).probs_batch(OBS).numpy(), [[0.3, 0.7]] * 2)


def test_each_episode_selects_for_itself():
    agent = _agent(_PerRowWeighting(2))
    assert np.allclose(agent.probs_batch(OBS).numpy(), [[0.9, 0.1], [0.3, 0.7]])
    assert agent.last_selected.tolist() == [0, 1]


def test_the_selection_matches_the_weights():
    agent = _agent(_favoring(1))
    agent.act_batch(OBS)
    assert (agent.last_selected == agent.last_weights.argmax(axis=1)).all()


def test_reset_clears_the_selection():
    agent = _agent(_favoring(1))
    agent.act_batch(OBS)
    agent.reset()
    assert agent.last_selected is None


def test_members_that_were_not_selected_still_advance():
    agent = _agent(_favoring(0))
    agent.act_batch(OBS)
    assert all((s == 1).all() for s in agent._sub_rnn_states)
