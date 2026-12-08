"""Unit tests for policies/agent_api.py.

Usage:
    pytest adhoc_teamwork/tests/unit/policies/test_agent_api.py
"""

import numpy as np
import pytest
import torch

from adhoc_teamwork.policies.agent_api import Agent, TorchPolicyAgent

OBS = np.zeros(4, dtype=np.float32)


class _EchoAgent(Agent):
    """Stateless: its action is the first observation entry. Records the masks it gets."""

    def __init__(self):
        self.masks = []

    def act(self, obs, deterministic=False, available_actions=None):
        self.masks.append(available_actions)
        return int(obs[0])


class _FixedProbsAgent(TorchPolicyAgent):
    """Always the same distribution; records the tensors it was called with."""

    def __init__(self, probs, **kwargs):
        super().__init__(**kwargs)
        self.probs = torch.tensor(probs)

    def _forward_probs(self, obs_t, available_t):
        self.seen = (obs_t, available_t)
        return self.probs.expand(obs_t.shape[0], -1)


@pytest.mark.parametrize("method, args", [("reset", ()), ("act", (OBS,)), ("action_probs", (OBS,))])
def test_the_base_agent_must_be_subclassed(method, args):
    with pytest.raises(NotImplementedError):
        getattr(Agent(), method)(*args)


def test_default_act_batch_calls_act_once_per_row():
    actions = _EchoAgent().act_batch(np.array([[2.0], [0.0], [1.0]]))
    assert actions.tolist() == [2, 0, 1]


def test_default_act_batch_passes_each_row_its_own_mask():
    agent = _EchoAgent()
    masks = np.array([[True, False], [False, True]])
    agent.act_batch(np.zeros((2, 1)), available_actions=masks)
    assert [m.tolist() for m in agent.masks] == masks.tolist()


def test_observing_the_partner_is_optional():
    assert _EchoAgent().observe_partner_action(3) is None


def test_probs_batch_converts_observations_and_masks_to_tensors():
    agent = _FixedProbsAgent([0.5, 0.5])
    agent.probs_batch(np.zeros((3, 4)), np.ones((3, 2), dtype=int))
    obs_t, mask_t = agent.seen
    assert obs_t.dtype == torch.float32 and obs_t.shape == (3, 4)
    assert mask_t.dtype == torch.bool and mask_t.shape == (3, 2)


def test_probs_batch_without_a_mask_passes_none():
    agent = _FixedProbsAgent([0.5, 0.5])
    agent.probs_batch(np.zeros((1, 4)))
    assert agent.seen[1] is None


def test_actions_are_sampled_from_the_distribution():
    torch.manual_seed(0)
    actions = _FixedProbsAgent([0.25, 0.75]).act_batch(np.zeros((4000, 4)))
    assert abs(actions.mean() - 0.75) < 0.03


def test_deterministic_takes_the_most_probable_action():
    actions = _FixedProbsAgent([0.2, 0.5, 0.3]).act_batch(np.zeros((5, 4)), deterministic=True)
    assert (actions == 1).all()


def test_argmax_actions_makes_every_action_deterministic():
    actions = _FixedProbsAgent([0.2, 0.5, 0.3], argmax_actions=True).act_batch(np.zeros((5, 4)))
    assert (actions == 1).all()


def test_act_is_the_single_episode_case():
    agent = _FixedProbsAgent([0.0, 1.0])
    action = agent.act(OBS, available_actions=np.array([True, True]))
    assert action == 1 and isinstance(action, int)
    assert agent.seen[0].shape == (1, 4) and agent.seen[1].shape == (1, 2)


def test_action_probs_returns_one_row():
    probs = _FixedProbsAgent([0.25, 0.75]).action_probs(OBS)
    assert probs.shape == (2,) and np.allclose(probs, [0.25, 0.75])
