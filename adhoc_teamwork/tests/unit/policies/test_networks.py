"""Unit tests for policies/networks.py (Section 6: "policies outputting valid actions").

Usage:
    pytest adhoc_teamwork/tests/unit/policies/test_networks.py
"""

import pytest
import torch

from adhoc_teamwork.policies.networks import ActorCritic

OBS_DIM, NUM_ACTIONS, HIDDEN = 24, 6, 16


@pytest.fixture
def net():
    torch.manual_seed(0)
    return ActorCritic(OBS_DIM, NUM_ACTIONS, hidden_size=HIDDEN)


def test_initial_state_is_zero(net):
    assert torch.equal(net.initial_state(3), torch.zeros(3, HIDDEN))


def test_forward_shapes(net):
    logits, value, state = net.forward(torch.randn(5, OBS_DIM), net.initial_state(5))
    assert logits.shape == (5, NUM_ACTIONS)
    assert value.shape == (5,)
    assert state.shape == (5, HIDDEN)


def test_the_output_depends_on_the_recurrent_state(net):
    obs = torch.randn(1, OBS_DIM)
    fresh, _, _ = net.forward(obs, net.initial_state(1))
    later, _, _ = net.forward(obs, torch.randn(1, HIDDEN))
    assert not torch.allclose(fresh, later)


def test_action_probs_are_a_distribution(net):
    probs, _ = net.action_probs(torch.randn(3, OBS_DIM), net.initial_state(3))
    assert probs.shape == (3, NUM_ACTIONS)
    assert (probs >= 0).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)


def test_action_probs_give_illegal_actions_no_probability(net):
    mask = torch.tensor([[True, False, True, False, False, True]])
    probs, _ = net.action_probs(torch.randn(1, OBS_DIM), net.initial_state(1), mask)
    assert (probs[~mask] < 1e-6).all()
    assert torch.allclose(probs.sum(), torch.tensor(1.0))


def test_act_returns_valid_actions_and_log_probs(net):
    action, log_prob, value, state = net.act(torch.randn(4, OBS_DIM), net.initial_state(4))
    assert action.shape == log_prob.shape == value.shape == (4,)
    assert ((action >= 0) & (action < NUM_ACTIONS)).all()
    assert (log_prob <= 0).all()
    assert state.shape == (4, HIDDEN)


def test_act_deterministic_is_argmax(net):
    obs, state = torch.randn(2, OBS_DIM), net.initial_state(2)
    logits, _, _ = net.forward(obs, state)
    action, _, _, _ = net.act(obs, state, deterministic=True)
    assert torch.equal(action, torch.argmax(logits, dim=-1))


def test_evaluate_actions_matches_action_probs(net):
    obs, state, actions = torch.randn(3, OBS_DIM), net.initial_state(3), torch.tensor([0, 1, 2])
    log_prob, entropy, _, _ = net.evaluate_actions(obs, state, actions)
    probs, _ = net.action_probs(obs, state)
    assert torch.allclose(log_prob.exp(), probs[torch.arange(3), actions], atol=1e-5)
    assert torch.allclose(entropy, -(probs * probs.log()).sum(-1), atol=1e-5)
