"""Unit tests for ensemble/adaptive_ensemble_agent.py.

Usage:
    pytest adhoc_teamwork/tests/unit/ensemble/test_adaptive_ensemble_agent.py
"""

import numpy as np
import pytest
import torch

from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder
from adhoc_teamwork.ensemble.adaptive_ensemble_agent import (
    AdaptiveEnsembleAgent,
    RecordingEnsembleAgent,
    mix,
    sub_policy_probs,
)
from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting, WeightingNetwork
from adhoc_teamwork.policies.networks import ActorCritic
from adhoc_teamwork.tests.helpers import ConstantPolicy

OBS_DIM, NUM_ACTIONS, K = 24, 6, 3


@pytest.fixture
def parts():
    """(sub-policies, encoder, weighting network) with random parameters."""
    torch.manual_seed(0)
    subs = [ActorCritic(OBS_DIM, NUM_ACTIONS, hidden_size=8) for _ in range(K)]
    return subs, TrajectoryEncoder(OBS_DIM, NUM_ACTIONS, hidden_size=16, embed_dim=8), WeightingNetwork(8, K)


def _obs(batch=None):
    shape = (OBS_DIM,) if batch is None else (batch, OBS_DIM)
    return np.random.default_rng(0).normal(size=shape).astype(np.float32)


# --- mix and sub_policy_probs ----------------------------------------------------


def test_mix_is_the_weighted_average():
    weights = torch.tensor([[0.75, 0.25]])
    sub_probs = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    assert torch.allclose(mix(weights, sub_probs), torch.tensor([[0.75, 0.25]]))


def test_mix_renormalizes():
    combined = mix(torch.tensor([[0.5, 0.3]]), torch.tensor([[[0.5, 0.5], [0.5, 0.5]]]))
    assert torch.allclose(combined, torch.tensor([[0.5, 0.5]]))


def test_each_row_uses_its_own_weights():
    sub_probs = torch.eye(2).unsqueeze(0).expand(2, -1, -1)
    assert torch.allclose(mix(torch.eye(2), sub_probs), torch.eye(2))


def test_every_sub_policy_advances_every_step():
    policies = [ConstantPolicy([0.5, 0.5]), ConstantPolicy([1.0, 0.0])]
    states = [p.initial_state(2) for p in policies]
    for _ in range(3):
        probs = sub_policy_probs(policies, states, torch.zeros(2, 4), None)
    assert probs.shape == (2, 2, 2)
    assert all((s == 3).all() for s in states)


# --- AdaptiveEnsembleAgent -------------------------------------------------------


def test_the_action_distribution_is_valid(parts):
    agent = AdaptiveEnsembleAgent(*parts)
    agent.reset()
    probs = agent.action_probs(_obs())
    assert probs.shape == (NUM_ACTIONS,) and np.isclose(probs.sum(), 1.0, atol=1e-5)


def test_it_acts_with_the_mixture_at_its_current_weights():
    members = [ConstantPolicy([1.0, 0.0]), ConstantPolicy([0.0, 1.0])]
    weighting = ConstantWeighting(2)
    weighting.free_logits.data = torch.log(torch.tensor([0.8, 0.2]))
    agent = AdaptiveEnsembleAgent(members, TrajectoryEncoder(4, 2), weighting)
    agent.reset()
    assert np.allclose(agent.action_probs(np.zeros(4, dtype=np.float32)), [0.8, 0.2])


def test_weights_are_exposed_for_one_episode_and_for_a_batch(parts):
    agent = AdaptiveEnsembleAgent(*parts)
    agent.reset()
    agent.act(_obs())
    assert agent.last_weights.shape == (K,) and np.isclose(agent.last_weights.sum(), 1.0, atol=1e-5)
    agent.reset(batch_size=4)
    agent.act_batch(_obs(4))
    assert agent.last_weights.shape == (4, K)


def test_weights_change_with_the_partners_actions(parts):
    agent = AdaptiveEnsembleAgent(*parts)
    weights = []
    for partner_action in (0, 5):
        agent.reset()
        agent.act(_obs())
        agent.observe_partner_action(partner_action)
        agent.act(_obs())
        weights.append(agent.last_weights)
    assert not np.allclose(*weights)


def test_reset_forgets_the_partner(parts):
    agent = AdaptiveEnsembleAgent(*parts)
    agent.reset()
    first = agent.action_probs(_obs())
    agent.observe_partner_action(3)
    agent.action_probs(_obs())
    agent.reset()
    assert agent.last_weights is None
    assert np.allclose(agent.action_probs(_obs()), first)


def test_argmax_actions_takes_the_most_probable_action(parts):
    probe, agent = AdaptiveEnsembleAgent(*parts), AdaptiveEnsembleAgent(*parts, argmax_actions=True)
    probe.reset()
    agent.reset()
    assert agent.act(_obs()) == int(np.argmax(probe.action_probs(_obs())))


def test_batched_and_single_episode_inference_agree(parts):
    rng = np.random.default_rng(1)
    obs_seq = rng.normal(size=(5, 3, OBS_DIM)).astype(np.float32)  # (T, B, obs_dim)
    actions = rng.integers(0, NUM_ACTIONS, size=(5, 3))
    batched, singles = AdaptiveEnsembleAgent(*parts), [AdaptiveEnsembleAgent(*parts) for _ in range(3)]
    batched.reset(batch_size=3)
    for agent in singles:
        agent.reset()
    for t in range(5):
        batch_probs = batched.probs_batch(obs_seq[t]).numpy()
        batched.observe_partner_action(actions[t])
        for b, agent in enumerate(singles):
            assert np.allclose(batch_probs[b], agent.action_probs(obs_seq[t, b]), atol=1e-5)
            agent.observe_partner_action(int(actions[t, b]))


def test_the_weighting_network_must_fit_the_population(parts):
    subs, encoder, weighting = parts
    with pytest.raises(AssertionError):
        AdaptiveEnsembleAgent(subs[:2], encoder, weighting)


# --- RecordingEnsembleAgent ------------------------------------------------------


def test_recording_does_not_change_the_agent(parts):
    plain, recording = AdaptiveEnsembleAgent(*parts), RecordingEnsembleAgent(*parts)
    plain.reset(batch_size=2)
    recording.reset(batch_size=2)
    assert np.allclose(plain.probs_batch(_obs(2)), recording.probs_batch(_obs(2)))


def test_recording_keeps_the_weights_and_every_members_distribution(parts):
    agent = RecordingEnsembleAgent(*parts)
    agent.reset(batch_size=2)
    probs = agent.probs_batch(_obs(2))
    assert agent.last_weights_t.shape == (2, K) and agent.last_sub_probs.shape == (2, K, NUM_ACTIONS)
    assert torch.allclose(mix(agent.last_weights_t, agent.last_sub_probs), probs)
