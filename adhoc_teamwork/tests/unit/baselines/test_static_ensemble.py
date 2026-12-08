"""Unit tests for baselines/static_ensemble.py.

Usage:
    pytest adhoc_teamwork/tests/unit/baselines/test_static_ensemble.py
"""

import numpy as np
import pytest

from adhoc_teamwork.baselines.static_ensemble import StaticEnsembleAgent, VoteEnsembleAgent
from adhoc_teamwork.tests.helpers import ConstantPolicy, one_hot_policy

OBS = np.zeros((2, 4), dtype=np.float32)


def _probs(agent, available=None):
    agent.reset(batch_size=2)
    return agent.probs_batch(OBS, available).numpy()


# --- StaticEnsembleAgent ---------------------------------------------------------


def test_weights_are_uniform_by_default():
    agent = StaticEnsembleAgent([one_hot_policy(a) for a in range(3)])
    assert np.allclose(agent.weights, 1 / 3)
    assert np.allclose(_probs(agent), 1 / 3)


def test_given_weights_are_used_in_every_episode():
    agent = StaticEnsembleAgent([one_hot_policy(a) for a in range(3)], weights=np.array([0.5, 0.3, 0.2]))
    assert np.allclose(_probs(agent), [[0.5, 0.3, 0.2]] * 2)


def test_each_episode_can_have_its_own_weights():
    weights = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    agent = StaticEnsembleAgent([one_hot_policy(a) for a in range(3)], weights=weights)
    assert np.allclose(_probs(agent), weights)


def test_weights_never_change_with_what_the_partner_does():
    agent = StaticEnsembleAgent([one_hot_policy(a) for a in range(3)], weights=np.array([0.5, 0.3, 0.2]))
    agent.reset(batch_size=2)
    for action in range(3):
        agent.observe_partner_action(np.array([action, action]))
        assert np.allclose(agent.probs_batch(OBS).numpy(), [[0.5, 0.3, 0.2]] * 2)


def test_members_recurrent_states_advance():
    members = [one_hot_policy(0), one_hot_policy(1)]
    agent = StaticEnsembleAgent(members)
    agent.reset(batch_size=2)
    agent.act_batch(OBS)
    agent.act_batch(OBS)
    assert all((s == 2).all() for s in agent._sub_rnn_states)


def test_argmax_takes_the_mixtures_top_action():
    agent = StaticEnsembleAgent(
        [one_hot_policy(a) for a in range(3)], weights=np.array([0.2, 0.5, 0.3]), argmax_actions=True
    )
    agent.reset(batch_size=2)
    assert (agent.act_batch(OBS) == 1).all()


def test_the_number_of_weights_must_match():
    with pytest.raises(AssertionError):
        StaticEnsembleAgent([one_hot_policy(0)], weights=np.array([0.5, 0.5]))


# --- VoteEnsembleAgent -----------------------------------------------------------


def _vote(member_probs, available=None):
    agent = VoteEnsembleAgent([ConstantPolicy(p) for p in member_probs])
    agent.reset(1)
    return int(agent.act_batch(OBS[:1], available_actions=available)[0])


def test_vote_ignores_confidence_where_the_averaged_argmax_does_not():
    # Two members mildly prefer action 0; one is very sure of action 1.
    members = [[0.4, 0.3, 0.3], [0.4, 0.3, 0.3], [0.0, 1.0, 0.0]]
    assert _vote(members) == 0
    averaged = StaticEnsembleAgent([ConstantPolicy(p) for p in members], argmax_actions=True)
    averaged.reset(1)
    assert int(averaged.act_batch(OBS[:1])[0]) == 1


def test_one_vote_more_outweighs_any_confidence():
    hesitant, certain = [0.34, 0.33, 0.33], [0.0, 1.0, 0.0]
    assert _vote([hesitant] * 3 + [certain] * 2) == 0


def test_vote_breaks_ties_by_mean_probability():
    assert _vote([[0.9, 0.1], [0.4, 0.6]]) == 0
    assert _vote([[0.6, 0.4], [0.1, 0.9]]) == 1


def test_vote_never_picks_an_illegal_action():
    # Unmasked, action 0 would win. Masked, its two voters move to action 1.
    members = [[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]]
    assert _vote(members) == 0
    assert _vote(members, available=np.array([[False, True, True]])) == 1
