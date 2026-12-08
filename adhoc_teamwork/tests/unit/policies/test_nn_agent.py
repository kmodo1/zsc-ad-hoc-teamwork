"""Unit tests for policies/nn_agent.py.

Usage:
    pytest adhoc_teamwork/tests/unit/policies/test_nn_agent.py
"""

import numpy as np

from adhoc_teamwork.policies.nn_agent import NNAgent
from adhoc_teamwork.tests.helpers import OBS_DIM, ConstantPolicy

OBS = np.zeros((2, OBS_DIM), dtype=np.float32)


def _agent(**kwargs):
    agent = NNAgent(ConstantPolicy([0.2, 0.5, 0.3]), **kwargs)
    agent.reset(batch_size=2)
    return agent


def test_it_acts_with_the_policys_distribution():
    assert np.allclose(_agent().probs_batch(OBS).numpy(), [[0.2, 0.5, 0.3]] * 2)


def test_the_recurrent_state_advances_every_step():
    agent = _agent()  # ConstantPolicy's state counts its steps
    for _ in range(3):
        agent.act_batch(OBS)
    assert (agent.rnn_state == 3).all()


def test_reset_restarts_the_recurrent_state_for_the_new_batch():
    agent = _agent()
    agent.act_batch(OBS)
    agent.reset(batch_size=5)
    assert agent.rnn_state.shape == (5, 1) and (agent.rnn_state == 0).all()


def test_the_legal_action_mask_reaches_the_policy():
    mask = np.array([[True, False, True]] * 2)
    assert np.allclose(_agent().probs_batch(OBS, mask).numpy(), [[0.4, 0.0, 0.6]] * 2)


def test_argmax_actions():
    assert (_agent(argmax_actions=True).act_batch(OBS) == 1).all()
