"""Unit tests for baselines/self_play.py.

Usage:
    pytest adhoc_teamwork/tests/unit/baselines/test_self_play.py
"""

import numpy as np

from adhoc_teamwork.baselines.self_play import self_play_baseline_agent
from adhoc_teamwork.policies.nn_agent import NNAgent
from adhoc_teamwork.tests.helpers import ConstantPolicy


def test_the_baseline_is_one_policy_acting_alone():
    policy = ConstantPolicy([0.2, 0.8])
    agent = self_play_baseline_agent(policy)
    agent.reset()
    assert isinstance(agent, NNAgent) and agent.policy is policy
    assert np.allclose(agent.action_probs(np.zeros(4, dtype=np.float32)), [0.2, 0.8])
