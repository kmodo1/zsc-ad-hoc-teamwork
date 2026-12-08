"""Unit tests for envs/base.py.

Usage:
    pytest adhoc_teamwork/tests/unit/envs/test_base.py
"""

import numpy as np
import pytest

from adhoc_teamwork.envs.base import StepResult, TwoAgentEnv
from adhoc_teamwork.tests.helpers import TargetActionEnv


def test_environments_must_implement_reset_and_step():
    with pytest.raises(NotImplementedError):
        TwoAgentEnv().reset()
    with pytest.raises(NotImplementedError):
        TwoAgentEnv().step([0, 0])


def test_all_actions_are_legal_by_default():
    legal = TargetActionEnv().legal_actions()
    assert legal.shape == (2, 3) and legal.dtype == bool and legal.all()


def test_the_team_reward_is_optional():
    result = StepResult(obs=np.zeros((2, 4)), rewards=np.zeros(2), done=False, info={})
    assert result.team_reward is None
