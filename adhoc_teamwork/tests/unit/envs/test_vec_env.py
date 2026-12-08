"""Unit tests for envs/vec_env.py.

Usage:
    pytest adhoc_teamwork/tests/unit/envs/test_vec_env.py
"""

import numpy as np

from adhoc_teamwork.envs.base import StepResult
from adhoc_teamwork.envs.vec_env import VecEnv, as_env_fn
from adhoc_teamwork.tests.helpers import NUM_ACTIONS, OBS_DIM, TargetActionEnv


class _SeedRecorder(TargetActionEnv):
    def reset(self, seed=None):
        self.seed = seed
        return super().reset()


def test_as_env_fn_keeps_constructors():
    def make():
        return TargetActionEnv()

    assert as_env_fn(make) is make


def test_as_env_fn_copies_instances():
    env = TargetActionEnv()
    make = as_env_fn(env)
    assert make() is not env and make() is not make()


def test_spaces_come_from_the_environment():
    vec_env = VecEnv(TargetActionEnv, 2)
    assert (vec_env.n, vec_env.obs_dim, vec_env.num_actions) == (2, OBS_DIM, NUM_ACTIONS)


def test_reset_stacks_observations_and_masks():
    obs, legal = VecEnv(TargetActionEnv, 3).reset()
    assert obs.shape == (3, 2, OBS_DIM)
    assert legal.shape == (3, 2, NUM_ACTIONS) and legal.dtype == bool


def test_every_copy_gets_its_own_seed():
    vec_env = VecEnv(_SeedRecorder, 3)
    vec_env.reset(seed=10)
    assert [e.seed for e in vec_env.envs] == [10, 11, 12]


def test_no_seed_means_no_seed():
    vec_env = VecEnv(_SeedRecorder, 2)
    vec_env.reset()
    assert [e.seed for e in vec_env.envs] == [None, None]


def test_each_copy_takes_its_own_actions():
    vec_env = VecEnv(TargetActionEnv, 2)
    vec_env.reset()
    step = vec_env.step(np.array([[1, 1], [0, 1]]))
    assert [e.actions_seen for e in vec_env.envs] == [[[1, 1]], [[0, 1]]]
    assert step.team_rewards.tolist() == [2.0, 1.0]
    assert step.obs.shape == (2, 2, OBS_DIM)


def test_all_copies_finish_together():
    vec_env = VecEnv(lambda: TargetActionEnv(horizon=2), 2)
    vec_env.reset()
    actions = np.zeros((2, 2), dtype=int)
    assert vec_env.step(actions).dones.tolist() == [False, False]
    assert vec_env.step(actions).dones.tolist() == [True, True]


def test_without_a_team_reward_the_first_agents_reward_is_used():
    class _NoTeamReward(TargetActionEnv):
        def step(self, actions):
            result = super().step(actions)
            return StepResult(result.obs, np.array([7.0, 9.0]), result.done, {})

    vec_env = VecEnv(_NoTeamReward, 1)
    vec_env.reset()
    assert vec_env.step(np.zeros((1, 2), dtype=int)).team_rewards.tolist() == [7.0]


def test_deliveries_are_counted_per_copy():
    vec_env = VecEnv(TargetActionEnv, 2)
    vec_env.reset()
    vec_env.step(np.array([[1, 1], [0, 0]]))
    assert vec_env.num_delivered.tolist() == [2, 0]
