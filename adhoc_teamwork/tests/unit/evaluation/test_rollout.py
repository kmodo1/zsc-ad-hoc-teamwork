"""Unit tests for evaluation/rollout.py.

Usage:
    pytest adhoc_teamwork/tests/unit/evaluation/test_rollout.py
"""

import numpy as np
import pytest

from adhoc_teamwork.envs.vec_env import VecEnv
from adhoc_teamwork.evaluation.rollout import evaluate_pair, run_episode, run_episodes_batched, run_mixed_episodes
from adhoc_teamwork.tests.helpers import FixedActionAgent, TargetActionEnv
from adhoc_teamwork.training.partner_sampling import assign_partners


class _WeightedAgent(FixedActionAgent):
    """Pretends to be an ensemble with fixed weights."""

    def act(self, *args, **kwargs):
        self.last_weights = np.array([0.25, 0.75])
        return super().act(*args, **kwargs)

    def act_batch(self, obs, *args, **kwargs):
        actions = super().act_batch(obs, *args, **kwargs)
        self.last_weights = np.tile([0.25, 0.75], (len(obs), 1))
        return actions


class _MaskRecorder(FixedActionAgent):
    def act(self, obs, deterministic=False, available_actions=None):
        self.mask = available_actions
        return super().act(obs)


def _env(**kwargs):
    return TargetActionEnv(target_action=1, horizon=3, **kwargs)


# --- run_episode -----------------------------------------------------------------


def test_an_episode_sums_the_team_reward():
    traj = run_episode(_env(), [FixedActionAgent(1), FixedActionAgent(1)])
    assert traj.team_return == 6.0 and traj.num_delivered == 6 and traj.length == 3


def test_agents_play_the_slots_they_were_given():
    env = _env()
    run_episode(env, [FixedActionAgent(0), FixedActionAgent(2)])
    assert env.actions_seen == [[0, 2]] * 3


def test_each_agent_observes_the_others_actions():
    a, b = FixedActionAgent(0), FixedActionAgent(2)
    run_episode(_env(), [a, b])
    assert [int(x) for x in a.partner_actions] == [2, 2, 2] and [int(x) for x in b.partner_actions] == [0, 0, 0]


def test_agents_are_reset_before_the_episode():
    a = FixedActionAgent(0)
    run_episode(_env(), [a, FixedActionAgent(0)])
    assert a.batch_sizes == [1]


def test_agents_get_the_legal_action_mask():
    agent = _MaskRecorder(0)
    run_episode(_env(), [agent, FixedActionAgent(0)])
    assert agent.mask.tolist() == [True, True, True]


def test_the_egos_weights_are_recorded_every_step():
    traj = run_episode(_env(), [FixedActionAgent(0), _WeightedAgent(0)], ego_index=1)
    assert len(traj.ego_weights) == 3 and traj.ego_weights[0].tolist() == [0.25, 0.75]


def test_agents_without_weights_record_none():
    assert run_episode(_env(), [FixedActionAgent(0), FixedActionAgent(0)]).ego_weights == []


def test_evaluate_pair_averages_episodes():
    result = evaluate_pair(_env(), [FixedActionAgent(1), FixedActionAgent(0)], n_episodes=4)
    assert result["mean_return"] == 3.0 and result["std_return"] == 0.0 and result["mean_delivered"] == 3.0
    assert len(result["returns"]) == 4


# --- run_episodes_batched --------------------------------------------------------


def test_batched_episodes_return_one_result_each():
    result = run_episodes_batched(VecEnv(_env, 4), [FixedActionAgent(1), FixedActionAgent(0)])
    assert result.returns.tolist() == [3.0] * 4 and result.delivered.tolist() == [3] * 4


def test_batched_agents_are_reset_for_the_whole_batch():
    a = FixedActionAgent(0)
    run_episodes_batched(VecEnv(_env, 4), [a, FixedActionAgent(0)])
    assert a.batch_sizes == [4]


def test_batched_agents_observe_the_whole_batch():
    a, b = FixedActionAgent(0), FixedActionAgent(2)
    run_episodes_batched(VecEnv(_env, 2), [a, b])
    assert a.partner_actions[0].tolist() == [2, 2] and b.partner_actions[0].tolist() == [0, 0]


@pytest.mark.parametrize("ego_index", [0, 1])
def test_weights_are_recorded_per_step_and_episode(ego_index):
    agents = [FixedActionAgent(0), FixedActionAgent(0)]
    agents[ego_index] = _WeightedAgent(0)
    result = run_episodes_batched(VecEnv(_env, 4), agents, ego_index=ego_index, record_weights=True)
    assert result.ego_weights.shape == (3, 4, 2)


def test_weights_are_not_recorded_unless_asked():
    assert run_episodes_batched(VecEnv(_env, 2), [_WeightedAgent(0), FixedActionAgent(0)]).ego_weights is None


# --- run_mixed_episodes ----------------------------------------------------------


def test_mixed_episodes_play_every_partner_in_its_own_rows():
    helpful, idle = FixedActionAgent(1), FixedActionAgent(0)
    groups, positions = assign_partners([helpful, idle], 8)
    returns = run_mixed_episodes(VecEnv(_env, 8), FixedActionAgent(0), groups, positions)
    for partner, idx in groups:
        assert (returns[idx] == (3.0 if partner is helpful else 0.0)).all()


def test_mixed_episodes_put_the_ego_in_its_position():
    vec_env = VecEnv(_env, 4)
    groups, positions = assign_partners([FixedActionAgent(0)], 4)
    run_mixed_episodes(vec_env, FixedActionAgent(2), groups, positions)
    for env, position in zip(vec_env.envs, positions):
        assert all(actions[position] == 2 and actions[1 - position] == 0 for actions in env.actions_seen)


def test_mixed_episodes_tell_both_sides_what_the_other_did():
    ego, partner = FixedActionAgent(2), FixedActionAgent(1)
    groups, positions = assign_partners([partner], 4)
    run_mixed_episodes(VecEnv(_env, 4), ego, groups, positions)
    assert all(a.tolist() == [1] * 4 for a in ego.partner_actions)
    assert all(a.tolist() == [2] * 4 for a in partner.partner_actions)


def test_mixed_episodes_reset_each_partner_for_its_own_rows():
    a, b = FixedActionAgent(0), FixedActionAgent(0)
    groups, positions = assign_partners([a, b], 6)
    ego = FixedActionAgent(0)
    run_mixed_episodes(VecEnv(_env, 6), ego, groups, positions)
    assert a.batch_sizes == b.batch_sizes == [3] and ego.batch_sizes == [6]


def test_mixed_and_batched_episodes_agree_for_one_partner():
    vec_env = VecEnv(_env, 4)
    groups, _ = assign_partners([FixedActionAgent(1)], 4)
    mixed = run_mixed_episodes(vec_env, FixedActionAgent(1), groups, np.zeros(4, dtype=int))
    batched = run_episodes_batched(vec_env, [FixedActionAgent(1), FixedActionAgent(1)])
    assert mixed.tolist() == batched.returns.tolist()
