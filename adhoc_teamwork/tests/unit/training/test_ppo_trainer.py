"""Unit tests for training/ppo_trainer.py (Section 6: "individual training steps
making valid changes to weights").

Usage:
    pytest adhoc_teamwork/tests/unit/training/test_ppo_trainer.py
"""

import copy

import numpy as np
import pytest
import torch

from adhoc_teamwork.policies.networks import ActorCritic
from adhoc_teamwork.tests.helpers import NUM_ACTIONS, OBS_DIM, TargetActionEnv
from adhoc_teamwork.training.ppo_trainer import (
    PPOConfig,
    RolloutBuffer,
    _stack_buffers,
    collect_self_play_episode,
    compute_gae,
    ppo_update,
    train_self_play,
)

CPU = torch.device("cpu")
CFG = PPOConfig(hidden_size=8, minibatch_size=8, n_epochs=2)


def _policy():
    torch.manual_seed(0)
    return ActorCritic(OBS_DIM, NUM_ACTIONS, hidden_size=8)


def _env():
    return TargetActionEnv(horizon=6)


def test_gae_matches_hand_computation():
    rewards, values = np.array([0.0, 1.0], dtype=np.float32), np.array([0.5, 0.25, 9.0], dtype=np.float32)
    advantages, returns = compute_gae(rewards, values, np.array([False, True]), gamma=0.5, lam=0.5)
    # The value after the last step (9.0) is ignored, since the episode is done.
    assert np.allclose(advantages, [-0.1875, 0.75])
    assert np.allclose(returns, advantages + values[:2])


def test_gae_bootstraps_from_the_next_value_when_not_done():
    advantages, _ = compute_gae(np.array([0.0]), np.array([0.0, 2.0]), np.array([False]), gamma=0.5, lam=0.5)
    assert np.allclose(advantages, [1.0])


def test_a_buffer_counts_its_steps():
    buffer = RolloutBuffer()
    buffer.add(np.zeros(4), np.zeros(8), 1, -0.5, 0.1, 2.0, True)
    assert len(buffer) == 1 and buffer.rewards == [2.0] and buffer.dones == [True]


def test_an_episode_fills_one_buffer_per_agent():
    buffers = collect_self_play_episode(_env(), _policy(), CPU)
    assert [len(b) for b in buffers] == [6, 6]
    assert buffers[0].obs[0].shape == (OBS_DIM,) and buffers[0].rnn_in[0].shape == (8,)
    assert buffers[1].dones == [False] * 5 + [True]


def test_each_agent_records_its_own_observations():
    buffers = collect_self_play_episode(_env(), _policy(), CPU)
    assert buffers[0].obs[3].tolist() == [3, 0, 0, 0] and buffers[1].obs[3].tolist() == [3, 1, 0, 0]


def test_recurrent_states_start_at_zero_and_are_stored_per_step():
    buffer = collect_self_play_episode(_env(), _policy(), CPU)[0]
    assert (buffer.rnn_in[0] == 0).all() and not (buffer.rnn_in[1] == 0).all()


def test_stacking_concatenates_episodes_and_normalizes_advantages():
    buffers = collect_self_play_episode(_env(), _policy(), CPU)
    batch = _stack_buffers(buffers, CFG, CPU)
    assert batch["obs"].shape == (12, OBS_DIM) and batch["actions"].dtype == torch.long
    assert torch.allclose(batch["advantages"].mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(batch["advantages"].std(), torch.tensor(1.0), atol=1e-3)


def test_an_update_changes_the_parameters():
    policy = _policy()
    before = copy.deepcopy(list(policy.parameters()))
    optimizer = torch.optim.Adam(policy.parameters(), lr=CFG.lr)
    stats = ppo_update(policy, optimizer, collect_self_play_episode(_env(), policy, CPU), CFG, CPU)
    assert any(not torch.allclose(b, a) for b, a in zip(before, policy.parameters()))
    assert stats["n_updates"] == CFG.n_epochs * 2, "12 transitions in minibatches of 8"


def test_update_statistics_are_finite():
    policy = _policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=CFG.lr)
    stats = ppo_update(policy, optimizer, collect_self_play_episode(_env(), policy, CPU), CFG, CPU)
    assert all(np.isfinite(v) for v in stats.values())


def test_self_play_training_is_reproducible():
    a, b = (train_self_play(_env(), n_iterations=2, episodes_per_iteration=1, cfg=CFG, seed=3) for _ in range(2))
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))


def test_self_play_training_records_its_history():
    policy = train_self_play(_env(), n_iterations=3, episodes_per_iteration=1, cfg=CFG)
    assert len(policy.train_history) == 3 and policy.hidden_size == CFG.hidden_size


def test_self_play_learns_the_rewarded_action():
    cfg = PPOConfig(hidden_size=8, lr=1e-2, entropy_coef=0.0)
    policy = train_self_play(_env(), n_iterations=25, episodes_per_iteration=4, cfg=cfg, seed=0)
    assert np.mean(policy.train_history[-3:]) > 0.8 * 12, "both agents, 6 steps"


@pytest.mark.parametrize("seeds", [(0, 1)])
def test_different_seeds_give_different_policies(seeds):
    a, b = (train_self_play(_env(), n_iterations=1, episodes_per_iteration=1, cfg=CFG, seed=s) for s in seeds)
    assert not all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
