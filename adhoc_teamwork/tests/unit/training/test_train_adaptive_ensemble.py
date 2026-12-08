"""Unit tests for training/train_adaptive_ensemble.py (Section 6: "individual
training steps making valid changes to weights").

Usage:
    pytest adhoc_teamwork/tests/unit/training/test_train_adaptive_ensemble.py
"""

import copy
import math
import os

import numpy as np
import pytest
import torch

from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting, WeightingNetwork
from adhoc_teamwork.envs.vec_env import VecEnv
from adhoc_teamwork.policies.networks import ActorCritic
from adhoc_teamwork.tests.helpers import NUM_ACTIONS, OBS_DIM, FixedActionAgent, TargetActionEnv, one_hot_policy
from adhoc_teamwork.training.partner_sampling import assign_partners
from adhoc_teamwork.training.train_adaptive_ensemble import (
    EnsembleNetworks,
    EnsembleTrainConfig,
    EnsembleTrainStats,
    Rollout,
    TrainProgress,
    actor_critic_loss,
    collect_rollout,
    ensemble_loss,
    freeze,
    gae,
    load_progress,
    reinforce_loss,
    save_atomic,
    save_progress,
    train_adaptive_ensemble,
)

CPU = torch.device("cpu")
SIZES = dict(embed_dim=8, encoder_hidden=16, weighting_hidden=16)


def _env():
    return TargetActionEnv(target_action=1, horizon=4)


def _subs(k=2):
    torch.manual_seed(0)
    return [ActorCritic(OBS_DIM, NUM_ACTIONS, hidden_size=8) for _ in range(k)]


def _partner():
    return FixedActionAgent(0)


def _networks(cfg=None, static_weights=False, k=2):
    return EnsembleNetworks.build(
        OBS_DIM, NUM_ACTIONS, k, cfg or EnsembleTrainConfig(), 8, 16, 16, static_weights=static_weights
    )


def _train(n_iterations, subs=None, **kwargs):
    kwargs = {**SIZES, "episodes_per_iteration": 2, "seed": 0, **kwargs}
    return train_adaptive_ensemble(_env, subs or _subs(), _partner, n_iterations=n_iterations, **kwargs)


def _rollout(rewards, log_probs, values=None):
    rewards = np.array(rewards, dtype=np.float32)
    T, n = rewards.shape
    return Rollout(
        log_probs=torch.tensor(log_probs, dtype=torch.float32),
        weight_entropy=torch.full((T, n), 0.5),
        values=torch.zeros(T, n) if values is None else torch.tensor(values, dtype=torch.float32),
        rewards=rewards,
        weights=np.full((T, n, 2), 0.5),
    )


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))


# --- temperature schedule --------------------------------------------------------


@pytest.mark.parametrize("iteration, expected", [(0, 1.0), (5, 0.55), (10, 0.1)])
def test_temperature_moves_linearly(iteration, expected):
    cfg = EnsembleTrainConfig(temperature_start=1.0, temperature_end=0.1)
    assert cfg.temperature(iteration, 11) == pytest.approx(expected)


def test_temperature_holds_after_the_annealed_fraction():
    cfg = EnsembleTrainConfig(temperature_end=0.3, temperature_anneal_fraction=0.5)
    assert cfg.temperature(5, 11) == cfg.temperature(10, 11) == pytest.approx(0.3)


def test_temperature_of_a_single_iteration_is_the_final_one():
    assert EnsembleTrainConfig(temperature_end=0.3).temperature(0, 1) == pytest.approx(0.3)


# --- networks --------------------------------------------------------------------


def test_the_noise_scale_exists_only_for_the_argmax_rule():
    assert _networks().log_std is None
    networks = _networks(EnsembleTrainConfig(action_rule="argmax", weight_noise_init=0.5))
    assert torch.allclose(networks.log_std, torch.full((2,), math.log(0.5)))
    assert any(p is networks.log_std for p in networks.parameters())


def test_static_weights_replace_the_weighting_network():
    assert isinstance(_networks().weighting_net, WeightingNetwork)
    assert isinstance(_networks(static_weights=True).weighting_net, ConstantWeighting)


def test_static_weights_learn_at_their_own_rate():
    cfg = EnsembleTrainConfig(lr=1e-3, static_weight_lr=0.05)
    networks = _networks(cfg, static_weights=True)
    others, constant = networks.make_optimizer(cfg).param_groups
    assert others["lr"] == 1e-3 and constant["lr"] == 0.05
    assert [p is networks.weighting_net.free_logits for p in constant["params"]] == [True]


def test_every_parameter_is_optimized_exactly_once():
    for static_weights in (False, True):
        networks = _networks(static_weights=static_weights)
        optimized = [
            p for group in networks.make_optimizer(EnsembleTrainConfig()).param_groups for p in group["params"]
        ]
        assert sorted(map(id, optimized)) == sorted(map(id, networks.parameters()))


def test_networks_round_trip_through_their_state():
    cfg = EnsembleTrainConfig(action_rule="argmax")
    source, target = _networks(cfg), _networks(cfg)
    source.log_std.data.fill_(0.3)
    target.load_state_dict(source.state_dict())
    assert _same(source.encoder, target.encoder) and _same(source.weighting_net, target.weighting_net)
    assert torch.equal(source.log_std, target.log_std)


def test_a_state_without_a_noise_scale_keeps_the_fresh_one():
    target = _networks(EnsembleTrainConfig(action_rule="argmax", weight_noise_init=0.5))
    target.load_state_dict(_networks().state_dict())
    assert torch.allclose(target.log_std, torch.full((2,), math.log(0.5)))


# --- rollout ---------------------------------------------------------------------


def test_rollout_shapes():
    vec_env = VecEnv(_env, 6)
    groups, positions = assign_partners([_partner(), _partner()], 6)
    rollout = collect_rollout(vec_env, _subs(3), _networks(k=3), groups, positions, CPU)
    assert rollout.log_probs.shape == rollout.values.shape == rollout.weight_entropy.shape == (4, 6)
    assert rollout.rewards.shape == (4, 6) and rollout.weights.shape == (4, 6, 3)


def test_the_ego_acts_in_its_assigned_position():
    vec_env = VecEnv(_env, 2)
    partner = FixedActionAgent(0)
    ego_only_takes_2 = [one_hot_policy(2), one_hot_policy(2)]
    groups, positions = assign_partners([partner], 2)
    collect_rollout(vec_env, ego_only_takes_2, _networks(), groups, positions, CPU)
    for env, position in zip(vec_env.envs, positions):
        expected = [0, 0]
        expected[position] = 2
        assert all(actions == expected for actions in env.actions_seen)


def test_partners_see_the_egos_actions():
    partner = FixedActionAgent(0)
    groups, positions = assign_partners([partner], 2)
    collect_rollout(VecEnv(_env, 2), [one_hot_policy(2)] * 2, _networks(), groups, positions, CPU)
    assert len(partner.partner_actions) == 4 and all(a.tolist() == [2, 2] for a in partner.partner_actions)


def test_rewards_are_the_team_rewards():
    groups, positions = assign_partners([FixedActionAgent(1)], 2)
    rollout = collect_rollout(VecEnv(_env, 2), [one_hot_policy(1)] * 2, _networks(), groups, positions, CPU)
    assert (rollout.rewards == 2.0).all(), "both players take the rewarded action"


# --- advantages and losses -------------------------------------------------------


def test_gae_matches_hand_computation():
    rewards = np.array([[0.0], [1.0]], dtype=np.float32)
    values = np.array([[0.5], [0.25]], dtype=np.float32)
    advantages, returns = gae(rewards, values, gamma=0.5, lam=0.5)
    # t=1: delta = 1 - 0.25 = 0.75. t=0: delta = 0 + 0.5*0.25 - 0.5 = -0.375; adv = -0.375 + 0.25*0.75
    assert np.allclose(advantages[:, 0], [-0.1875, 0.75])
    assert np.allclose(returns, advantages + values)


def test_gae_treats_parallel_episodes_separately():
    rewards = np.array([[1.0, 0.0], [0.0, 5.0]], dtype=np.float32)
    both, _ = gae(rewards, np.zeros((2, 2), dtype=np.float32), 0.9, 0.9)
    alone, _ = gae(rewards[:, :1], np.zeros((2, 1), dtype=np.float32), 0.9, 0.9)
    assert np.allclose(both[:, :1], alone)


def test_reinforce_weighs_log_probs_by_the_return_above_the_baseline():
    rollout = _rollout(rewards=[[10.0, 0.0]], log_probs=[[-1.0, -2.0]])
    loss = reinforce_loss(rollout, baseline=4.0, cfg=EnsembleTrainConfig(reward_scale=2.0), device=CPU)
    # Advantages (10 - 4) / 2 = 3 and (0 - 4) / 2 = -2: -mean(3 * -1, -2 * -2) = -0.5
    assert loss.item() == pytest.approx(-0.5)


def test_actor_critic_adds_the_value_loss():
    rollout = _rollout(rewards=[[1.0, 3.0]], log_probs=[[0.0, 0.0]])
    loss = actor_critic_loss(rollout, EnsembleTrainConfig(value_coef=0.5), CPU)
    assert loss.item() == pytest.approx(0.5 * (1 + 9) / 2), "the policy part is zero here"


def test_spread_out_weights_lower_the_loss():
    rollout = _rollout(rewards=[[0.0, 0.0]], log_probs=[[0.0, 0.0]])
    loss = ensemble_loss(rollout, 0.0, EnsembleTrainConfig(weight_entropy_coef=0.1), CPU)
    assert loss.item() == pytest.approx(-0.1 * 0.5)


def test_unknown_estimators_are_rejected():
    with pytest.raises(ValueError):
        ensemble_loss(_rollout([[0.0]], [[0.0]]), 0.0, EnsembleTrainConfig(advantage="magic"), CPU)


# --- statistics, freezing, saving ------------------------------------------------


def test_stats_record_one_entry_per_iteration():
    stats = EnsembleTrainStats()
    mean_return = stats.record(
        _rollout([[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0]] * 2), loss=0.7, temperature=0.4, log_std=None
    )
    assert mean_return == 5.0 and stats.returns == [5.0]
    assert stats.losses == [0.7] and stats.temperature == [0.4] and stats.weight_noise_std == []
    assert stats.weight_within_episode_std == [0.0], "constant weights do not move"


def test_stats_separate_movement_within_and_between_episodes():
    rollout = _rollout([[0.0, 0.0]] * 2, [[0.0, 0.0]] * 2)
    rollout.weights = np.array([[[1.0, 0.0], [0.0, 1.0]]] * 2)  # fixed within, different between
    stats = EnsembleTrainStats()
    stats.record(rollout, 0.0, 1.0, None)
    assert stats.weight_within_episode_std == [0.0] and stats.weight_between_episode_std == [0.5]


def test_the_latest_iteration_can_be_logged():
    stats = EnsembleTrainStats()
    stats.record(_rollout([[3.0, 5.0]], [[0.0, 0.0]]), loss=0.25, temperature=0.4, log_std=None)
    assert "return=   4.00" in stats.latest() and "loss=0.250" in stats.latest() and "T=0.400" in stats.latest()


def test_progress_round_trips(tmp_path):
    path = str(tmp_path / "state.pt")
    source, target = _networks(), _networks()
    optimizers = [networks.make_optimizer(EnsembleTrainConfig()) for networks in (source, target)]
    stats = EnsembleTrainStats(returns=[1.0, 2.0])
    save_progress(path, source, optimizers[0], TrainProgress(stats, baseline=1.5, iteration=2))
    progress = load_progress(target, optimizers[1], path, init_from=None, device=CPU, seed=0)
    assert (progress.baseline, progress.iteration, progress.stats.returns) == (1.5, 2, [1.0, 2.0])
    assert _same(source.encoder, target.encoder)


def test_a_new_run_starts_from_nothing():
    networks = _networks()
    progress = load_progress(networks, networks.make_optimizer(EnsembleTrainConfig()), None, None, CPU, seed=0)
    assert progress == TrainProgress(EnsembleTrainStats(), 0.0, 0)


def test_freeze_stops_gradients():
    subs = _subs()
    freeze(subs)
    assert not any(p.requires_grad for s in subs for p in s.parameters()) and not subs[0].training


def test_saving_leaves_no_temporary_file(tmp_path):
    save_atomic({"a": 1}, str(tmp_path / "x.pt"))
    assert os.listdir(tmp_path) == ["x.pt"]
    assert torch.load(tmp_path / "x.pt", weights_only=True) == {"a": 1}


# --- train_adaptive_ensemble -----------------------------------------------------


@pytest.mark.parametrize("advantage", ["reinforce", "actor_critic"])
def test_training_changes_the_encoder_and_the_weighting_network(advantage):
    cfg = EnsembleTrainConfig(advantage=advantage)
    encoder0, weighting0, _ = _train(0, cfg=cfg)
    encoder, weighting, stats = _train(2, cfg=cfg)
    assert not _same(encoder0, encoder) and not _same(weighting0, weighting)
    assert len(stats.returns) == 2 and np.isfinite(stats.losses).all()


def test_sub_policies_do_not_change():
    subs = _subs()
    before = [copy.deepcopy(p.state_dict()) for p in subs]
    _train(2, subs=subs)
    assert all(torch.equal(v, old[k]) for p, old in zip(subs, before) for k, v in p.state_dict().items())


def test_the_same_seed_gives_the_same_networks():
    assert _same(_train(2)[0], _train(2)[0])


def test_unknown_action_rules_are_rejected():
    with pytest.raises(ValueError):
        _train(1, cfg=EnsembleTrainConfig(action_rule="vote"))


def test_static_weights_learn_to_favor_the_rewarded_member():
    subs = [one_hot_policy(0), one_hot_policy(1)]  # only action 1 is rewarded
    cfg = EnsembleTrainConfig(advantage="reinforce", static_weight_lr=0.2)
    _, weighting, _ = _train(40, subs=subs, cfg=cfg, static_weights=True, episodes_per_iteration=16)
    weights = weighting(torch.zeros(1, 8))[0]
    assert weights[1] > 0.8


# --- resuming --------------------------------------------------------------------


def test_training_resumes_from_its_checkpoint(tmp_path):
    path = str(tmp_path / "state.pt")
    _train(2, checkpoint_path=path, checkpoint_every=1)
    assert torch.load(path, weights_only=False)["iteration"] == 2
    _, _, stats = _train(3, checkpoint_path=path, checkpoint_every=1)
    assert len(stats.returns) == 3, "continues from iteration 2, keeping the earlier history"


def test_a_finished_run_is_not_trained_further(tmp_path):
    path = str(tmp_path / "state.pt")
    encoder, _, _ = _train(2, checkpoint_path=path, checkpoint_every=1)
    again, _, stats = _train(2, checkpoint_path=path, checkpoint_every=1)
    assert _same(encoder, again) and len(stats.returns) == 2


def test_the_noise_scale_is_trained_and_resumed(tmp_path):
    path, cfg = str(tmp_path / "state.pt"), EnsembleTrainConfig(advantage="actor_critic", action_rule="argmax")
    _train(2, checkpoint_path=path, checkpoint_every=1, cfg=cfg)
    assert torch.load(path, weights_only=False)["log_std"].shape == (2,)
    _, _, stats = _train(3, checkpoint_path=path, checkpoint_every=1, cfg=cfg)
    assert len(stats.weight_noise_std) == 3


def test_static_weights_are_resumed(tmp_path):
    path = str(tmp_path / "state.pt")
    kwargs = dict(
        checkpoint_path=path, checkpoint_every=1, static_weights=True, cfg=EnsembleTrainConfig(advantage="actor_critic")
    )
    _, weighting, _ = _train(2, **kwargs)
    _, again, _ = _train(2, **kwargs)
    assert torch.equal(weighting.free_logits, again.free_logits)


def test_an_interrupted_anneal_keeps_its_schedule(tmp_path):
    path = str(tmp_path / "state.pt")
    cfg = EnsembleTrainConfig(advantage="actor_critic", action_rule="anneal", temperature_end=0.2)
    calls = []

    def stop_in_the_third_iteration():
        calls.append(1)
        if len(calls) > 4:  # two partners per iteration
            raise KeyboardInterrupt
        return _partner()

    kwargs = dict(cfg=cfg, checkpoint_path=path, checkpoint_every=1, episodes_per_iteration=2, seed=0, **SIZES)
    with pytest.raises(KeyboardInterrupt):
        train_adaptive_ensemble(_env, _subs(), stop_in_the_third_iteration, n_iterations=5, **kwargs)
    assert torch.load(path, weights_only=False)["iteration"] == 2
    _, _, stats = train_adaptive_ensemble(_env, _subs(), _partner, n_iterations=5, **kwargs)
    assert stats.temperature == [cfg.temperature(it, 5) for it in range(5)]


def test_init_from_starts_a_new_run_from_another_runs_networks(tmp_path):
    source = str(tmp_path / "source.pt")
    encoder, weighting, _ = _train(2, checkpoint_path=source, checkpoint_every=1)
    started, started_weighting, stats = _train(0, seed=5, init_from=source)
    assert _same(encoder, started) and _same(weighting, started_weighting)
    assert stats.returns == [], "a fresh run, not a continuation"


def test_a_runs_own_checkpoint_wins_over_init_from(tmp_path):
    source, own = str(tmp_path / "source.pt"), str(tmp_path / "own.pt")
    _train(1, checkpoint_path=source, checkpoint_every=1)
    kwargs = dict(seed=1, init_from=source, checkpoint_path=own, checkpoint_every=1)
    _train(1, **kwargs)
    _, _, resumed = _train(2, **kwargs)
    assert len(resumed.returns) == 2, "preemption resumes the run rather than restarting it"
