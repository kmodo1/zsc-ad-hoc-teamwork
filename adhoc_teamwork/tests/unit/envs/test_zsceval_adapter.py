"""Unit tests for envs/zsceval_adapter.py, the real-Overcooked adapter's contract.
Skipped automatically outside the ``zsceval`` environment.

Usage:
    pytest adhoc_teamwork/tests/unit/envs/test_zsceval_adapter.py
"""

import numpy as np
import pytest

pytest.importorskip("zsceval")
pytest.importorskip("gym")

from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action, Direction  # noqa: E402
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import ObjectState, OvercookedState, PlayerState  # noqa: E402

from adhoc_teamwork.envs.vec_env import VecEnv  # noqa: E402
from adhoc_teamwork.envs.zsceval_adapter import (  # noqa: E402
    SOUP_DELIVERY_REWARD,
    ZSCEvalAdapter,
    build_overcooked_args,
    make_overcooked_env,
)
from adhoc_teamwork.evaluation.rollout import run_episode, run_episodes_batched  # noqa: E402
from adhoc_teamwork.policies.networks import ActorCritic  # noqa: E402
from adhoc_teamwork.policies.nn_agent import NNAgent  # noqa: E402

LAYOUT = "unident_s"
STAY = Action.ACTION_TO_INDEX[Action.STAY]
INTERACT = Action.ACTION_TO_INDEX[Action.INTERACT]


@pytest.fixture(scope="module")
def env():
    return make_overcooked_env(LAYOUT, horizon=50)


def _place_player_holding_soup_at_serving(env: ZSCEvalAdapter) -> None:
    """Rewrite the env state so player 0 holds a finished soup, facing a
    serving counter, and is one INTERACT away from a delivery."""
    env.reset()
    mdp = env.raw_env.base_mdp
    state = env.raw_env.base_env.state
    other_pos = state.players[1].position
    for serve_pos in mdp.get_serving_locations():
        for direction in Direction.ALL_DIRECTIONS:
            pos = (serve_pos[0] - direction[0], serve_pos[1] - direction[1])
            if pos in mdp.get_valid_player_positions() and pos != other_pos:
                soup = ObjectState("soup", pos, ("onion", 3, 20))
                players = (PlayerState(pos, direction, soup), state.players[1])
                env.raw_env.base_env.state = OvercookedState(players, {}, order_list=None)
                return
    raise AssertionError("no reachable serving position found")


def test_reset_returns_flat_scaled_observations(env):
    obs = env.reset()
    assert obs.shape == (2, env.obs_dim)
    assert env.obs_dim == int(np.prod(env.obs_shape))
    # Lossless encoding is small counts; 255-scaled values would mean the
    # scaling was not undone.
    assert obs.max() <= 30.0 and obs.min() >= 0.0


def test_step_accepts_plain_int_actions_and_returns_contract(env):
    env.reset()
    result = env.step([STAY, STAY])
    assert result.obs.shape == (2, env.obs_dim)
    assert result.rewards.shape == (2,)
    assert result.done is False
    assert result.team_reward == 0.0
    assert env.t == 1


def test_episode_ends_at_horizon(env):
    env.reset()
    for t in range(env.horizon):
        result = env.step([STAY, STAY])
        assert result.done == (t == env.horizon - 1)
    assert env.t == env.horizon


def test_slots_map_to_players_in_order(env):
    """Slot 0's action must move player 0, and slot 0's observation must be
    from player 0's perspective."""
    env.reset()
    start = [p.position for p in env.raw_env.base_env.state.players]
    moved = False
    for action_index, direction in enumerate(Direction.ALL_DIRECTIONS):
        env.reset()
        env.step([action_index, STAY])
        now = [p.position for p in env.raw_env.base_env.state.players]
        assert now[1] == start[1], "slot 0's action moved player 1"
        moved = moved or now[0] != start[0]
    assert moved, "slot 0's action never moved player 0"

    obs = env.reset()
    raw_ob0, raw_ob1 = env.raw_env.featurize_fn(env.raw_env.base_env.state)
    assert np.allclose(obs[0], raw_ob0.reshape(-1) / 255.0)
    assert np.allclose(obs[1], raw_ob1.reshape(-1) / 255.0)
    assert not np.allclose(obs[0], obs[1]), "the two perspectives should differ"


def test_delivery_gives_team_reward_and_is_counted(env):
    _place_player_holding_soup_at_serving(env)
    result = env.step([INTERACT, STAY])
    assert result.team_reward == SOUP_DELIVERY_REWARD
    assert env.num_delivered == 1
    assert result.rewards[0] == result.rewards[1] == SOUP_DELIVERY_REWARD


def test_team_reward_stays_sparse_under_reward_shaping():
    """With shaping on, the per-agent training signal includes dense reward
    but the reported team reward must not."""
    shaped = make_overcooked_env(LAYOUT, horizon=50, reward_shaping_factor=1.0)
    mdp = shaped.raw_env.base_mdp
    shaped.reset()
    state = shaped.raw_env.base_env.state
    # Hold an onion facing a pot: placing it is a shaped event for that player.
    other_pos = state.players[1].position
    for pot_pos in mdp.get_pot_locations():
        for direction in Direction.ALL_DIRECTIONS:
            pos = (pot_pos[0] - direction[0], pot_pos[1] - direction[1])
            if pos in mdp.get_valid_player_positions() and pos != other_pos:
                onion = ObjectState("onion", pos)
                players = (PlayerState(pos, direction, onion), state.players[1])
                shaped.raw_env.base_env.state = OvercookedState(players, {}, order_list=None)
                result = shaped.step([INTERACT, STAY])
                assert result.team_reward == 0.0
                assert result.rewards[0] > 0.0, "placing an onion in a pot should earn shaped reward"
                assert result.rewards[1] == 0.0, "shaped reward is per-agent"
                return
    raise AssertionError("no reachable pot position found")


def test_legal_actions_mask_shape_and_interact_rule(env):
    env.reset()
    legal = env.legal_actions()
    assert legal.shape == (2, env.num_actions)
    assert legal.dtype == bool
    assert legal[:, STAY].all(), "STAY must always be legal"
    _place_player_holding_soup_at_serving(env)
    env.step([STAY, STAY])
    assert env.legal_actions()[0, INTERACT], "serving a held soup must be legal"


def test_run_episode_works_end_to_end_on_the_real_env(env):
    policy = ActorCritic(env.obs_dim, env.num_actions, hidden_size=8)
    traj = run_episode(env, [NNAgent(policy), NNAgent(policy)], seed=0)
    assert traj.length == env.horizon
    assert traj.team_return == traj.num_delivered * SOUP_DELIVERY_REWARD


def test_batched_rollout_on_the_real_env():
    vec_env = VecEnv(lambda: make_overcooked_env(LAYOUT, horizon=10), 3)
    policy = ActorCritic(vec_env.obs_dim, vec_env.num_actions, hidden_size=8)
    result = run_episodes_batched(vec_env, [NNAgent(policy), NNAgent(policy)], seed=0)
    assert result.returns.shape == (3,)
    assert result.delivered.shape == (3,)


def test_unsupported_layouts_are_rejected_with_the_supported_ones():
    with pytest.raises(ValueError, match="Supported layouts"):
        build_overcooked_args("no_such_layout")


def test_horizon_and_shaping_reach_the_environments_arguments():
    args = build_overcooked_args(LAYOUT, horizon=123, reward_shaping_factor=0.5)
    assert args.episode_length == 123
    assert args.reward_shaping_factor == 0.5
    assert args.layout_name == LAYOUT and args.old_dynamics


def test_reset_clears_the_step_and_delivery_counters(env):
    _place_player_holding_soup_at_serving(env)
    env.step([INTERACT, STAY])
    env.reset()
    assert env.t == 0 and env.num_delivered == 0
