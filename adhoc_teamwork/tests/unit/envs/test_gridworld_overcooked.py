"""Unit tests for envs/gridworld_overcooked.py (Section 6: "unit tests ...
to verify ... the shapes of observations, actions, and states being correct").

Usage:
    pytest adhoc_teamwork/tests/unit/envs/test_gridworld_overcooked.py
"""

import numpy as np
import pytest

from adhoc_teamwork.envs.gridworld_overcooked import (
    COOK_TIME,
    DELIVERY_REWARD,
    DISH_DISPENSER,
    DOWN,
    INTERACT,
    LEFT,
    NUM_ACTIONS,
    OBS_DIM,
    POT,
    RIGHT,
    STAY,
    STEP_PENALTY,
    UP,
    OvercookedGridworld,
    _is_wall,
)


@pytest.fixture
def env():
    e = OvercookedGridworld(horizon=50)
    e.reset(seed=0)
    return e


def _place(env, agent, position, direction, held=None):
    env.positions[agent], env.directions[agent], env.held[agent] = position, direction, held


# --- shapes and episode length ---------------------------------------------------


def test_reset_shapes(env):
    obs = env.reset(seed=0)
    assert obs.shape == (2, OBS_DIM) and obs.dtype == np.float32


def test_observations_stay_within_zero_and_one(env):
    obs = env.reset(seed=0)
    for _ in range(20):
        assert (obs >= -1e-6).all() and (obs <= 1.0 + 1e-6).all()
        obs = env.step(np.random.randint(NUM_ACTIONS, size=2)).obs


def test_step_shapes_and_shared_reward(env):
    result = env.step([UP, UP])
    assert result.obs.shape == (2, OBS_DIM)
    assert result.rewards.shape == (2,) and result.rewards[0] == result.rewards[1]
    assert isinstance(result.done, bool)


def test_episode_ends_at_the_horizon():
    env = OvercookedGridworld(horizon=3)
    env.reset()
    assert [env.step([STAY, STAY]).done for _ in range(3)] == [False, False, True]


def test_every_pair_of_actions_is_accepted(env):
    for a0 in range(NUM_ACTIONS):
        for a1 in range(NUM_ACTIONS):
            env.reset()
            assert env.step([a0, a1]).obs.shape == (2, OBS_DIM)


def test_all_actions_are_legal(env):
    mask = env.legal_actions()
    assert mask.shape == (2, NUM_ACTIONS) and mask.dtype == bool and mask.all()


def test_reset_restores_the_starting_state(env):
    _place(env, 0, (3, 1), UP, "soup")
    env.pot_ready, env.num_delivered = True, 4
    env.reset()
    assert env.held == [None, None] and not env.pot_ready and env.num_delivered == 0 and env.t == 0


# --- movement --------------------------------------------------------------------


def test_walls_and_special_tiles_are_not_walkable():
    assert _is_wall((0, 1)) and _is_wall(POT) and _is_wall(DISH_DISPENSER)
    assert not _is_wall((2, 1))


def test_moving_turns_and_steps(env):
    _place(env, 0, (1, 1), UP)
    env.step([RIGHT, STAY])
    assert env.positions[0] == (2, 1) and env.directions[0] == RIGHT


def test_moving_into_a_wall_only_turns(env):
    _place(env, 0, (1, 1), DOWN)
    env.step([LEFT, STAY])
    assert env.positions[0] == (1, 1) and env.directions[0] == LEFT


def test_agents_cannot_walk_through_each_other(env):
    _place(env, 0, (1, 1), UP)
    _place(env, 1, (2, 1), UP)
    env.step([RIGHT, STAY])
    assert env.positions == [(1, 1), (2, 1)]
    env.step([RIGHT, LEFT])  # nor swap places
    assert env.positions == [(1, 1), (2, 1)]


def test_agents_cannot_enter_the_same_cell(env):
    _place(env, 0, (1, 1), UP)
    _place(env, 1, (3, 1), UP)
    env.step([RIGHT, LEFT])
    assert env.positions == [(1, 1), (3, 1)]


# --- interactions ----------------------------------------------------------------


def test_taking_an_onion_and_a_dish(env):
    _place(env, 0, (1, 1), UP)
    _place(env, 1, (3, 1), UP)
    env.step([INTERACT, INTERACT])
    assert env.held == ["onion", "dish"]


def test_full_hands_take_nothing_more(env):
    _place(env, 0, (1, 1), UP, "dish")
    env.step([INTERACT, STAY])
    assert env.held[0] == "dish"


def test_the_pot_takes_three_onions_then_cooks(env):
    for onions in (1, 2, 3):
        _place(env, 0, (1, 2), DOWN, "onion")
        env.step([INTERACT, STAY])
        assert env.held[0] is None and env.pot_onions == onions
    assert env.pot_cooking_timer == COOK_TIME - 1, "the step that fills the pot already cooks"
    _place(env, 0, (1, 2), DOWN, "onion")
    env.step([INTERACT, STAY])
    assert env.held[0] == "onion", "a cooking pot takes no more onions"


def test_soup_is_ready_after_the_cooking_time(env):
    env.pot_onions, env.pot_cooking_timer = 3, 2
    env.step([STAY, STAY])
    assert not env.pot_ready
    env.step([STAY, STAY])
    assert env.pot_ready


def test_plating_needs_a_dish_and_ready_soup(env):
    env.pot_onions = 3
    _place(env, 0, (1, 2), DOWN, "dish")
    env.step([INTERACT, STAY])
    assert env.held[0] == "dish", "the soup is not ready"
    env.pot_ready = True
    env.step([INTERACT, STAY])
    assert env.held[0] == "soup" and env.pot_onions == 0 and not env.pot_ready


def test_delivering_soup_earns_the_team_reward(env):
    _place(env, 1, (3, 2), DOWN, "soup")
    result = env.step([STAY, INTERACT])
    assert np.isclose(result.rewards[0], DELIVERY_REWARD + 2 * STEP_PENALTY)
    assert env.num_delivered == 1 and env.held[1] is None


def test_delivering_anything_else_earns_nothing(env):
    _place(env, 1, (3, 2), DOWN, "dish")
    env.step([STAY, INTERACT])
    assert env.num_delivered == 0 and env.held[1] == "dish"


@pytest.mark.parametrize("held, ready", [("onion", False), ("dish", True)])
def test_reward_shaping_pays_for_using_the_pot(held, ready):
    rewards = []
    for shaping in (False, True):
        env = OvercookedGridworld(horizon=5, reward_shaping=shaping)
        _place(env, 0, (1, 2), DOWN, held)
        env.pot_ready = ready
        rewards.append(env.step([INTERACT, STAY]).rewards[0])
    assert rewards[1] > rewards[0]


# --- observations and rendering --------------------------------------------------


def test_the_two_observations_swap_self_and_other(env):
    _place(env, 0, (1, 1), UP, "onion")
    first, second = env._all_obs()
    own, other = slice(0, 10), slice(10, 20)
    assert np.allclose(first[own], second[other]) and np.allclose(first[other], second[own])


def test_the_observation_shows_the_pot_and_the_time_left(env):
    env.pot_onions, env.pot_cooking_timer, env.t = 3, 2, 25
    obs = env._all_obs()[0]
    assert np.allclose(obs[20:], [1.0, 2 / COOK_TIME, 0.0, 0.5])


def test_rendering_shows_both_agents_and_every_special_tile(env):
    text = env.render()
    assert all(symbol in text for symbol in "01ODPS") and len(text.splitlines()) == 4
