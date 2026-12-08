"""Unit tests for policies/biased_agent.py, the scripted unseen partners.

Usage:
    pytest adhoc_teamwork/tests/unit/policies/test_biased_agent.py
"""

import numpy as np
import pytest

from adhoc_teamwork.envs.gridworld_overcooked import (
    DOWN,
    INTERACT,
    LEFT,
    NUM_ACTIONS,
    RIGHT,
    STAY,
    UP,
    OvercookedGridworld,
)
from adhoc_teamwork.policies.biased_agent import ROLES, ScriptedBiasedAgent


def _state(position, direction=DOWN, held=None, pot_onions=0, cooking=None, ready=False):
    """Agent 0's observation of a hand-made state; agent 1 stands out of the way."""
    env = OvercookedGridworld(horizon=10)
    env.positions = [position, (3, 1) if position != (3, 1) else (2, 1)]
    env.directions = [direction, UP]
    env.held = [held, None]
    env.pot_onions, env.pot_cooking_timer, env.pot_ready = pot_onions, cooking, ready
    return env._all_obs()[0]


def _action(role, **state):
    return ScriptedBiasedAgent(role, noise=0.0).act(_state(**state))


# --- onion runner ----------------------------------------------------------------


def test_onion_runner_turns_to_the_dispenser_then_takes_an_onion():
    assert _action("onion_runner", position=(1, 1), direction=DOWN) == UP
    assert _action("onion_runner", position=(1, 1), direction=UP) == INTERACT


def test_onion_runner_carries_the_onion_to_the_pot():
    assert _action("onion_runner", position=(1, 1), direction=UP, held="onion") == DOWN
    assert _action("onion_runner", position=(1, 2), direction=DOWN, held="onion") == INTERACT


@pytest.mark.parametrize("pot", [dict(pot_onions=3, cooking=5), dict(pot_onions=3, ready=True)])
def test_onion_runner_waits_while_the_pot_is_busy(pot):
    assert _action("onion_runner", position=(2, 1), held="onion", **pot) == STAY
    assert _action("onion_runner", position=(1, 1), **pot) == RIGHT, "moves off the pot's path"


def test_onion_runner_never_handles_dishes():
    assert _action("onion_runner", position=(2, 1), held="dish", ready=True, pot_onions=3) == STAY


# --- pot tender ------------------------------------------------------------------


def test_pot_tender_waits_until_the_soup_is_ready():
    assert _action("pot_tender", position=(3, 2)) == STAY
    assert _action("pot_tender", position=(3, 2), held="dish", pot_onions=3, cooking=2) == STAY


def test_pot_tender_fetches_a_dish_for_ready_soup():
    assert _action("pot_tender", position=(3, 1), direction=UP, pot_onions=3, ready=True) == INTERACT


def test_pot_tender_plates_ready_soup():
    assert _action("pot_tender", position=(1, 2), direction=DOWN, held="dish", pot_onions=3, ready=True) == INTERACT


def test_pot_tender_serves_soup():
    assert _action("pot_tender", position=(1, 2), direction=DOWN, held="soup") == RIGHT
    assert _action("pot_tender", position=(3, 2), direction=DOWN, held="soup") == INTERACT


def test_pot_tender_never_fetches_onions():
    actions = {_action("pot_tender", position=(x, y)) for x in (1, 2, 3) for y in (1, 2)}
    assert INTERACT not in actions


# --- noise and the agent interface -----------------------------------------------


@pytest.mark.parametrize("role", ROLES)
def test_action_probs_are_a_distribution(role):
    probs = ScriptedBiasedAgent(role, noise=0.1).action_probs(_state((1, 1)))
    assert probs.shape == (NUM_ACTIONS,)
    assert (probs >= 0).all() and np.isclose(probs.sum(), 1.0, atol=1e-5)


def test_noise_is_spread_over_all_actions():
    probs = ScriptedBiasedAgent("onion_runner", noise=0.6).action_probs(_state((1, 1), direction=UP))
    assert np.isclose(probs[INTERACT], 0.4 + 0.1)
    assert np.allclose(np.delete(probs, INTERACT), 0.1)


def test_acting_follows_the_noise_level():
    np.random.seed(0)
    agent, obs = ScriptedBiasedAgent("onion_runner", noise=0.6), _state((1, 1), direction=UP)
    share = np.mean([agent.act(obs) == INTERACT for _ in range(2000)])
    assert abs(share - 0.5) < 0.04


def test_deterministic_ignores_the_noise():
    agent, obs = ScriptedBiasedAgent("onion_runner", noise=1.0), _state((1, 1), direction=UP)
    assert {agent.act(obs, deterministic=True) for _ in range(20)} == {INTERACT}


def test_the_random_role_tries_every_action():
    np.random.seed(0)
    agent = ScriptedBiasedAgent("random_noise", noise=0.0)
    assert {agent.act(_state((1, 1))) for _ in range(200)} == set(range(NUM_ACTIONS))


def test_unknown_roles_are_rejected():
    with pytest.raises(AssertionError):
        ScriptedBiasedAgent("head_chef")


def test_walking_goes_up_before_it_goes_left():
    """Crossing in row 2 keeps the roles out of each other's way."""
    assert _action("onion_runner", position=(3, 2), direction=UP) == UP
    assert _action("onion_runner", position=(3, 1), direction=UP) == LEFT
