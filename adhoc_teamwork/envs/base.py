"""Common two-agent cooperative environment interface.

Every environment used in this project (the lightweight gridworld in
``gridworld_overcooked.py`` as well as the real Overcooked env from
``ZSC-Eval`` via ``zsceval_adapter.py``) implements this small, explicit
interface so that policies, the trajectory encoder, and the evaluation code
never need to know which concrete environment they are talking to.

Usage (to add an environment, subclass TwoAgentEnv):
    env = MyEnv()
    obs = env.reset(seed=0)                # (2, obs_dim)
    result = env.step([action_0, action_1])
    result.obs, result.team_reward, result.done
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

NUM_AGENTS = 2


@dataclass
class StepResult:
    """Result of stepping both agents forward by one timestep."""

    obs: np.ndarray  # (NUM_AGENTS, obs_dim)
    rewards: np.ndarray  # (NUM_AGENTS,) -- the signal to train on (may include per-agent shaping)
    done: bool
    info: Dict
    # The reward to *report*. None means rewards[0] already is the team reward.
    team_reward: Optional[float] = None


class TwoAgentEnv:
    """Abstract base class for a fully-cooperative two-agent environment.

    Subclasses must define ``obs_dim`` and ``num_actions`` and implement
    ``reset`` and ``step``.
    """

    obs_dim: int
    num_actions: int
    num_agents: int = NUM_AGENTS

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Return initial observations, shape (num_agents, obs_dim)."""
        raise NotImplementedError

    def step(self, actions: List[int]) -> StepResult:
        """Advance the environment given one action per agent."""
        raise NotImplementedError

    def legal_actions(self) -> np.ndarray:
        """Optional: (num_agents, num_actions) boolean mask. Default: all legal."""
        return np.ones((self.num_agents, self.num_actions), dtype=bool)
