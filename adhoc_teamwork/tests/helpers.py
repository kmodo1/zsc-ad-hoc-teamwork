"""Small stand-ins for environments, policies and agents, shared by the tests.

They make expected results computable by hand, and keep unit tests independent of
the gridworld, of trained networks and of ZSC-Eval.

Usage:
    from adhoc_teamwork.tests.helpers import ConstantPolicy, FixedActionAgent, TargetActionEnv
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from adhoc_teamwork.envs.base import StepResult, TwoAgentEnv
from adhoc_teamwork.policies.agent_api import Agent

OBS_DIM = 4
NUM_ACTIONS = 3


class TargetActionEnv(TwoAgentEnv):
    """Pays the team 1 for every step on which player ``rewarded_player`` takes
    ``target_action``. Observations encode (time, player, 0, 0)."""

    def __init__(self, target_action: int = 1, rewarded_player: Optional[int] = None, horizon: int = 5):
        self.obs_dim, self.num_actions = OBS_DIM, NUM_ACTIONS
        self.target_action, self.rewarded_player, self.horizon = target_action, rewarded_player, horizon
        self.t, self.num_delivered = 0, 0
        self.actions_seen: List[List[int]] = []

    def _obs(self) -> np.ndarray:
        return np.array([[self.t, player, 0, 0] for player in range(2)], dtype=np.float32)

    def reset(self, seed=None) -> np.ndarray:
        self.t, self.num_delivered, self.actions_seen = 0, 0, []
        return self._obs()

    def step(self, actions) -> StepResult:
        self.actions_seen.append(list(actions))
        players = range(2) if self.rewarded_player is None else [self.rewarded_player]
        reward = float(sum(actions[p] == self.target_action for p in players))
        self.t += 1
        self.num_delivered += int(reward)
        return StepResult(
            obs=self._obs(),
            rewards=np.array([reward, reward], dtype=np.float32),
            done=self.t >= self.horizon,
            info={},
            team_reward=reward,
        )


class ConstantPolicy(nn.Module):
    """A frozen sub-policy with the same action distribution in every state. Its
    recurrent state counts the steps taken, so tests can check that it advances."""

    def __init__(self, probs):
        super().__init__()
        self.obs_dim, self.num_actions = OBS_DIM, len(probs)
        self.register_buffer("probs", torch.tensor(probs, dtype=torch.float32))

    def initial_state(self, batch_size: int = 1, device=None) -> torch.Tensor:
        return torch.zeros(batch_size, 1, device=device)

    def action_probs(self, obs, rnn_state, available_actions=None):
        probs = self.probs.unsqueeze(0).expand(obs.shape[0], -1)
        if available_actions is not None:
            probs = probs * available_actions
            probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs, rnn_state + 1


class FixedActionAgent(Agent):
    """Always takes ``action``, and records what the rollout code tells it."""

    def __init__(self, action: int = 0):
        self.action = action
        self.batch_sizes: List[int] = []
        self.partner_actions: list = []

    def reset(self, batch_size: int = 1) -> None:
        self.batch_sizes.append(batch_size)
        self.partner_actions = []

    def act(self, obs, deterministic=False, available_actions=None) -> int:
        return self.action

    def observe_partner_action(self, partner_action) -> None:
        self.partner_actions.append(np.array(partner_action))


def one_hot_policy(action: int, num_actions: int = NUM_ACTIONS) -> ConstantPolicy:
    """A sub-policy that always takes ``action``."""
    return ConstantPolicy([1.0 if a == action else 0.0 for a in range(num_actions)])
