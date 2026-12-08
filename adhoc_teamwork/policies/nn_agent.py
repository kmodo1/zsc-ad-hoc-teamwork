"""Wraps a trained policy network for inference, implementing the common
:class:`Agent` interface. Works with anything exposing ``initial_state`` and
``action_probs``: our :class:`ActorCritic` or a ZSC-Eval actor via
:class:`~adhoc_teamwork.policies.zsceval_policy.ZSCEvalPolicy`.

Usage:
    agent = NNAgent(policy, argmax_actions=True)
    agent.reset()
    action = agent.act(obs)
"""

from __future__ import annotations

import torch

from adhoc_teamwork.policies.agent_api import TorchPolicyAgent


class NNAgent(TorchPolicyAgent):
    """One policy, acting on its own."""

    def __init__(self, policy, device: torch.device = torch.device("cpu"), argmax_actions: bool = False):
        super().__init__(device, argmax_actions)
        self.policy = policy
        self.rnn_state = None

    def reset(self, batch_size: int = 1) -> None:
        """Start ``batch_size`` new episodes."""
        self.rnn_state = self.policy.initial_state(batch_size, self.device)

    def _forward_probs(self, obs_t, available_t):
        probs, self.rnn_state = self.policy.action_probs(obs_t, self.rnn_state, available_t)
        return probs
