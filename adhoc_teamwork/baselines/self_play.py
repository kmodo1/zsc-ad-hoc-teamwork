"""Self-play / single-policy baselines (Section 4: "Our baselines will be
algorithms such as: ... Multi-Agent Proximal Policy Optimization (Yu et al.,
2022), a general non-ZSC MARL algorithm that we can use as a baseline for
all performances").

There is no separate algorithm here: a self-play baseline *is* exactly one
member of the trained population (``population/policy_pool.py``), wrapped
for inference with :class:`NNAgent` and evaluated zero-shot against a
partner it never trained with. Our self-play PPO trainer already is a
(decentralized-critic) MAPPO-style algorithm, so the "self-play" and
"single-policy MAPPO" baselines from the proposal coincide on the gridworld.
On real Overcooked, the MAPPO baseline is ZSC-Eval's own trained agents
(``experiment.baseline_paths``).

Usage:
    agent = self_play_baseline_agent(pool["policy_0"])
"""

from __future__ import annotations

import torch

from adhoc_teamwork.policies.networks import ActorCritic
from adhoc_teamwork.policies.nn_agent import NNAgent


def self_play_baseline_agent(policy: ActorCritic, device: torch.device = torch.device("cpu")) -> NNAgent:
    """One population member, acting on its own."""
    return NNAgent(policy, device=device)
