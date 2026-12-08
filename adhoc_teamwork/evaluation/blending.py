"""How concentrated the ensemble's weights are, and how often blending matters.

The ensemble (the most probable action of the weighted mixture) and policy
selection (the top-weighted member's own action) differ exactly on the steps where
the blended action is not the top member's. Counting those steps says how much
"blending" there is in practice, even when one member holds most of the weight.

Usage:
    ego = RecordingEnsembleAgent(members, encoder, weighting_net, argmax_actions=True)
    stats = blending_statistics(vec_env, ego, partner, position=0, seed=7)
    stats["share_steps_blend_overrides_top_member"]
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from adhoc_teamwork.ensemble.adaptive_ensemble_agent import RecordingEnsembleAgent
from adhoc_teamwork.envs.vec_env import VecEnv
from adhoc_teamwork.policies.agent_api import Agent


def effective_members(weights: torch.Tensor) -> torch.Tensor:
    """exp(entropy) of each row of (n, K) weights: K if uniform, 1 if one-hot."""
    entropy = -(weights * torch.log(weights.clamp_min(1e-12))).sum(dim=-1)
    return torch.exp(entropy)


def top_member_actions(weights: torch.Tensor, sub_probs: torch.Tensor) -> np.ndarray:
    """What the top-weighted member alone would do: (n, K), (n, K, A) -> (n,)."""
    top = weights.argmax(dim=-1)
    return sub_probs[torch.arange(len(top)), top].argmax(dim=-1).cpu().numpy()


def summarize_steps(
    top_weight: List[np.ndarray], effective: List[np.ndarray], overridden: List[np.ndarray], returns: np.ndarray
) -> Dict[str, float]:
    """Averages over steps and episodes; each list holds one (n,) array per step."""
    top, members, override = np.stack(top_weight), np.stack(effective), np.stack(overridden)
    return {
        "mean_top_weight": float(top.mean()),
        "share_steps_top_weight_over_0.9": float((top > 0.9).mean()),
        "share_steps_top_weight_under_0.5": float((top < 0.5).mean()),
        "mean_effective_members": float(members.mean()),
        "share_steps_blend_overrides_top_member": float(override.mean()),
        "mean_return": float(returns.mean()),
    }


def blending_statistics(
    vec_env: VecEnv, ego: RecordingEnsembleAgent, partner: Agent, position: int, seed: int
) -> Dict[str, float]:
    """Play ``vec_env.n`` episodes with ``ego`` in player ``position`` and summarize its weights."""
    agents = [ego, partner] if position == 0 else [partner, ego]
    for agent in agents:
        agent.reset(batch_size=vec_env.n)
    obs, legal = vec_env.reset(seed=seed)
    torch.manual_seed(seed)  # after reset: some envs reseed the global RNGs there
    np.random.seed(seed)
    top_weight, effective, overridden, returns = [], [], [], np.zeros(vec_env.n)
    while True:
        actions = np.stack([agents[i].act_batch(obs[:, i], available_actions=legal[:, i]) for i in range(2)], axis=1)
        weights, sub_probs = ego.last_weights_t, ego.last_sub_probs
        top_weight.append(weights.max(dim=-1).values.cpu().numpy())
        effective.append(effective_members(weights).cpu().numpy())
        overridden.append(actions[:, position] != top_member_actions(weights, sub_probs))
        step = vec_env.step(actions)
        agents[0].observe_partner_action(actions[:, 1])
        agents[1].observe_partner_action(actions[:, 0])
        returns += step.team_rewards
        obs, legal = step.obs, step.legal
        if step.dones.all():
            break
    return summarize_steps(top_weight, effective, overridden, returns)
