"""Fixed-weight baselines: the same frozen sub-policies as the adaptive ensemble,
combined with weights that never change based on the partner (Section 4: "compare
the adaptive ensemble against self-play, static ensembles, and policy-selection
baselines").

* :class:`StaticEnsembleAgent` with uniform weights isolates how much of the adaptive
  ensemble's benefit comes from learning weights at all, as opposed to averaging
  over a diverse population.
* With weights learned by ``training/evolve_static_weights.py``, it isolates how
  much comes from *adapting* them, as opposed to favoring the better sub-policies.
* :class:`VoteEnsembleAgent` replaces averaging by a majority vote.

Usage:
    uniform = StaticEnsembleAgent(sub_policies, argmax_actions=True)
    learned = StaticEnsembleAgent(sub_policies, weights=np.array([0.7, 0.2, 0.1]))
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from adhoc_teamwork.ensemble.adaptive_ensemble_agent import mix, sub_policy_probs
from adhoc_teamwork.policies.agent_api import TorchPolicyAgent


class StaticEnsembleAgent(TorchPolicyAgent):
    """Acts with the weighted mixture of its sub-policies, at weights that never change.

    ``weights``: (K,), uniform by default. A (B, K) array instead gives each of B
    parallel episodes its own weights, which is how many candidate weight vectors
    are scored in one batch (``training/evolve_static_weights.py``).
    """

    def __init__(
        self,
        sub_policies,
        weights: Optional[np.ndarray] = None,
        device: torch.device = torch.device("cpu"),
        argmax_actions: bool = False,
    ):
        super().__init__(device, argmax_actions)
        self.sub_policies = sub_policies
        self.weights = (
            weights if weights is not None else np.full(len(sub_policies), 1.0 / len(sub_policies), dtype=np.float32)
        )
        assert np.shape(self.weights)[-1] == len(sub_policies), "need one weight per sub-policy"
        self._weights_t = torch.as_tensor(self.weights, dtype=torch.float32, device=device).reshape(
            -1, len(sub_policies)
        )

    def reset(self, batch_size: int = 1) -> None:
        """Start ``batch_size`` new episodes."""
        self._sub_rnn_states = [p.initial_state(batch_size, self.device) for p in self.sub_policies]

    def _forward_probs(self, obs_t, available_t):
        sub_probs = sub_policy_probs(self.sub_policies, self._sub_rnn_states, obs_t, available_t)
        return mix(self._weights_t.expand(obs_t.shape[0], -1), sub_probs)


class VoteEnsembleAgent(StaticEnsembleAgent):
    """Each member votes for its most probable action and the agent takes the
    action with the most votes, breaking ties by the members' mean probability.

    Compared with the argmax of the averaged distribution, this ignores how
    confident each member is, which tests whether that argmax gains by acting
    like a vote.
    """

    def __init__(self, sub_policies, device: torch.device = torch.device("cpu")):
        super().__init__(sub_policies, device=device, argmax_actions=True)

    def _forward_probs(self, obs_t, available_t):
        sub_probs = sub_policy_probs(self.sub_policies, self._sub_rnn_states, obs_t, available_t)
        votes = torch.nn.functional.one_hot(sub_probs.argmax(dim=-1), sub_probs.shape[-1]).sum(dim=1).float()
        # Vote counts differ by at least 1 and half a mean probability is at most
        # 0.5, so this only decides ties.
        scores = votes + 0.5 * sub_probs.mean(dim=1)
        return scores / scores.sum(dim=-1, keepdim=True)
