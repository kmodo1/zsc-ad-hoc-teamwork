"""How the ensemble turns its weights into an action while it trains.

The ensemble is trained acting the way it will be evaluated, with just enough
randomness for a policy gradient. Each rule matches one evaluation method:

=================  ============================================  =========================
rule               random choice during training                 evaluated as
=================  ============================================  =========================
``sample``         an action from the mixture                    adaptive_ensemble
``anneal``         an action from the mixture sharpened by a     adaptive_ensemble_argmax
                   temperature that falls during training
``argmax``         Gaussian noise on the weight logits           adaptive_ensemble_argmax
``select``         one sub-policy, then an action from it        policy_selection
``select_argmax``  one sub-policy, then its top action           policy_selection_argmax
=================  ============================================  =========================

Usage:
    from adhoc_teamwork.training.action_rules import choose_actions

    actions, log_prob = choose_actions("sample", weight_logits, sub_policy_probs)
    loss = -(advantage * log_prob).mean()  # gradients reach the weight logits
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from adhoc_teamwork.ensemble.adaptive_ensemble_agent import mix

ACTION_RULES = ("sample", "argmax", "select", "select_argmax", "anneal")


def tempered_distribution(combined: torch.Tensor, temperature: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """The behavior policy at ``temperature``: (probabilities, log-probabilities)
    of softmax(log(combined) / temperature), both (n, A) and differentiable in
    ``combined``. Actions the mixture gives zero probability keep zero.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if temperature == 1.0:  # the mixture itself, with no renormalization rounding
        return combined, combined.clamp_min(1e-8).log()
    logits = combined.clamp_min(1e-8).log() / temperature
    # Illegal actions have probability exactly 0 in the mixture; keep them impossible.
    log_probs = torch.log_softmax(logits.masked_fill(combined <= 0, float("-inf")), dim=-1)
    return log_probs.exp(), log_probs


def _sample_from_mixture(
    weights: torch.Tensor, sub_probs: torch.Tensor, temperature: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``sample`` and ``anneal``: draw an action from the (tempered) mixture."""
    probs, log_probs = tempered_distribution(mix(weights, sub_probs), temperature)
    actions = torch.multinomial(probs.detach(), 1).squeeze(-1)
    return actions, log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)


def _argmax_with_noisy_weights(
    logits: torch.Tensor, sub_probs: torch.Tensor, log_std: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``argmax``: the action is a deterministic function of the noisy weights, as it
    is at evaluation without the noise, so the random choice is the weights themselves."""
    std = log_std.exp().expand_as(logits)
    noisy = logits.detach() + std.detach() * torch.randn_like(logits)
    log_prob = torch.distributions.Normal(logits, std).log_prob(noisy).sum(dim=-1)
    return mix(torch.softmax(noisy, dim=-1), sub_probs).argmax(dim=-1), log_prob


def _act_as_one_sub_policy(
    weights: torch.Tensor, sub_probs: torch.Tensor, argmax: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``select`` and ``select_argmax``: draw one sub-policy with probability equal to
    its weight and act with it. The random choice is which sub-policy."""
    batch = torch.arange(weights.shape[0], device=weights.device)
    selected = torch.multinomial(weights.detach(), 1).squeeze(-1)
    chosen = sub_probs[batch, selected]
    actions = chosen.argmax(dim=-1) if argmax else torch.multinomial(chosen, 1).squeeze(-1)
    return actions, weights[batch, selected].clamp_min(1e-8).log()


def choose_actions(
    rule: str,
    logits: torch.Tensor,
    sub_probs: torch.Tensor,
    log_std: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Act by ``rule`` (see the module docstring).

    Args:
        rule: one of :data:`ACTION_RULES`.
        logits: weight logits, (B, K).
        sub_probs: the sub-policies' action distributions, (B, K, A).
        log_std: log standard deviation of the weight noise, (K,); ``argmax`` only.
        temperature: ``anneal`` only.

    Returns (actions (B,), log-probability (B,) of the random choice that was
    made). The latter is differentiable in ``logits`` and ``log_std``.
    """
    weights = torch.softmax(logits, dim=-1)
    if rule in ("sample", "anneal"):
        return _sample_from_mixture(weights, sub_probs, temperature if rule == "anneal" else 1.0)
    if rule == "argmax":
        return _argmax_with_noisy_weights(logits, sub_probs, log_std)
    if rule in ("select", "select_argmax"):
        return _act_as_one_sub_policy(weights, sub_probs, argmax=rule == "select_argmax")
    raise ValueError(f"unknown action rule {rule!r}; choose from {ACTION_RULES}")
