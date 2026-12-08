"""Unit tests for training/action_rules.py.

Usage:
    pytest adhoc_teamwork/tests/unit/training/test_action_rules.py
"""

import math

import pytest
import torch

from adhoc_teamwork.ensemble.adaptive_ensemble_agent import mix
from adhoc_teamwork.training.action_rules import ACTION_RULES, choose_actions, tempered_distribution


@pytest.fixture
def inputs():
    """(weight logits (64, 3), sub-policy distributions (64, 3, 5)); action 4 is illegal."""
    torch.manual_seed(0)
    logits = torch.randn(64, 3, requires_grad=True)
    sub_probs = torch.softmax(torch.randn(64, 3, 5), dim=-1)
    sub_probs[:, :, 4] = 0.0
    return logits, sub_probs / sub_probs.sum(-1, keepdim=True)


def _log_std(value=0.5):
    return torch.full((3,), math.log(value), requires_grad=True)


def _mixture(n=64, num_actions=6, seed=0):
    """Mixture probabilities with some illegal (zero-probability) actions."""
    probs = torch.rand(n, num_actions, generator=torch.Generator().manual_seed(seed))
    probs[::2, 0] = 0.0
    return probs / probs.sum(dim=-1, keepdim=True)


# --- every rule ------------------------------------------------------------------


@pytest.mark.parametrize("rule", ACTION_RULES)
def test_one_action_and_one_log_probability_per_episode(rule, inputs):
    actions, log_prob = choose_actions(rule, *inputs, _log_std())
    assert actions.shape == log_prob.shape == (64,)


@pytest.mark.parametrize("rule", ACTION_RULES)
def test_illegal_actions_are_never_chosen(rule, inputs):
    actions, _ = choose_actions(rule, *inputs, _log_std())
    assert (actions != 4).all()


@pytest.mark.parametrize("rule", ACTION_RULES)
def test_gradients_reach_the_weight_logits(rule, inputs):
    logits, sub_probs = inputs
    choose_actions(rule, logits, sub_probs, _log_std())[1].sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_unknown_rules_are_rejected(inputs):
    with pytest.raises(ValueError):
        choose_actions("vote", *inputs)


# --- sample ----------------------------------------------------------------------


def test_sample_reports_the_mixtures_log_probability(inputs):
    logits, sub_probs = inputs
    actions, log_prob = choose_actions("sample", logits, sub_probs)
    combined = mix(torch.softmax(logits, -1), sub_probs)
    assert torch.allclose(log_prob.exp(), combined.gather(1, actions.unsqueeze(1)).squeeze(1))


def test_sample_follows_the_mixture():
    torch.manual_seed(0)
    logits = torch.zeros(4000, 2)  # equal weights
    sub_probs = torch.tensor([[1.0, 0.0], [0.5, 0.5]]).expand(4000, 2, 2)
    actions, _ = choose_actions("sample", logits, sub_probs)
    assert abs(actions.float().mean() - 0.25) < 0.03


# --- argmax ----------------------------------------------------------------------


def test_argmax_without_noise_takes_the_mixtures_most_probable_action(inputs):
    logits, sub_probs = inputs
    actions, _ = choose_actions("argmax", logits, sub_probs, torch.full((3,), -30.0))
    assert torch.equal(actions, mix(torch.softmax(logits, -1), sub_probs).argmax(-1))


def test_argmax_also_trains_the_noise_scale(inputs):
    log_std = _log_std()
    choose_actions("argmax", *inputs, log_std)[1].sum().backward()
    assert log_std.grad.abs().sum() > 0


# --- select ----------------------------------------------------------------------


def test_select_argmax_acts_with_the_selected_sub_policy(inputs):
    logits, sub_probs = inputs
    certain = torch.full_like(logits, -30.0)
    certain[:, 1] = 30.0  # always select sub-policy 1
    actions, log_prob = choose_actions("select_argmax", certain, sub_probs)
    assert torch.equal(actions, sub_probs[:, 1].argmax(-1))
    assert torch.allclose(log_prob, torch.zeros(64), atol=1e-6)


def test_select_reports_the_selected_weights_log_probability():
    weights = torch.tensor([[0.7, 0.3]]).expand(200, 2)
    sub_probs = torch.eye(2).expand(200, 2, 2)  # sub-policy k takes action k, so the action names it
    actions, log_prob = choose_actions("select", weights.log(), sub_probs)
    assert torch.allclose(log_prob.exp(), weights.gather(1, actions.unsqueeze(1)).squeeze(1))


# --- temperature -----------------------------------------------------------------


def test_temperature_one_is_exactly_the_mixture():
    combined = _mixture()
    probs, log_probs = tempered_distribution(combined, 1.0)
    assert torch.equal(probs, combined), "so old runs reproduce exactly"
    assert torch.equal(log_probs, combined.clamp_min(1e-8).log())


def test_the_general_formula_agrees_at_temperature_one():
    combined = _mixture()
    probs, _ = tempered_distribution(combined, 1.0 + 1e-7)
    assert torch.allclose(probs, combined, atol=1e-5)


def test_temperature_one_half_squares_the_probabilities():
    combined = _mixture()
    probs, log_probs = tempered_distribution(combined, 0.5)
    squared = combined**2
    assert torch.allclose(probs, squared / squared.sum(dim=-1, keepdim=True), atol=1e-6)
    assert torch.allclose(log_probs.exp(), probs)


@pytest.mark.parametrize("temperature", [1.0, 0.5, 0.01])
def test_illegal_actions_stay_impossible_at_every_temperature(temperature):
    combined = _mixture(seed=1)
    assert (tempered_distribution(combined, temperature)[0][combined == 0] == 0).all()


def test_lower_temperatures_concentrate_on_the_most_probable_action():
    combined = _mixture(seed=1)
    combined[torch.arange(64), torch.arange(64) % 5 + 1] += 0.5  # a clear best action, never a near-tie
    combined = combined / combined.sum(dim=-1, keepdim=True)
    best = combined.argmax(dim=-1, keepdim=True)
    mass = [tempered_distribution(combined, t)[0].gather(1, best).squeeze(1) for t in (1.0, 0.5, 0.1, 0.01)]
    assert all((colder >= warmer - 1e-6).all() for warmer, colder in zip(mass, mass[1:]))
    assert mass[-1].min() > 0.99


def test_tempered_gradients_are_finite():
    combined = _mixture().requires_grad_(True)
    _, log_probs = tempered_distribution(combined, 0.5)
    log_probs.gather(1, combined.argmax(dim=-1, keepdim=True)).sum().backward()
    assert torch.isfinite(combined.grad).all() and combined.grad.abs().sum() > 0


@pytest.mark.parametrize("temperature", [0.0, -1.0])
def test_temperature_must_be_positive(temperature):
    with pytest.raises(ValueError):
        tempered_distribution(_mixture(), temperature)


def test_anneal_uses_the_temperature_and_sample_ignores_it():
    logits = torch.zeros(500, 1)
    sub_probs = torch.tensor([0.6, 0.4]).expand(500, 1, 2)
    torch.manual_seed(0)
    cold, _ = choose_actions("anneal", logits, sub_probs, temperature=0.01)
    plain, _ = choose_actions("sample", logits, sub_probs, temperature=0.01)
    assert (cold == 0).all() and 0.3 < plain.float().mean() < 0.5
