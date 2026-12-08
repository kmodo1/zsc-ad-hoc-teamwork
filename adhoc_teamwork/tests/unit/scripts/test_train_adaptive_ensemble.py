"""Unit tests for scripts/train_adaptive_ensemble.py.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_train_adaptive_ensemble.py
"""

import json

import pytest

from adhoc_teamwork.ensemble.checkpoint import load_ensemble_checkpoint
from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting
from adhoc_teamwork.policies.networks import ActorCritic
from adhoc_teamwork.population.policy_pool import PolicyPool
from adhoc_teamwork.scripts import train_adaptive_ensemble as script
from adhoc_teamwork.training.action_rules import ACTION_RULES


@pytest.mark.parametrize(
    "ablation, partner_actions, memory",
    [("none", True, True), ("static", True, True), ("no_partner_action", False, True), ("memoryless", False, False)],
)
def test_ablations_set_the_encoders_flags(ablation, partner_actions, memory):
    assert script.encoder_options(ablation) == {"use_partner_actions": partner_actions, "use_memory": memory}


def test_optimization_settings_come_from_the_command_line():
    args = script.parse_args(
        ["--lr", "0.5", "--advantage", "actor_critic", "--action-rule", "anneal", "--temperature-end", "0.2"]
    )
    cfg = script.train_config(args, reward_scale=20.0)
    assert (cfg.lr, cfg.advantage, cfg.action_rule, cfg.temperature_end, cfg.reward_scale) == (
        0.5,
        "actor_critic",
        "anneal",
        0.2,
        20.0,
    )


@pytest.mark.parametrize("rule", ACTION_RULES)
def test_every_action_rule_can_be_chosen(rule):
    assert script.parse_args(["--action-rule", rule]).action_rule == rule


@pytest.fixture
def population(tmp_path):
    pool = PolicyPool()
    for k in range(3):
        pool.add(f"policy_{k}", ActorCritic(24, 6, hidden_size=8))
    pool.save(str(tmp_path / "population"))
    return str(tmp_path / "population")


def _train(population, out, *extra):
    small = ["--horizon", "5", "--n-iterations", "1", "--episodes-per-iteration", "1", "--quiet"]
    script.main(["--population", population, "--out", str(out), *small, *extra])


def test_training_writes_a_loadable_checkpoint(population, tmp_path):
    _train(population, tmp_path / "run")
    encoder, weighting, members = load_ensemble_checkpoint(str(tmp_path / "run" / "ensemble.pt"))
    assert members == ["policy_0", "policy_1", "policy_2"] and weighting.num_policies == 3 and encoder.obs_dim == 24


def test_training_writes_its_settings_and_curves(population, tmp_path):
    _train(population, tmp_path / "run")
    assert json.loads((tmp_path / "run" / "config.json").read_text())["horizon"] == 5
    assert len(json.loads((tmp_path / "run" / "train_stats.json").read_text())["returns"]) == 1
    assert len((tmp_path / "run" / "train_returns.txt").read_text().splitlines()) == 1


def test_part_of_a_population_can_be_used(population, tmp_path):
    _train(population, tmp_path / "run", "--held-in", "policy_2", "policy_0")
    _, weighting, members = load_ensemble_checkpoint(str(tmp_path / "run" / "ensemble.pt"))
    assert members == ["policy_2", "policy_0"] and weighting.num_policies == 2


def test_static_weights_are_saved_as_such(population, tmp_path):
    _train(population, tmp_path / "run", "--encoder-ablation", "static", "--advantage", "actor_critic")
    assert isinstance(load_ensemble_checkpoint(str(tmp_path / "run" / "ensemble.pt"))[1], ConstantWeighting)


def test_ablations_are_saved_with_the_checkpoint(population, tmp_path):
    _train(population, tmp_path / "run", "--encoder-ablation", "memoryless")
    encoder, _, _ = load_ensemble_checkpoint(str(tmp_path / "run" / "ensemble.pt"))
    assert not encoder.use_memory and not encoder.use_partner_actions
