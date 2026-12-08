"""Unit tests for scripts/evolve_static_weights.py.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_evolve_static_weights.py
"""

import json

import numpy as np
import pytest

from adhoc_teamwork.population.policy_pool import PolicyPool
from adhoc_teamwork.scripts import evolve_static_weights as script
from adhoc_teamwork.tests.helpers import FixedActionAgent, TargetActionEnv, one_hot_policy
from adhoc_teamwork.training.evolve_static_weights import EvolutionConfig
from adhoc_teamwork.training.setup import TrainingSetup


@pytest.fixture
def setup(monkeypatch):
    pool = PolicyPool()
    for k in range(2):
        pool.add(f"m{k}", one_hot_policy(k))
    made = TrainingSetup(
        lambda: TargetActionEnv(target_action=1, horizon=3), pool, lambda rng: FixedActionAgent(0), 1.0
    )
    calls = []
    monkeypatch.setattr(script, "make_gridworld_setup", lambda *args: calls.append(("gridworld", args)) or made)
    monkeypatch.setattr(script, "make_overcooked_setup", lambda *args: calls.append(("overcooked", args)) or made)
    return calls


SMALL = [
    "--n-generations",
    "2",
    "--candidates",
    "4",
    "--episodes-per-candidate",
    "2",
    "--partners-per-generation",
    "1",
    "--quiet",
]


def test_defaults_are_the_configs_defaults():
    args = script.parse_args(["--population", "p", "--out", "o"])
    cfg = EvolutionConfig()
    assert (args.n_generations, args.candidates, args.episodes_per_candidate) == (
        cfg.n_generations,
        cfg.candidates,
        cfg.episodes_per_candidate,
    )


def test_only_known_action_rules_are_accepted(capsys):
    with pytest.raises(SystemExit):
        script.parse_args(["--population", "p", "--out", "o", "--action-rule", "vote"])
    capsys.readouterr()


def test_the_result_names_the_members_the_weights_belong_to(setup, tmp_path):
    pytest.importorskip("cma")
    script.main(["--population", "p", "--out", str(tmp_path), "--action-rule", "argmax", *SMALL])
    result = json.loads((tmp_path / "weights.json").read_text())
    assert result["members"] == ["m0", "m1"] and result["action_rule"] == "argmax" and result["generations"] == 2
    assert np.isclose(sum(result["weights"]), 1.0)


def test_the_arguments_and_the_progress_are_saved(setup, tmp_path):
    pytest.importorskip("cma")
    script.main(["--population", "p", "--out", str(tmp_path), *SMALL])
    assert json.loads((tmp_path / "config.json").read_text())["candidates"] == 4
    assert len(json.loads((tmp_path / "state.json").read_text())["scores"]) == 2


@pytest.mark.parametrize("env", ["gridworld", "overcooked"])
def test_each_environment_uses_its_own_setup(setup, tmp_path, env):
    pytest.importorskip("cma")
    script.main(["--env", env, "--population", "p", "--out", str(tmp_path), *SMALL])
    assert [kind for kind, _ in setup] == [env]
