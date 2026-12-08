"""Unit tests for scripts/evaluate.py.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_evaluate.py
"""

import json

import pytest

from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder
from adhoc_teamwork.ensemble.weighting_network import WeightingNetwork
from adhoc_teamwork.policies.networks import ActorCritic
from adhoc_teamwork.population.policy_pool import PolicyPool
from adhoc_teamwork.scripts import evaluate


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Evaluates untrained networks; returns the output folder."""
    pool = PolicyPool()
    for k in range(3):
        pool.add(f"policy_{k}", ActorCritic(24, 6, hidden_size=8))
    pool.save(str(tmp_path / "population"))
    networks = (TrajectoryEncoder(24, 6), WeightingNetwork(16, 2), ["policy_0", "policy_1"])
    monkeypatch.setattr(evaluate, "load_ensemble_checkpoint", lambda path: networks)

    def _run(*extra):
        out = tmp_path / "out"
        evaluate.main(
            [
                "--population",
                str(tmp_path / "population"),
                "--out",
                str(out),
                "--horizon",
                "5",
                "--n-episodes-per-partner",
                "1",
                *extra,
            ]
        )
        return out

    return _run


def test_every_method_is_summarized_and_plotted(run):
    out = run()
    results = json.loads((out / "results.json").read_text())
    assert set(results) == {"self_play", "static_ensemble", "policy_selection", "adaptive_ensemble"}
    assert all(r["n"] == 3 for r in results.values()), "three scripted partners"
    assert (out / "method_comparison.png").exists() and (out / "weight_trajectory.png").exists()


def test_a_held_out_population_member_can_be_added(run):
    results = json.loads((run("--held-out-policy", "policy_2") / "results.json").read_text())
    assert all(r["n"] == 4 for r in results.values())
