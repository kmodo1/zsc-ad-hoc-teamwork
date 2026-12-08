"""Unit tests for scripts/run_ablation.py.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_run_ablation.py
"""

import json

from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder
from adhoc_teamwork.ensemble.weighting_network import WeightingNetwork
from adhoc_teamwork.policies.networks import ActorCritic
from adhoc_teamwork.population.policy_pool import PolicyPool
from adhoc_teamwork.scripts import run_ablation


def test_arguments_have_defaults():
    assert run_ablation.parse_args([]).n_episodes_per_partner == 5


def test_both_variants_are_summarized_and_plotted(tmp_path, monkeypatch):
    pool = PolicyPool()
    for k in range(2):
        pool.add(f"policy_{k}", ActorCritic(24, 6, hidden_size=8))
    pool.save(str(tmp_path / "population"))
    networks = (TrajectoryEncoder(24, 6), WeightingNetwork(16, 2), ["policy_0", "policy_1"])
    monkeypatch.setattr(run_ablation, "load_ensemble_checkpoint", lambda path: networks)
    out = tmp_path / "out"
    run_ablation.main(
        [
            "--population",
            str(tmp_path / "population"),
            "--out",
            str(out),
            "--horizon",
            "5",
            "--n-episodes-per-partner",
            "1",
        ]
    )
    assert set(json.loads((out / "results.json").read_text())) == {"adaptive_weighting", "uniform_weighting"}
    assert (out / "ablation.png").exists()
