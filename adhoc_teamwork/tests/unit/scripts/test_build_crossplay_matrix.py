"""Unit tests for scripts/build_crossplay_matrix.py.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_build_crossplay_matrix.py
"""

import json

import numpy as np

from adhoc_teamwork.policies.networks import ActorCritic
from adhoc_teamwork.population.policy_pool import PolicyPool
from adhoc_teamwork.scripts import build_crossplay_matrix


def test_arguments_have_defaults():
    args = build_crossplay_matrix.parse_args([])
    assert args.env == "gridworld" and args.horizon is None and args.n_episodes == 5


def test_the_matrix_its_plot_and_the_gap_are_written(tmp_path):
    pool = PolicyPool()
    for k in range(2):
        pool.add(f"policy_{k}", ActorCritic(24, 6, hidden_size=8))
    pool.save(str(tmp_path / "population"))
    out = tmp_path / "crossplay"
    build_crossplay_matrix.main(
        ["--population", str(tmp_path / "population"), "--out", str(out), "--horizon", "5", "--n-episodes", "1"]
    )
    saved = np.load(out / "matrix.npz")
    assert saved["matrix"].shape == (2, 2) and saved["names"].tolist() == ["policy_0", "policy_1"]
    assert (out / "crossplay_matrix.png").exists()
    assert set(json.loads((out / "self_play_vs_cross_play_gap.json").read_text())) == {
        "self_play_mean",
        "cross_play_mean",
        "gap",
    }
