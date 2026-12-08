"""Unit tests for scripts/blending_stats.py. The measuring it calls is tested in
unit/evaluation/test_blending.py.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_blending_stats.py
"""

import json

import pytest

from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder
from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting
from adhoc_teamwork.population.policy_pool import PolicyPool
from adhoc_teamwork.scripts import blending_stats
from adhoc_teamwork.tests.helpers import TargetActionEnv, one_hot_policy

ROWS = [
    {"run": 0, "partner": "bias1_mid", "position": 0, "mean_top_weight": 0.4},
    {"run": 0, "partner": "bias1_mid", "position": 1, "mean_top_weight": 0.8},
]


def _write(tmp_path):
    path = tmp_path / "blending.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in ROWS))
    return str(path)


def test_arguments_have_defaults():
    args = blending_stats.parse_args(["--layout", "l", "--population", "p", "--out", "o"])
    assert args.run_seeds == [0, 1, 2] and args.episodes == 4 and args.partners is None


def test_rows_are_read_back(tmp_path):
    assert blending_stats.read_rows(_write(tmp_path)) == ROWS
    assert blending_stats.read_rows(str(tmp_path / "none.jsonl")) == []


def test_finished_cells_are_recognized(tmp_path):
    assert blending_stats.finished_cells(_write(tmp_path)) == {(0, "bias1_mid", 0), (0, "bias1_mid", 1)}


def test_statistics_are_averaged_without_the_cell_keys():
    means = blending_stats.mean_statistics(ROWS)
    assert list(means) == ["mean_top_weight"] and abs(means["mean_top_weight"] - 0.6) < 1e-9


# --- main, with stand-ins for the policies and the kitchen -----------------------


@pytest.fixture
def stand_ins(monkeypatch):
    """Fake policies and environment; returns the (run, partner, position) cells that get measured."""
    measured = []

    def fake_load(paths, layout, pool_root=None, device=None):
        pool = PolicyPool()
        for name in paths:
            pool.add(name, one_hot_policy(0))
        return pool

    def fake_statistics(vec_env, ego, partner, position, seed):
        measured.append((seed, position))
        return {"mean_top_weight": 0.5}

    monkeypatch.setattr(blending_stats, "load_pool", fake_load)
    monkeypatch.setattr(blending_stats, "blending_statistics", fake_statistics)
    monkeypatch.setattr(blending_stats, "make_overcooked_env", lambda layout: TargetActionEnv())
    monkeypatch.setattr(blending_stats, "benchmark_partner_paths", lambda layout: {"bias1_mid": "", "bias2_mid": ""})
    monkeypatch.setattr(blending_stats.experiment, "population_paths", lambda *args: {"m0": "", "m1": ""})
    networks = (TrajectoryEncoder(4, 3), ConstantWeighting(2), ["m0", "m1"])
    monkeypatch.setattr(blending_stats, "load_ensemble_checkpoint", lambda path, device: networks)
    return measured


def _main(out, *extra):
    blending_stats.main(["--layout", "l", "--population", "p", "--out", str(out), "--run-seeds", "0", "1", *extra])


def test_every_run_partner_and_seat_is_measured(stand_ins, tmp_path, capsys):
    _main(tmp_path / "b.jsonl")
    assert len(stand_ins) == 2 * 2 * 2
    assert {seed for seed, _ in stand_ins} == {7, 1007}, "each run has its own seed"
    assert "mean_top_weight" in capsys.readouterr().out.splitlines()[-1]


def test_finished_cells_are_not_measured_again(stand_ins, tmp_path, capsys):
    _main(tmp_path / "b.jsonl")
    _main(tmp_path / "b.jsonl")
    assert len(stand_ins) == 8
    capsys.readouterr()


def test_partners_can_be_chosen(stand_ins, tmp_path, capsys):
    _main(tmp_path / "b.jsonl", "--partners", "bias2_mid")
    assert {row["partner"] for row in blending_stats.read_rows(str(tmp_path / "b.jsonl"))} == {"bias2_mid"}
    capsys.readouterr()
