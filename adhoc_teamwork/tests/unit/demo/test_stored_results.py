"""Unit tests for demo/stored_results.py, on small result files.

Usage:
    pytest adhoc_teamwork/tests/unit/demo/test_stored_results.py
"""

import json
import os

import pytest

from adhoc_teamwork.demo.stored_results import (
    best_existing_agent,
    existing_agent_scores,
    mean,
    read_cells,
    stored_results,
)

CELL = ("bias1_mid", 0)


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for method, partner, position, returns in rows:
            f.write(json.dumps({"method": method, "partner": partner, "position": position, "returns": returns}) + "\n")


@pytest.fixture
def scratch(tmp_path):
    layout = tmp_path / "runs" / "lay"
    _write(
        str(layout / "pop" / "population_eval" / "results.jsonl"),
        [
            ("static_ensemble_argmax", "bias1_mid", 0, [10.0, 30.0]),
            ("static_ensemble_argmax", "bias2_mid", 0, [40.0]),
            ("static_ensemble_argmax", "cole_s25_1", 0, [999.0]),
            ("subargmax_hsp1_w1", "bias1_mid", 0, [50.0]),
            ("subargmax_hsp2_w1", "bias1_mid", 0, [70.0]),
            ("sub_hsp1_w1", "bias1_mid", 0, [999.0]),
        ],
    )
    for seed, value in ((0, 80.0), (1, 100.0)):
        _write(
            str(layout / "pop" / "arm" / f"seed{seed}" / "eval" / "results.jsonl"),
            [
                ("adaptive_ensemble_argmax", "bias1_mid", 0, [value]),
                ("learned_static_ensemble_argmax", "bias1_mid", 0, [value / 2]),
            ],
        )
    _write(
        str(layout / "baselines_argmax" / "results.jsonl"),
        [
            ("fcp_s36_1", "bias1_mid", 0, [60.0]),
            ("fcp_s36_2", "bias1_mid", 0, [90.0]),
            ("mep_s36_1", "bias1_mid", 0, [85.0]),
        ],
    )
    return str(tmp_path)


def _stored(scratch, **kwargs):
    options = dict(layout="lay", population="pop", arm="arm", partner="bias1_mid", position=0, argmax=True)
    return stored_results(scratch, **{**options, **kwargs})


def test_mean():
    assert mean([1.0, 3.0]) == 2.0


def test_cells_average_episodes_and_keep_only_biased_partners(scratch):
    cells = read_cells(os.path.join(scratch, "runs", "lay", "pop", "population_eval", "results.jsonl"))
    assert cells["static_ensemble_argmax"] == {("bias1_mid", 0): 20.0, ("bias2_mid", 0): 40.0}


def test_a_missing_file_has_no_cells(tmp_path):
    assert read_cells(str(tmp_path / "none.jsonl")) == {}


def test_existing_agents_are_read_for_one_action_rule(scratch):
    assert set(existing_agent_scores(scratch, "lay", argmax=True)) == {"fcp_s36_1", "fcp_s36_2", "mep_s36_1"}
    assert existing_agent_scores(scratch, "lay", argmax=False) == {}


def test_the_best_existing_agent_is_chosen_per_cell(scratch):
    existing = existing_agent_scores(scratch, "lay", argmax=True)
    assert best_existing_agent(existing, CELL) == "fcp_s36_2"
    assert best_existing_agent(existing, ("bias9_mid", 1)) is None


def test_our_agent_is_averaged_over_training_runs(scratch):
    reference = _stored(scratch)
    assert reference["runs"] == 2
    assert reference["pair_adaptive"] == 90.0 and reference["pair_fixed"] == 20.0
    assert reference["all_fixed"] == 30.0


def test_context_for_the_same_partner_and_seat(scratch):
    reference = _stored(scratch)
    assert reference["pair_learned_static"] == 45.0
    assert reference["pair_best_member"] == ["hsp2", 70.0]
    assert reference["pair_best_baseline"] == ["MEP", 85.0], "the best method on average, not the best single agent"


def test_a_comparison_agent_adds_its_own_results(scratch):
    reference = _stored(scratch, versus="fcp_s36_1")
    assert reference["pair_versus"] == 60.0
    assert reference["pair_versus_family"] == ["FCP", 75.0]
    assert reference["pair_best_agent"] == ["FCP seed 2", 90.0]
    assert reference["n_existing_agents"] == 3


def test_fixed_weights_add_no_comparison_agent(scratch):
    assert "pair_versus" not in _stored(scratch)


@pytest.mark.parametrize(
    "missing",
    [
        dict(layout="other"),
        dict(arm="other"),
        dict(partner="bias9_mid"),
        dict(partner="cole_s25_1"),
        dict(argmax=False),
    ],
)
def test_nothing_is_reported_without_results(scratch, missing):
    assert _stored(scratch, **missing) is None
