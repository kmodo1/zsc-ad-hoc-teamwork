"""Unit tests for scripts/gain_breakdown.py.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_gain_breakdown.py
"""

import json

import pytest

from adhoc_teamwork.scripts import gain_breakdown
from adhoc_teamwork.scripts.gain_breakdown import Row, fmt, weighting_steps

STEP = {"mean_difference": 4.0, "ci95_low": 1.0, "ci95_high": 7.0}
TEXT = "+4.0 [+1.0, +7.0]"


def _summary():
    return {
        "comparisons": {
            "arm/adaptive_ensemble": {"static_ensemble": STEP},
            "arm/adaptive_ensemble_argmax": {"static_ensemble_argmax": STEP},
            "arm-memoryless/adaptive_ensemble_argmax": {"static_ensemble_argmax": STEP},
        },
        "ablations": {"arm-memoryless/adaptive_ensemble_argmax": STEP},
    }


def _data():
    return {
        "means": {"static_ensemble": 10.0, "static_ensemble_argmax": 20.0, "static_ensemble_vote": 30.0},
        "baseline_means": {"fcp_s36": 8.0, "mep_s36": 9.0},
        "steps": {"ensembling_sampled": STEP, "vote_vs_mean_argmax": STEP},
        "vs_baselines": {"static_ensemble": {"fcp_s36": STEP, "mep_s36": STEP}},
    }


@pytest.fixture
def row():
    return Row("lay", "pop", "arm", _summary(), _data())


def test_differences_are_formatted_with_their_interval():
    assert fmt(STEP) == TEXT and fmt(None) == "not run"


def test_the_gain_splits_into_state_based_weights_and_memory():
    assert weighting_steps(_summary(), "arm", "adaptive_ensemble_argmax") == {
        "state_weights": STEP,
        "memory": STEP,
        "all_weights": STEP,
    }


def test_without_a_memoryless_run_only_the_total_is_reported():
    assert weighting_steps(_summary(), "arm", "adaptive_ensemble") == {
        "state_weights": None,
        "memory": None,
        "all_weights": STEP,
    }


def test_the_ensembling_table_marks_missing_steps(row):
    assert gain_breakdown.ensembling_table([row])[1] == f"| `lay` | `pop` | {TEXT} | not run | not run | not run |"


def test_the_weighting_table_has_one_row_per_action_rule(row):
    lines = gain_breakdown.weighting_table([row])
    assert [line.split(" | ")[2] for line in lines[1:]] == ["Sampled", "Argmax"]


def test_populations_without_trained_networks_are_left_out_of_the_weighting_table(row):
    row.summary["comparisons"] = {}
    assert len(gain_breakdown.weighting_table([row])) == 1


def test_the_vote_table_compares_with_the_mean(row):
    assert gain_breakdown.vote_table([row])[1] == f"| `lay` | `pop` | 20.0 | 30.0 | {TEXT} |"


def test_the_best_baseline_is_the_one_with_the_highest_mean():
    assert gain_breakdown.baseline_cells(_data(), "static_ensemble") == ["10.0", "mep_s36 (9.0)", TEXT]
    assert gain_breakdown.baseline_cells(_data(), "static_ensemble_argmax") == ["-", "not run", "-"]


def test_the_baseline_table_shows_argmax_then_sampled(row):
    assert (
        gain_breakdown.baseline_table([row])[1]
        == f"| `lay` | `pop` | - | not run | - | 10.0 | mep_s36 (9.0) | {TEXT} |"
    )


def test_only_analyzed_populations_are_loaded(tmp_path):
    folder = tmp_path / "unident_s" / "hsp-w1"
    folder.mkdir(parents=True)
    (folder / "population_steps.json").write_text(json.dumps(_data()))
    (folder / "summary.json").write_text(json.dumps(_summary()))
    rows = gain_breakdown.load_rows(str(tmp_path))
    assert [(r.layout, r.population, r.arm) for r in rows] == [("unident_s", "hsp-w1", "actor_critic-sp+biased")]


def test_main_prints_all_four_tables(tmp_path, capsys):
    gain_breakdown.main(["--results", str(tmp_path)])
    assert capsys.readouterr().out.count("| Layout | Population |") == 4
