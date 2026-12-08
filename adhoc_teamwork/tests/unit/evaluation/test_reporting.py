"""Unit tests for evaluation/reporting.py.

Usage:
    pytest adhoc_teamwork/tests/unit/evaluation/test_reporting.py
"""

import json

import pytest

from adhoc_teamwork.evaluation.reporting import Results, Table


def _cell(p_value, mean=1.0):
    return {"mean_difference": mean, "ci95_low": 0.5, "ci95_high": 1.5, "p_value": p_value}


@pytest.fixture
def results(tmp_path):
    folder = tmp_path / "lay" / "pop"
    folder.mkdir(parents=True)
    summary = {
        "partner_groups": {"biased": ["bias1_mid", "bias2_mid"], "e3t": ["e3t_1"]},
        "partner_means": {
            "ours": {"bias1_mid": 10.0, "bias2_mid": 20.0},
            "theirs": {"bias1_mid": 4.0, "bias2_mid": 18.0},
            "unfinished": {"bias1_mid": 1.0},
        },
        "best_baselines": {"biased": {"best_baseline": "theirs", "best_baseline_argmax": None}},
    }
    (folder / "summary.json").write_text(json.dumps(summary))
    return Results(str(tmp_path))


# --- Results ---------------------------------------------------------------------


def test_means_are_over_a_groups_partners(results):
    assert results.mean("lay", "pop", "ours") == 15.0


def test_unfinished_unknown_or_missing_results_are_none(results):
    assert results.mean("lay", "pop", "unfinished") is None
    assert results.mean("lay", "pop", "unknown") is None
    assert results.mean("lay", "other population", "ours") is None
    assert results.mean("lay", "pop", "ours", group="no such group") is None


def test_differences_are_paired_over_partners(results):
    assert results.difference("lay", "pop", "ours", "theirs")["mean_difference"] == 4.0
    assert results.difference("lay", "pop", "ours", "unfinished") is None


def test_differences_across_populations_need_the_same_partners(results, tmp_path):
    folder = tmp_path / "lay" / "pop2"
    folder.mkdir()
    summary = {"partner_groups": {"biased": ["bias1_mid"]}, "partner_means": {"ours": {"bias1_mid": 1.0}}}
    (folder / "summary.json").write_text(json.dumps(summary))
    assert results.difference("lay", "pop", "ours", "ours", population_b="pop2") is None
    assert results.difference("lay", "pop", "ours", "theirs", population_b="pop")["mean_difference"] == 4.0


def test_partners_are_listed_by_group(results):
    assert results.partners("lay", "pop", "e3t") == ["e3t_1"]
    assert set(results.partners_by_group("lay", "pop")) == {"biased", "e3t"}
    assert results.partners_by_group("lay", "missing") == {}


def test_the_best_baseline_is_read_for_one_action_rule(results):
    assert results.best_baseline("lay", "pop", "biased", argmax=False) == "theirs"
    assert results.best_baseline("lay", "pop", "biased", argmax=True) is None
    assert results.best_baseline("lay", "missing", "biased", argmax=False) is None


def test_summaries_are_read_once(results, tmp_path):
    results.summary("lay", "pop")
    (tmp_path / "lay" / "pop" / "summary.json").unlink()
    assert results.mean("lay", "pop", "ours") == 15.0


# --- Table -----------------------------------------------------------------------


def _rows(table):
    return [line for line in table.render().splitlines() if line.startswith("| ")][1:]


def test_cells_are_formatted_by_kind():
    table = Table("t", ["Layout", "Mean", "Difference", "Missing"], text_columns=1)
    table.add("x", 1.25, _cell(0.9, mean=-2.0), None)
    assert _rows(table) == ["| x | 1.2 | -2.0 [+0.5, +1.5] | - |"]


def test_text_columns_are_left_aligned_and_the_rest_right_aligned():
    table = Table("t", ["A", "B", "C"], text_columns=2)
    assert "|---|---|---:|" in table.render()


def test_title_and_note_come_first():
    table = Table("My title", ["A"], note="A note.")
    assert table.render().startswith("### My title\n\nA note.\n")


def test_each_column_is_corrected_separately():
    table = Table("t", ["Layout", "Population", "A", "B"])
    table.add("x", "y", _cell(0.04), _cell(0.04))
    # Alone in its column, 0.04 survives. Corrected together, both would become 0.08.
    assert _rows(table)[0].count("†") == 2


def test_comparisons_in_one_column_are_corrected_together():
    table = Table("t", ["Layout", "Population", "A"])
    table.add("x", "y", _cell(0.04))
    table.add("x", "z", _cell(0.01))
    first, second = _rows(table)
    assert "†" in second and "†" in first, "0.01 x 2 = 0.02, then 0.04 x 1"
    table.add("x", "w", _cell(0.03))
    assert ["†" in row for row in _rows(table)] == [False, True, False], "0.01 x 3 = 0.03, then 0.03 x 2 = 0.06"


def test_many_comparisons_of_few_agents_cannot_all_survive():
    table = Table("t", ["Layout", "Population", "A"])
    for _ in range(36):
        table.add("x", "y", _cell(2 / 1024))
    assert not any("†" in row for row in _rows(table))


def test_the_footnote_counts_comparisons_and_columns():
    table = Table("t", ["Layout", "A", "B"], text_columns=1)
    table.add("x", _cell(0.5), _cell(0.5))
    assert "(2 comparisons in 2 columns)" in table.render()


def test_a_table_without_differences_has_no_footnote():
    table = Table("t", ["Layout", "Mean"], text_columns=1)
    table.add("x", 3.0)
    assert "†" not in table.render()
