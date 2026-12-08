"""Unit tests for scripts/report_tables.py. Reading results and rendering tables are
tested in unit/evaluation/test_reporting.py.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_report_tables.py
"""

import pytest

from adhoc_teamwork.evaluation.reporting import Table
from adhoc_teamwork.scripts import report_tables
from adhoc_teamwork.scripts.report_tables import LAYOUTS, MAIN_ARMS, TABLES


class _RecordingResults:
    """Records which families a table asks for, and answers with fixed values."""

    def __init__(self, missing=()):
        self.means, self.differences, self.missing = [], [], missing

    def mean(self, layout, population, family, group="biased"):
        self.means.append((layout, population, family, group))
        return 1.0

    def difference(self, layout, population, a, b, group="biased", population_b=None):
        self.differences.append((layout, population, a, b, group))
        if any(m in a or m in b for m in self.missing):
            return None
        return {"mean_difference": 1.0, "ci95_low": 0.0, "ci95_high": 2.0, "p_value": 0.5}

    def best_baseline(self, layout, population, group, argmax):
        return "fcp_s36_argmax" if argmax else "fcp_s36"

    def partners_by_group(self, layout, population):
        return {"biased": [], "mep": []}

    def scores(self, layout, population, family, group):
        return {f"{group}_1": 1.0, f"{group}_2": 2.0}


@pytest.mark.parametrize("name", TABLES)
def test_every_table_renders_with_one_cell_per_column(name):
    made = TABLES[name](_RecordingResults())
    for table in made if isinstance(made, list) else [made]:
        assert isinstance(table, Table) and table.rows
        assert all(len(row) == len(table.header) for row in table.rows)
        assert table.render().startswith("### ")


@pytest.mark.parametrize("name", TABLES)
def test_every_table_renders_while_runs_are_unfinished(name, tmp_path):
    made = TABLES[name](report_tables.Results(str(tmp_path)))
    for table in made if isinstance(made, list) else [made]:
        assert table.render()


def test_main_tables_cover_every_layout_and_population():
    table = report_tables.adaptive_vs_uniform(_RecordingResults())
    assert [(row[0], row[1]) for row in table.rows] == [
        (f"`{lay}`", f"`{pop}`") for lay in LAYOUTS for pop in MAIN_ARMS
    ]


def test_like_is_compared_with_like():
    r = _RecordingResults()
    report_tables.adaptive_vs_best_baseline(r)
    assert all(a.endswith("_argmax") == b.endswith("_argmax") for _, _, a, b, _ in r.differences)


def test_groups_that_overlap_a_population_are_not_applicable():
    uniform, best = report_tables.other_groups(_RecordingResults())
    mep, e3t = uniform.header.index("MEP"), uniform.header.index("E3T")
    assert isinstance(uniform.rows[0][mep], dict) and uniform.rows[0][e3t] == best.rows[0][e3t] == "n/a"


def test_ablations_that_were_not_run_say_so():
    table = report_tables.encoder_ablations(_RecordingResults(missing=["no_partner_action"]))
    assert all(row[-1] == "not run" and isinstance(row[2], dict) for row in table.rows)


def test_learned_static_weights_are_compared_with_and_without_learning():
    r = _RecordingResults()
    tables = report_tables.static_weights(r)
    assert len(tables) == 3
    compared = {
        (a, b) for layout, population, a, b, _ in r.differences if (layout, population) == ("unident_s", "hsp-w1")
    }
    main = "actor_critic-sp+biased"
    assert (f"{main}/adaptive_ensemble_argmax", "cmaes-sp+biased-argmax/evolved_static_ensemble_argmax") in compared
    assert ("cmaes-sp+biased-argmax/evolved_static_ensemble_argmax", "static_ensemble_argmax") in compared
    assert ("cmaes-sp+biased-argmax/evolved_static_ensemble_argmax", "fcp_s36_argmax") in compared, (
        "best baseline, like for like"
    )


def test_tables_can_be_chosen(tmp_path, capsys):
    report_tables.main(["--results", str(tmp_path), "--only", "reinforce"])
    out = capsys.readouterr().out
    assert out.count("### ") == 1 and "Actor-critic against REINFORCE" in out
