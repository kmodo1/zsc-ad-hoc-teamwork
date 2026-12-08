"""Unit tests for scripts/analyze_overcooked.py. The computing it calls is tested in
unit/evaluation/test_analysis.py.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_analyze_overcooked.py
"""

import json
import os

import numpy as np
import pytest

from adhoc_teamwork.evaluation.analysis import Experiment
from adhoc_teamwork.scripts import analyze_overcooked

DIFFERENCE = {"mean_difference": 4.0, "ci95_low": 1.0, "ci95_high": 7.0, "partners_better": 2, "n_partners": 3}


def _summary(**kwargs):
    row = {"mean": 12.34, "std_across_seeds": 1.5, "n_seeds": 5}
    summary = {
        "layout": "lay",
        "population": "pop",
        "groups": {"biased": {"arm/adaptive_ensemble": row}},
        "partner_groups": {"biased": ["p1", "p2"]},
        "comparisons": {},
        "ablations": {},
    }
    return {**summary, **kwargs}


def test_arguments_have_defaults():
    args = analyze_overcooked.parse_args(["--root", "r", "--layout", "l"])
    assert (args.population, args.out) == ("traj-s10", None)


def test_the_report_lists_every_groups_methods():
    text = analyze_overcooked.markdown_report(_summary())
    assert "## lay / pop / partners: biased (2)" in text
    assert "| arm/adaptive_ensemble | 12.3 | 1.5 | 5 |" in text


def test_comparisons_and_ablations_appear_once_there_are_any():
    assert "Differences" not in analyze_overcooked.markdown_report(_summary())
    text = analyze_overcooked.markdown_report(
        _summary(comparisons={"ours": {"theirs": DIFFERENCE}}, ablations={"ablated": DIFFERENCE})
    )
    assert "| ours | theirs | +4.0 | [+1.0, +7.0] | 2/3 |" in text
    assert "| ablated | +4.0 | [+1.0, +7.0] | 2/3 |" in text


@pytest.fixture
def experiment(tmp_path):
    folder = tmp_path / "arm" / "seed0" / "eval"
    folder.mkdir(parents=True)
    np.savez(folder / "weight_traces.npz", p1=np.full((5, 2), 0.5))
    return Experiment(
        "lay", "pop", str(tmp_path), {"biased": ["p1", "p2"]}, {"sub_a": {}, "sub_b": {}}, {}, ["arm", "cmaes"], {}
    )


def test_plots_cover_returns_and_the_arms_with_weight_traces(experiment, tmp_path):
    analyze_overcooked.make_plots(experiment, _summary(), str(tmp_path))
    plots = sorted(f for f in os.listdir(tmp_path) if f.endswith(".png"))
    assert plots == ["method_comparison_biased.png", "weight_traces_arm.png"]


def test_main_writes_rounded_summaries(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        analyze_overcooked, "load_experiment", lambda *args: Experiment("lay", "pop", str(tmp_path), {}, {}, {}, [], {})
    )
    monkeypatch.setattr(analyze_overcooked, "build_summary", lambda e: {"value": 1.23456})
    monkeypatch.setattr(analyze_overcooked, "build_population_steps", lambda e, s: {"steps": {}})
    monkeypatch.setattr(analyze_overcooked, "markdown_report", lambda s: "the report")
    monkeypatch.setattr(analyze_overcooked, "make_plots", lambda *args: None)
    analyze_overcooked.main(["--root", "r", "--layout", "l", "--out", str(tmp_path / "out")])
    assert json.loads((tmp_path / "out" / "summary.json").read_text()) == {"value": 1.235}
    assert json.loads((tmp_path / "out" / "population_steps.json").read_text()) == {"steps": {}}
    assert "the report" in capsys.readouterr().out
