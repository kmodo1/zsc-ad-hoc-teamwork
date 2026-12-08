"""Unit tests for evaluation/benchmark.py.

Usage:
    pytest adhoc_teamwork/tests/unit/evaluation/test_benchmark.py
"""

import json

import pytest

from adhoc_teamwork.envs.vec_env import VecEnv
from adhoc_teamwork.evaluation.benchmark import (
    end_truncated_line,
    load_finished_cells,
    load_table,
    method_partner_means,
    play_cell,
    run_benchmark,
)
from adhoc_teamwork.tests.helpers import FixedActionAgent, TargetActionEnv


def _row(method="m", partner="p", position=0, returns=(1.0,)):
    return {"method": method, "partner": partner, "position": position, "returns": list(returns)}


@pytest.fixture
def out(tmp_path):
    return str(tmp_path / "results.jsonl")


def _run(out, methods=("m1", "m2"), partners=("p1",), counter=None, **kwargs):
    """Methods take the rewarded action 1; partners never do."""

    def make_method():
        if counter is not None:
            counter.append(1)
        return FixedActionAgent(1)

    vec_env = VecEnv(lambda: TargetActionEnv(target_action=1, horizon=3), 2)
    return run_benchmark(
        vec_env,
        {m: make_method for m in methods},
        {p: lambda: FixedActionAgent(0) for p in partners},
        out,
        verbose=False,
        **kwargs,
    )


# --- files -----------------------------------------------------------------------


def test_a_missing_file_has_no_finished_cells(out):
    assert load_finished_cells(out) == {}


def test_finished_cells_are_keyed_by_method_partner_and_position(out):
    with open(out, "w") as f:
        f.write(json.dumps(_row(position=0)) + "\n\n" + json.dumps(_row(position=1)) + "\n")
    assert set(load_finished_cells(out)) == {("m", "p", 0), ("m", "p", 1)}


def test_a_truncated_line_is_skipped(out):
    with open(out, "w") as f:
        f.write(json.dumps(_row()) + "\n" + json.dumps(_row(position=1))[:15])
    assert set(load_finished_cells(out)) == {("m", "p", 0)}


@pytest.mark.parametrize("before, after", [("", ""), ("a\n", "a\n"), ("a\nfragm", "a\nfragm\n")])
def test_only_a_truncated_line_is_ended(out, before, after):
    with open(out, "w") as f:
        f.write(before)
    end_truncated_line(out)
    with open(out) as f:
        assert f.read() == after


def test_ending_a_line_of_a_missing_file_does_nothing(out):
    end_truncated_line(out)


# --- means -----------------------------------------------------------------------


def test_means_average_episodes_then_positions():
    rows = [_row(position=0, returns=[0.0, 2.0]), _row(position=1, returns=[5.0]), _row(method="other", returns=[9.0])]
    assert method_partner_means(rows) == {"m": {"p": 3.0}, "other": {"p": 9.0}}


def test_load_table_reads_the_means_from_a_file(out):
    with open(out, "w") as f:
        f.write(json.dumps(_row(returns=[4.0])) + "\n")
    assert load_table(out) == {"m": {"p": 4.0}}


# --- playing ---------------------------------------------------------------------


@pytest.mark.parametrize("position", [0, 1])
def test_a_cell_plays_the_method_in_its_position(position):
    vec_env = VecEnv(lambda: TargetActionEnv(target_action=1, rewarded_player=position, horizon=3), 2)
    returns = play_cell(vec_env, lambda: FixedActionAgent(1), lambda: FixedActionAgent(0), position, seed=0)
    assert returns == [3.0, 3.0], "only the method takes the rewarded action"


def test_every_method_meets_every_partner_in_both_positions(out):
    rows = _run(out, methods=("m1", "m2"), partners=("p1", "p2"))
    assert {(r["method"], r["partner"], r["position"]) for r in rows} == {
        (m, p, i) for m in ("m1", "m2") for p in ("p1", "p2") for i in (0, 1)
    }
    assert all(r["returns"] == [3.0, 3.0] for r in rows)


def test_rows_are_written_as_they_finish(out):
    rows = _run(out)
    with open(out) as f:
        assert [json.loads(line) for line in f] == rows


def test_finished_cells_are_not_played_again(out):
    _run(out)
    calls = []
    assert len(_run(out, counter=calls)) == 4
    assert calls == []


def test_only_a_truncated_cell_is_redone(out):
    _run(out)
    with open(out) as f:
        lines = f.readlines()
    with open(out, "w") as f:
        f.writelines(lines[:-1] + [lines[-1][:10]])
    calls = []
    assert len(_run(out, counter=calls)) == 4
    assert len(calls) == 1
    assert len(load_finished_cells(out)) == 4


def test_every_method_gets_the_same_seed_with_a_partner(out, monkeypatch):
    seeds = []
    monkeypatch.setattr(
        "adhoc_teamwork.evaluation.benchmark.play_cell", lambda env, m, p, position, seed: seeds.append(seed) or [0.0]
    )
    _run(out, partners=("p1", "p2"), seed=5)
    per_method = [5, 6, 1005, 1006]
    assert seeds == per_method * 2


def test_partner_seeds_can_be_fixed(out, monkeypatch):
    seeds = []
    monkeypatch.setattr(
        "adhoc_teamwork.evaluation.benchmark.play_cell", lambda env, m, p, position, seed: seeds.append(seed) or [0.0]
    )
    _run(out, methods=("m1",), partner_seeds={"p1": 40})
    assert seeds == [40, 41]
