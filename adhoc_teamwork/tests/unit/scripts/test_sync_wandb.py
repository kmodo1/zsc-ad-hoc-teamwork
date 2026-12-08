"""Unit tests for scripts/sync_wandb.py, with a fake wandb.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_sync_wandb.py
"""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from adhoc_teamwork.scripts import sync_wandb as script

ARGS = SimpleNamespace(entity="team", project="project", root="r", loop=0)


class _Run:
    def __init__(self):
        self.starting_step, self.logged, self.summary, self.finished = 0, [], {}, False

    def log(self, values, step=None):
        self.logged.append((step, values))

    def finish(self):
        self.finished = True


@pytest.fixture
def wandb(monkeypatch):
    """Records the runs that are started."""
    runs = []

    def init(**kwargs):
        run = _Run()
        runs.append((kwargs, run))
        return run

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init, Image=lambda path: f"image {path}"))
    return runs


@pytest.fixture
def run_dir(tmp_path):
    """A training run at iteration 2 with one evaluated method."""
    folder = tmp_path / "lay" / "pop" / "arm" / "seed0"
    _write_eval(folder / "eval", {"adaptive_ensemble": {"p1": 10.0, "p2": 20.0}, "unfinished": {"p1": 1.0}})
    torch.save({"iteration": 2, "stats": {"returns": [1.0, 2.0], "losses": [0.5, 0.4]}}, folder / "train_state.pt")
    (folder / "config.json").write_text('{"lr": 0.1}')
    return folder


def _write_eval(folder, table):
    folder.mkdir(parents=True)
    rows = [
        {"method": m, "partner": p, "position": 0, "returns": [v]}
        for m, partners in table.items()
        for p, v in partners.items()
    ]
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "partner_groups.json").write_text('{"biased": ["p1", "p2"]}')


def test_run_ids_are_stable_and_safe():
    assert script.run_id("lay/pop/arm+x/seed0") == "lay_pop_arm_x_seed0"
    assert len(script.run_id("x" * 200)) == 64


def test_evaluations_are_summarized_for_finished_methods(run_dir):
    assert script.eval_summary(str(run_dir / "eval")) == {"eval/biased/adaptive_ensemble": 15.0}


def test_no_evaluation_is_an_empty_summary(tmp_path):
    assert script.eval_summary(str(tmp_path)) == {}


def test_families_average_their_seeds(tmp_path):
    _write_eval(tmp_path / "eval", {"fcp_s36_1": {"p1": 10.0, "p2": 10.0}, "fcp_s36_2": {"p1": 20.0, "p2": 20.0}})
    assert script.family_summary(str(tmp_path / "eval")) == {"eval/biased/fcp_s36": 15.0}


def test_a_training_run_is_mirrored(wandb, run_dir, tmp_path):
    script.sync_training_run(str(run_dir), str(tmp_path), ARGS, {})
    ((kwargs, run),) = wandb
    assert kwargs["name"] == "lay/pop/arm/seed0" and kwargs["project"] == "project" and kwargs["config"] == {"lr": 0.1}
    assert run.logged == [(0, {"train/return": 1.0, "train/loss": 0.5}), (1, {"train/return": 2.0, "train/loss": 0.4})]
    assert run.summary == {"eval/biased/adaptive_ensemble": 15.0} and run.finished


def test_an_unchanged_run_is_not_sent_again(wandb, run_dir, tmp_path):
    state = {}
    script.sync_training_run(str(run_dir), str(tmp_path), ARGS, state)
    script.sync_training_run(str(run_dir), str(tmp_path), ARGS, state)
    assert len(wandb) == 1


def test_runs_without_training_curves_are_skipped(wandb, run_dir, tmp_path):
    (run_dir / "train_state.pt").unlink()
    script.sync_training_run(str(run_dir), str(tmp_path), ARGS, {})
    assert wandb == []


def test_the_population_and_baselines_are_one_reference_run(wandb, tmp_path):
    _write_eval(tmp_path / "lay" / "pop" / "population_eval", {"static_ensemble": {"p1": 1.0, "p2": 3.0}})
    _write_eval(tmp_path / "lay" / "baselines", {"fcp_s36_1": {"p1": 5.0, "p2": 5.0}})
    script.sync_reference_run(str(tmp_path / "lay" / "pop"), str(tmp_path), ARGS, {})
    assert wandb[0][1].summary == {"eval/biased/static_ensemble": 2.0, "eval/biased/fcp_s36": 5.0}


def test_one_unreadable_run_does_not_stop_the_others(wandb, run_dir, tmp_path, capsys):
    broken = tmp_path / "lay" / "pop" / "arm" / "seed1"
    broken.mkdir()
    (broken / "train_state.pt").write_text("not a checkpoint")
    state = {}
    script.sync_all(str(tmp_path), ARGS, state)
    assert list(state) == ["lay/pop/arm/seed0"] and "seed1" in capsys.readouterr().out


@pytest.mark.parametrize(
    "queue, remain", [("adhoc-train-x\n", True), ("adhoc-wandb-sync\nother\n", False), ("", False)]
)
def test_other_jobs_are_those_of_this_project(monkeypatch, queue, remain):
    monkeypatch.setattr(script.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=queue))
    assert script.other_jobs_remain() is remain


def test_a_project_is_required(monkeypatch, capsys):
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    with pytest.raises(SystemExit):
        script.parse_args(["--root", "r"])
    capsys.readouterr()


def test_looping_ends_after_a_last_sync_once_no_jobs_remain(monkeypatch, capsys):
    remaining, syncs = [True, False], []
    monkeypatch.setattr(script, "other_jobs_remain", lambda: remaining.pop(0))
    monkeypatch.setattr(script, "sync_all", lambda *args: syncs.append(1))
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)
    script.main(["--root", "r", "--project", "p", "--loop", "5"])
    assert len(syncs) == 2
    capsys.readouterr()
