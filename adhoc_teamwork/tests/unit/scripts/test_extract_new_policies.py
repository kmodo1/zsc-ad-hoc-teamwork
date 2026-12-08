"""Unit tests for scripts/extract_new_policies.py.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_extract_new_policies.py
"""

import os

import pytest

from adhoc_teamwork.scripts import extract_new_policies as script

FINISHED, HALFWAY = 9960000, 5000000


def _checkpoint(folder, step, content="x"):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"actor_periodic_{step}.pt").write_text(content)


def test_results_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("ZSC_RESULTS_DIR", "/results")
    assert script.results_dir() == "/results"


def test_results_default_to_scratch(monkeypatch):
    monkeypatch.delenv("ZSC_RESULTS_DIR", raising=False)
    monkeypatch.setenv("ADHOC_SCRATCH", "/scratch")
    assert script.results_dir() == os.path.join("/scratch", "zsc_results")


def test_the_latest_checkpoint_is_the_highest_step_of_any_run(tmp_path):
    _checkpoint(tmp_path / "run1", HALFWAY)
    _checkpoint(tmp_path / "run2", FINISHED)
    step, path = script.latest_checkpoint(str(tmp_path / "run*" / "actor_periodic_*.pt"))
    assert step == FINISHED and "run2" in path


def test_steps_are_compared_as_numbers(tmp_path):
    _checkpoint(tmp_path, 900)
    _checkpoint(tmp_path, 10000)
    assert script.latest_checkpoint(str(tmp_path / "actor_periodic_*.pt"))[0] == 10000


def test_no_checkpoint_is_none(tmp_path):
    assert script.latest_checkpoint(str(tmp_path / "*.pt")) is None


def test_the_finished_run_is_collected_not_the_preempted_one(tmp_path):
    _checkpoint(tmp_path / "run1", HALFWAY, "preempted")
    _checkpoint(tmp_path / "run2", FINISHED, "finished")
    out = tmp_path / "out"
    assert script.collect({"a.pt": str(tmp_path / "run*" / "actor_periodic_*.pt")}, str(out)) == 1
    assert (out / "a.pt").read_text() == "finished"


@pytest.mark.parametrize("steps", [[], [HALFWAY]])
def test_unfinished_policies_are_not_collected(tmp_path, steps, capsys):
    for step in steps:
        _checkpoint(tmp_path / "run1", step)
    out = tmp_path / "out"
    assert script.collect({"a.pt": str(tmp_path / "run*" / "*.pt")}, str(out)) == 0
    assert not (out / "a.pt").exists() and "not finished: a.pt" in capsys.readouterr().out


def test_both_agents_of_every_pair_are_collected(monkeypatch):
    monkeypatch.setattr(script, "biased_counterpart_paths", lambda layout, count: {"hsp7_w1": "", "hsp12_w1": ""})
    sources = script.hsp_sources("lay", "/runs")
    assert list(sources) == [
        "hsp7_final_w0_actor.pt",
        "hsp7_final_w1_actor.pt",
        "hsp12_final_w0_actor.pt",
        "hsp12_final_w1_actor.pt",
    ]
    assert sources["hsp7_final_w1_actor.pt"] == "/runs/mappo/hsp-new-r1-7/run*/models/actor_agent1_periodic_*.pt"


def test_all_ten_trajedi_members_are_collected():
    sources = script.traj_sources("/runs")
    assert len(sources) == 10
    assert sources["traj3_final_actor.pt"] == "/runs/traj/traj-new-S1-s10/run*/models/traj3/actor_periodic_*.pt"


def test_main_reports_what_is_ready(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ZSC_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("ZSC_NEW_POLICIES", str(tmp_path / "new"))
    monkeypatch.setattr(script, "biased_counterpart_paths", lambda layout, count: {"hsp7_w1": ""})
    script.main(["--layout", "lay"])
    out = capsys.readouterr().out
    assert "lay: 0/2 HSP checkpoints ready" in out and "lay: 0/10 TrajeDi checkpoints ready" in out
