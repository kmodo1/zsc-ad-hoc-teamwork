"""Unit tests for scripts/demo.py. Drawing and simulating are tested in unit/demo/.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_demo.py
"""

import os
import subprocess
import sys

import pytest

from adhoc_teamwork.demo import simulate
from adhoc_teamwork.demo.recording import load_recording, save_recording
from adhoc_teamwork.demo.terminal import Style
from adhoc_teamwork.scripts import demo
from adhoc_teamwork.tests.unit.demo.sample import make_recording


@pytest.fixture(autouse=True)
def restore_colour(monkeypatch):
    monkeypatch.setattr(Style, "color", Style.color)


@pytest.fixture
def recording(tmp_path):
    path = str(tmp_path / "demo.json.gz")
    save_recording(path, *make_recording(steps=3))
    return path


def test_defaults_are_the_first_live_demo():
    args = demo.parse_args([])
    assert (args.population, args.partner, args.position, args.versus) == ("hsp-w1", "bias6_mid", 1, "fixed")


def test_a_replay_prints_the_comparison(recording, capsys):
    demo.main(["--replay", recording, "--no-play", "--no-color"])
    assert "This episode" in capsys.readouterr().out
    assert not Style.color


def test_a_run_can_be_saved_for_replaying(recording, tmp_path, capsys):
    copy = str(tmp_path / "copy.json.gz")
    demo.main(["--replay", recording, "--no-play", "--save", copy])
    assert load_recording(copy) == load_recording(recording)
    capsys.readouterr()


def test_a_live_run_is_simulated_with_the_given_options(monkeypatch, capsys):
    seen = []
    meta, teams = make_recording(steps=2)

    def prepare(cfg):
        seen.append(cfg)
        return meta, {team: iter(frames) for team, frames in teams.items()}

    monkeypatch.setattr(simulate, "prepare", prepare)
    demo.main(["--no-play", "--partner", "bias7_mid", "--position", "0", "--sampled"])
    assert (seen[0].partner, seen[0].position, seen[0].argmax) == ("bias7_mid", 0, False)
    capsys.readouterr()


def test_a_request_that_cannot_be_played_ends_with_its_message(monkeypatch, capsys):
    def prepare(cfg):
        raise simulate.DemoError("no such partner")

    monkeypatch.setattr(simulate, "prepare", prepare)
    with pytest.raises(SystemExit, match="no such partner"):
        demo.main(["--no-play"])
    capsys.readouterr()


def test_replaying_as_a_file_needs_neither_torch_nor_zsceval(recording):
    script = os.path.abspath(demo.__file__)
    check = (
        "import runpy, sys; sys.argv = ['demo.py', '--replay', sys.argv[1], '--no-play']; "
        f"runpy.run_path({script!r}, run_name='__main__'); "
        "assert not {'torch', 'numpy', 'zsceval'} & set(sys.modules)"
    )
    environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-c", check, recording], env=environment, cwd="/", capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
