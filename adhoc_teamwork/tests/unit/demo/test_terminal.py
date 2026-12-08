"""Unit tests for demo/terminal.py.

Usage:
    pytest adhoc_teamwork/tests/unit/demo/test_terminal.py
"""

import signal

import pytest

from adhoc_teamwork.demo import terminal
from adhoc_teamwork.demo.terminal import EpisodeStepper, PlayOptions, Style, play, render, summary
from adhoc_teamwork.tests.unit.demo.sample import FIXED_REFERENCE, VERSUS_REFERENCE, make_frame, make_recording


@pytest.fixture(autouse=True)
def plain(monkeypatch):
    monkeypatch.setattr(Style, "color", False)


# --- text helpers ----------------------------------------------------------------


def test_paint_does_nothing_without_colour():
    assert terminal.paint("x", fg=1, bg=2, bold=True) == "x"


def test_paint_wraps_text_in_codes(monkeypatch):
    monkeypatch.setattr(Style, "color", True)
    assert terminal.paint("x", fg=1, bold=True) == "\x1b[1;38;5;1mx\x1b[0m"
    assert terminal.paint("x") == "x"


def test_padding_ignores_colour_codes(monkeypatch):
    monkeypatch.setattr(Style, "color", True)
    assert terminal.pad(terminal.paint("ab", bold=True), 4).endswith("\x1b[0m  ")
    assert terminal.pad("abcdef", 4) == "abcdef"


# --- the kitchen -----------------------------------------------------------------


@pytest.mark.parametrize(
    "pot, text", [(None, " P "), ((2, 0, "s", 2, 0), " 2 "), ((2, 0, "s", 3, 5), "~15"), ((2, 0, "s", 3, 20), "RDY")]
)
def test_a_pot_shows_its_onions_then_the_time_left_then_ready(pot, text):
    assert terminal.pot_cell(make_recording()[0], pot) == text


def test_players_show_their_direction_and_what_they_hold():
    assert terminal.player_cell(ours=True, direction=0, held="") == "A↑ "
    assert terminal.player_cell(ours=False, direction=3, held="s") == "B←s"


def test_the_kitchen_is_three_characters_per_cell():
    meta, teams = make_recording()
    lines = terminal.kitchen_lines(meta, make_frame(objects=[(0, 1, "o", 0, 0)]))
    assert lines == [" X  X  P  X  X ", " o B↑ A↓o    X ", " X  O  D  S  X "]


# --- the decision ----------------------------------------------------------------


def test_weight_bars_are_proportional():
    full, half = terminal.weight_lines(["a", "b"], [1.0, 0.5])
    assert full.count("█") == terminal.BAR_WIDTH and "100%" in full
    assert half.count("█") == terminal.BAR_WIDTH // 2 and " 50%" in half


def test_the_strip_shows_the_top_member_of_each_stretch():
    history = [[0.9, 0.1]] * 10 + [[0.2, 0.8]] * 10
    assert terminal.top_member_strip(history, horizon=20, width=4) == "0011"


def test_the_decision_names_the_action_and_the_top_members_choice():
    meta, _ = make_recording()
    lines = terminal.decision_lines(meta, [make_frame(weights=[0.6, 0.4], ego_action=0, top_action=5)])
    assert "our action: up ↑" in lines[2] and "top-weighted member alone: interact" in lines[2]
    assert "differed on 1 of 1 steps" in lines[2]


# --- whole screens ---------------------------------------------------------------


def test_a_frame_names_the_layout_partner_and_both_teams():
    text = render(*make_recording())
    for part in (
        "unident_s",
        "bias6_mid",
        "OURS: 2 specialists",
        "SAME 2 SPECIALISTS, FIXED EQUAL WEIGHTS",
        "2 soups delivered · 40 points",
    ):
        assert part in text


def test_the_first_frame_has_no_partner_action_yet():
    meta, teams = make_recording(steps=1)
    assert "none yet" in render(meta, {team: frames[:1] for team, frames in teams.items()})


def test_the_summary_compares_this_episode_and_the_full_evaluation():
    text = summary(*make_recording(reference=FIXED_REFERENCE))
    for part in (
        "This episode",
        "210.0",
        "best member alone (hsp1)",
        "frozen at their average",
        "unident_s/hsp-w1/arm/seed0",
    ):
        assert part in text


def test_the_summary_against_an_existing_agent_adds_its_context():
    text = summary(*make_recording(versus="fcp_s36_3", reference=VERSUS_REFERENCE))
    for part in (
        "our members at fixed equal weights",
        "FCP (mean of its trained agents)",
        "best of all 35 existing agents (FCP seed 3)",
    ):
        assert part in text


def test_without_a_reference_there_are_no_reference_lines():
    assert terminal.reference_lines(make_recording()[0]) == []


# --- playing ---------------------------------------------------------------------


def test_the_stepper_advances_every_team_together():
    stepper = EpisodeStepper({"adaptive": iter([1, 2]), "other": iter([3, 4])})
    assert stepper.advance() and stepper.teams == {"adaptive": [1], "other": [3]}
    assert stepper.advance() and not stepper.advance()


def test_the_first_steps_are_slow():
    options = PlayOptions(fps=10, slow_steps=5, fast_fps=40)
    assert options.seconds_per_step(4) == 0.1 and options.seconds_per_step(5) == 0.025


def _sources(teams):
    return {team: iter(frames) for team, frames in teams.items()}


def test_playing_without_drawing_returns_every_frame(capsys):
    meta, teams = make_recording(steps=3)
    assert play(meta, _sources(teams), PlayOptions(draw=False)) == teams
    assert capsys.readouterr().out == ""


def test_playing_draws_the_last_frame_and_restores_the_interrupt_handler(capsys):
    meta, teams = make_recording(steps=3)
    handler = signal.getsignal(signal.SIGINT)
    play(meta, _sources(teams), PlayOptions(fps=1e6, fast_fps=1e6, wait=False))
    assert "40 points" in capsys.readouterr().out
    assert signal.getsignal(signal.SIGINT) is handler
