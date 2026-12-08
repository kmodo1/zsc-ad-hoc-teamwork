"""Unit tests for demo/recording.py.

Usage:
    pytest adhoc_teamwork/tests/unit/demo/test_recording.py
"""

import pytest

from adhoc_teamwork.demo.recording import (
    agent_label,
    comparison_rows,
    load_recording,
    lock_step,
    member_kind,
    member_label,
    overrides,
    save_recording,
    soups,
    upgrade,
)
from adhoc_teamwork.tests.unit.demo.sample import FIXED_REFERENCE, VERSUS_REFERENCE, make_frame, make_recording


def test_a_recording_round_trips(tmp_path):
    meta, teams = make_recording()
    path = str(tmp_path / "demo.json.gz")
    save_recording(path, meta, teams)
    assert load_recording(path) == (meta, teams)


def test_old_recordings_are_upgraded():
    meta, teams = {"names": ["a", "b"]}, {"adaptive": [], "fixed": ["frames"]}
    upgrade(meta, teams)
    assert teams == {"adaptive": [], "other": ["frames"]}
    assert meta["versus"] == "fixed" and meta["other_label"] == "same 2 specialists, fixed equal weights"


def test_new_recordings_are_left_alone():
    meta, teams = make_recording(versus="fcp_s36_3")
    before = dict(meta)
    upgrade(meta, teams)
    assert meta == before


@pytest.mark.parametrize(
    "name, label", [("fcp_s36_3", "FCP seed 3"), ("mappo_sp4_final", "MAPPO sp4"), ("e3t_2", "E3T seed 2")]
)
def test_agent_labels(name, label):
    assert agent_label(name) == label


@pytest.mark.parametrize("name, label", [("traj_s36_1", "TrajeDi 1"), ("hsp98", "hsp98"), ("a_b_c", "a_b_c")])
def test_member_labels(name, label):
    assert member_label(name) == label


@pytest.mark.parametrize(
    "population, kind",
    [("hsp-w1", "specialists"), ("s2-mix", "generalists"), ("traj-full10", "TrajeDi agents"), ("mix-g4s8", "members")],
)
def test_member_kinds(population, kind):
    assert member_kind(population) == kind


@pytest.mark.parametrize("score, text", [(0.0, "0 soups"), (20.0, "1 soup"), (60.0, "3 soups")])
def test_scores_are_counted_in_soups(score, text):
    assert soups(score) == text


def test_overrides_count_steps_where_the_blend_differed():
    frames = [
        make_frame(weights=[1.0], ego_action=1, top_action=1),
        make_frame(weights=[1.0], ego_action=2, top_action=1),
        make_frame(),
    ]
    assert overrides(frames) == (1, 2)


def test_the_weights_lock_once_one_member_keeps_half():
    frames = [make_frame(weights=w) for w in [[0.4, 0.6]] + [[0.3, 0.7]] * 2 + [[0.9, 0.1]] * 30]
    assert lock_step(frames) == (3, 0)


def test_spread_out_weights_never_lock():
    assert lock_step([make_frame(weights=[0.34, 0.33, 0.33])] * 50) == (None, None)


def test_a_short_spell_is_not_a_lock():
    assert lock_step([make_frame(weights=[0.9, 0.1])] * 10 + [make_frame(weights=[0.1, 0.9])] * 10) == (None, None)


def test_without_a_reference_only_the_episode_is_compared():
    assert comparison_rows(*make_recording()) == [("This episode", 40.0, 20.0)]


@pytest.mark.parametrize(
    "versus, reference, pair, overall",
    [("fixed", FIXED_REFERENCE, 90.0, 236.0), ("fcp_s36_3", VERSUS_REFERENCE, 157.0, 300.0)],
)
def test_the_full_evaluation_is_compared_for_the_team_shown(versus, reference, pair, overall):
    rows = comparison_rows(*make_recording(versus=versus, reference=reference))
    assert [(ours, other) for _, ours, other in rows] == [(40.0, 20.0), (210.0, pair), (273.0, overall)]
