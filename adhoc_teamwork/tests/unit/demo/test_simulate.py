"""Unit tests for demo/simulate.py, with a fake kitchen in place of ZSC-Eval.

Usage:
    pytest adhoc_teamwork/tests/unit/demo/test_simulate.py
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from adhoc_teamwork.demo import simulate
from adhoc_teamwork.demo.simulate import DemoConfig, DemoError, episode, snapshot
from adhoc_teamwork.tests.helpers import FixedActionAgent, TargetActionEnv


def _player(position=(1, 1), orientation=(0, -1), held=None):
    return SimpleNamespace(
        position=position, orientation=orientation, held_object=SimpleNamespace(name=held) if held else None
    )


def _state(objects=None):
    return SimpleNamespace(players=[_player(), _player((2, 1), (1, 0), "onion")], objects=objects or {})


class _Kitchen(TargetActionEnv):
    """A toy environment with the attributes the demo reads."""

    def __init__(self):
        super().__init__(target_action=1, horizon=3)
        mdp = SimpleNamespace(terrain_mtx=[list("XPX"), list("X X")], soup_cooking_time=20, num_items_for_soup=3)
        self.raw_env = SimpleNamespace(base_env=SimpleNamespace(state=_state(), mdp=mdp))


class _Ensemble(FixedActionAgent):
    """Two members: the first (weight 0.7) prefers action 2, the second action 1."""

    def act(self, *args, **kwargs):
        self.last_weights = np.array([0.7, 0.3])
        self.last_sub_probs = np.array([[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]])
        return super().act(*args, **kwargs)


# --- snapshots -------------------------------------------------------------------


def test_players_are_recorded_as_plain_data():
    assert snapshot(_state())["players"] == [[1, 1, 0, ""], [2, 1, 2, "o"]]


def test_objects_are_recorded_with_their_kind_and_soups_with_their_state():
    objects = {(0, 1): SimpleNamespace(name="dish"), (1, 0): SimpleNamespace(name="soup", state=("onion", 3, 7))}
    assert snapshot(_state(objects))["objects"] == [[0, 1, "d", 0, 0], [1, 0, "s", 3, 7]]


# --- episodes --------------------------------------------------------------------


def test_one_frame_per_step_and_a_final_one():
    frames = list(episode(_Kitchen(), FixedActionAgent(1), FixedActionAgent(0), position=0, seed=0))
    assert len(frames) == 4
    assert [f["score"] for f in frames] == [0.0, 1.0, 2.0, 3.0]
    assert frames[-1]["ego_action"] is None and frames[-1]["weights"] is None


@pytest.mark.parametrize("position", [0, 1])
def test_our_agent_plays_its_seat(position):
    env = _Kitchen()
    frames = list(episode(env, FixedActionAgent(1), FixedActionAgent(2), position, seed=0))
    expected = [1, 2] if position == 0 else [2, 1]
    assert env.actions_seen == [expected] * 3
    assert frames[0]["ego_action"] == 1


def test_frames_show_the_partners_previous_action():
    frames = list(episode(_Kitchen(), FixedActionAgent(1), FixedActionAgent(2), position=0, seed=0))
    assert [f["prev_partner_action"] for f in frames] == [None, 2, 2, 2]


def test_ensembles_record_their_weights_and_the_top_members_choice():
    frame = next(episode(_Kitchen(), _Ensemble(1), FixedActionAgent(0), position=0, seed=0))
    assert frame["weights"] == [0.7, 0.3] and frame["top_action"] == 2


def test_agents_without_weights_record_none():
    frame = next(episode(_Kitchen(), FixedActionAgent(1), FixedActionAgent(0), position=0, seed=0))
    assert frame["weights"] is None and frame["top_action"] is None


# --- configuration ---------------------------------------------------------------


def test_the_checkpoint_is_found_by_arm_and_seed(monkeypatch):
    monkeypatch.setenv("ADHOC_SCRATCH", "/s")
    cfg = DemoConfig(layout="lay", population="pop", arm="a", run_seed=3)
    assert simulate.checkpoint_path(cfg) == "/s/runs/lay/pop/a/seed3/ensemble.pt"
    assert simulate.checkpoint_path(DemoConfig(ensemble="/x/e.pt")) == "/x/e.pt"


def test_argmax_is_the_default_action_rule():
    assert DemoConfig().argmax and not DemoConfig(sampled=True).argmax


def test_the_comparison_agent_can_be_the_best_stored_one(monkeypatch):
    existing = {"fcp_s36_1": {("bias6_mid", 1): 5.0}, "mep_s36_2": {("bias6_mid", 1): 9.0}}
    monkeypatch.setattr(simulate, "existing_agent_scores", lambda *args: existing)
    assert simulate.resolve_versus(DemoConfig(versus="best")) == "mep_s36_2"
    assert simulate.resolve_versus(DemoConfig(versus="fcp_s36_1")) == "fcp_s36_1"


def test_best_needs_stored_results(monkeypatch):
    monkeypatch.setattr(simulate, "existing_agent_scores", lambda *args: {})
    with pytest.raises(DemoError):
        simulate.resolve_versus(DemoConfig(versus="best"))


def test_unknown_policies_are_reported_with_the_known_ones():
    pytest.importorskip("torch")
    with pytest.raises(DemoError, match="choose from:\n  a b"):
        simulate._load_one({"b": "", "a": ""}, "c", "a partner", DemoConfig())


def test_average_weights_are_read_if_they_were_evaluated(tmp_path):
    checkpoint = str(tmp_path / "ensemble.pt")
    assert simulate._average_weights(checkpoint) is None
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "learned_static_weights.json").write_text(json.dumps([0.4, 0.6]))
    assert simulate._average_weights(checkpoint) == [0.4, 0.6]


def test_the_description_holds_what_drawing_needs(tmp_path):
    cfg = DemoConfig(population="s2-mix", ensemble=str(tmp_path / "ensemble.pt"))
    meta = simulate.build_meta(cfg, ["fcp_s36_1", "hsp9_w1"], "fcp_s36_1", _Kitchen(), cfg.ensemble)
    assert meta["terrain"] == ["XPX", "X X"] and meta["cook_time"] == 20 and meta["horizon"] == 3
    assert meta["names"] == ["fcp_s36_1", "hsp9"] and meta["member_kind"] == "generalists"
    assert meta["other_short"] == "FCP seed 1" and meta["versus_is_member"]
    assert meta["reference"] is None, "a checkpoint given by path has no stored evaluation"


# --- prepare, with stand-ins for the policies and the kitchen ---------------------


@pytest.fixture
def stand_ins(monkeypatch, tmp_path):
    """Fake members, partner, network and kitchen behind the functions ``prepare`` imports."""
    pytest.importorskip("torch")
    import torch

    from adhoc_teamwork import experiment
    from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder
    from adhoc_teamwork.ensemble import checkpoint
    from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting
    from adhoc_teamwork.envs import zsceval_adapter
    from adhoc_teamwork.population import zsceval_pool
    from adhoc_teamwork.population.policy_pool import PolicyPool
    from adhoc_teamwork.tests.helpers import one_hot_policy

    def fake_load(paths, layout, pool_root=None, device=torch.device("cpu")):
        pool = PolicyPool()
        for i, name in enumerate(paths):
            pool.add(name, one_hot_policy(i))
        return pool

    class _SeededKitchen(_Kitchen):
        def reset(self, seed=None):
            torch.manual_seed(seed)
            return super().reset()

    networks = (TrajectoryEncoder(4, 3), ConstantWeighting(2), ["m0", "m1"])
    monkeypatch.setenv("ADHOC_SCRATCH", str(tmp_path))
    monkeypatch.setattr(zsceval_pool, "load_pool", fake_load)
    monkeypatch.setattr(zsceval_adapter, "make_overcooked_env", lambda layout: _SeededKitchen())
    monkeypatch.setattr(checkpoint, "load_ensemble_checkpoint", lambda path: networks)
    monkeypatch.setattr(experiment, "population_paths", lambda *args: {"m0": "", "m1": ""})
    monkeypatch.setattr(experiment, "heldout_partner_groups", lambda *args: {"biased": {"bias6_mid": ""}})
    monkeypatch.setattr(experiment, "baseline_paths", lambda layout: {"fcp_s36_3": ""})
    return networks


def test_both_teams_play_a_whole_episode(stand_ins, capsys):
    meta, sources = simulate.prepare(DemoConfig(position=0))
    frames = {team: list(source) for team, source in sources.items()}
    assert {team: len(f) for team, f in frames.items()} == {"adaptive": 4, "other": 4}
    assert frames["adaptive"][0]["weights"] == [0.5, 0.5], "our agent shows its weights"
    assert frames["other"][0]["weights"] is None, "the team with fixed weights has none to show"
    assert meta["names"] == ["m0", "m1"] and meta["versus"] == "fixed"
    capsys.readouterr()


def test_an_existing_agent_can_be_the_other_team(stand_ins, capsys):
    meta, _ = simulate.prepare(DemoConfig(versus="fcp_s36_3"))
    assert meta["other_short"] == "FCP seed 3"
    capsys.readouterr()


@pytest.mark.parametrize(
    "bad, problem", [(dict(partner="me"), "held-out partner"), (dict(versus="me"), "existing agent")]
)
def test_unknown_partners_and_agents_are_refused(stand_ins, bad, problem, capsys):
    with pytest.raises(DemoError, match=problem):
        simulate.prepare(DemoConfig(**bad))
    capsys.readouterr()


def test_a_network_of_another_population_is_refused(stand_ins, monkeypatch, capsys):
    from adhoc_teamwork.ensemble import checkpoint

    monkeypatch.setattr(checkpoint, "load_ensemble_checkpoint", lambda path: (*stand_ins[:2], ["m1", "m0"]))
    with pytest.raises(DemoError, match="was trained on"):
        simulate.prepare(DemoConfig())
    capsys.readouterr()
