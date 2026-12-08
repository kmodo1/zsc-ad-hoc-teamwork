"""Unit tests for scripts/benchmark_overcooked.py, with small stand-ins for the
environment and policies.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_benchmark_overcooked.py
"""

import json
import os

import numpy as np
import pytest
import torch

pytest.importorskip("zsceval")  # the partner groups come from ZSC-Eval's benchmark set

from adhoc_teamwork import experiment  # noqa: E402
from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder  # noqa: E402
from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting  # noqa: E402
from adhoc_teamwork.envs.vec_env import VecEnv  # noqa: E402
from adhoc_teamwork.population.policy_pool import PolicyPool  # noqa: E402
from adhoc_teamwork.scripts import benchmark_overcooked as script  # noqa: E402
from adhoc_teamwork.tests.helpers import FixedActionAgent, TargetActionEnv, one_hot_policy  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture
def pool():
    """Member k always takes action k."""
    pool = PolicyPool()
    for k in range(2):
        pool.add(f"m{k}", one_hot_policy(k))
    return pool


def _args(*extra, what="population"):
    return script.parse_args(["--what", what, "--layout", "unident_s", "--out", "o", "--device", "cpu", *extra])


def _weights_file(tmp_path, members=("m0", "m1"), weights=(0.25, 0.75)):
    path = str(tmp_path / "weights.json")
    with open(path, "w") as f:
        json.dump({"members": list(members), "weights": list(weights)}, f)
    return path


# --- arguments -------------------------------------------------------------------


@pytest.mark.parametrize("what", ["ensemble", "static"])
def test_trained_methods_need_their_file(what, capsys):
    with pytest.raises(SystemExit):
        _args(what=what)
    assert f"--what {what} needs" in capsys.readouterr().err


def test_unknown_populations_are_rejected(capsys):
    with pytest.raises(SystemExit):
        _args("--population", "nobody")
    capsys.readouterr()


# --- methods ---------------------------------------------------------------------


def test_both_action_rules_come_from_one_constructor():
    made = []
    methods = script.with_both_action_rules("m", lambda argmax_actions=False: made.append(argmax_actions))
    methods["m"](), methods["m_argmax"]()
    assert made == [False, True]


@pytest.mark.parametrize("argmax", [False, True])
def test_every_baseline_acts_alone(pool, argmax):
    methods = script.baseline_methods(pool, CPU, argmax)
    assert list(methods) == ["m0", "m1"]
    assert methods["m1"]().policy is pool["m1"] and methods["m1"]().argmax_actions is argmax


def test_a_population_is_evaluated_member_by_member_and_as_uniform_ensembles(pool):
    methods = script.population_methods(pool, CPU)
    assert list(methods) == [
        "sub_m0",
        "sub_m1",
        "subargmax_m0",
        "subargmax_m1",
        "static_ensemble",
        "static_ensemble_argmax",
        "static_ensemble_vote",
    ]
    assert methods["static_ensemble"]().weights.tolist() == [0.5, 0.5]
    assert methods["subargmax_m0"]().argmax_actions and not methods["sub_m0"]().argmax_actions


def test_a_trained_network_is_evaluated_blending_and_selecting(pool, monkeypatch):
    networks = (TrajectoryEncoder(4, 3), ConstantWeighting(2), ["m0", "m1"])
    monkeypatch.setattr(script, "load_ensemble_checkpoint", lambda path, device: networks)
    methods = script.ensemble_methods(pool, "e.pt", CPU)
    assert list(methods) == [
        "adaptive_ensemble",
        "adaptive_ensemble_argmax",
        "policy_selection",
        "policy_selection_argmax",
    ]
    assert methods["adaptive_ensemble"]().sub_policies == [pool["m0"], pool["m1"]]


def test_a_network_trained_on_another_population_is_refused(pool, monkeypatch):
    networks = (TrajectoryEncoder(4, 3), ConstantWeighting(2), ["m1", "m0"])
    monkeypatch.setattr(script, "load_ensemble_checkpoint", lambda path, device: networks)
    with pytest.raises(AssertionError):
        script.ensemble_methods(pool, "e.pt", CPU)


def test_fixed_weights_are_evaluated_with_both_action_rules(pool):
    methods = script.static_methods("evolved", pool, np.array([0.25, 0.75]), CPU)
    assert list(methods) == ["evolved", "evolved_argmax"]
    assert methods["evolved"]().weights.tolist() == [0.25, 0.75] and methods["evolved_argmax"]().argmax_actions


# --- fixed weights ---------------------------------------------------------------


def test_evolved_weights_are_read_in_the_populations_order(tmp_path):
    assert script.load_static_weights(_weights_file(tmp_path), ["m0", "m1"]).tolist() == [0.25, 0.75]


def test_weights_of_another_population_are_refused(tmp_path):
    with pytest.raises(ValueError):
        script.load_static_weights(_weights_file(tmp_path), ["m1", "m0"])


def _ensemble_args(tmp_path):
    with open(tmp_path / "config.json", "w") as f:
        json.dump({"train_partners": "sp"}, f)
    return _args("--ensemble", str(tmp_path / "ensemble.pt"), "--population", "s2-mix", what="ensemble")


def _adaptive(weights):
    from adhoc_teamwork.ensemble.adaptive_ensemble_agent import AdaptiveEnsembleAgent

    weighting = ConstantWeighting(2)
    weighting.free_logits.data = torch.log(torch.tensor(weights))
    return AdaptiveEnsembleAgent([one_hot_policy(0), one_hot_policy(1)], TrajectoryEncoder(4, 3), weighting)


def test_average_weights_are_taken_over_the_training_partners(tmp_path, pool):
    args = _ensemble_args(tmp_path)
    args.out = str(tmp_path)
    loaded = []

    def load(paths):
        loaded.append(paths)
        return pool

    vec_env = VecEnv(lambda: TargetActionEnv(horizon=3), 2)
    weights = script.mean_weights_on_training_partners(args, lambda: _adaptive([0.2, 0.8]), vec_env, CPU, load)
    assert np.allclose(weights, [0.2, 0.8]) and np.isclose(weights.sum(), 1.0)
    assert loaded == [experiment.train_partner_paths("sp", "unident_s")]


def test_average_weights_are_cached(tmp_path):
    args = _ensemble_args(tmp_path)
    args.out = str(tmp_path)
    (tmp_path / "learned_static_weights.json").write_text("[0.1, 0.9]")
    weights = script.mean_weights_on_training_partners(args, None, None, CPU, None)
    assert np.allclose(weights, [0.1, 0.9])


def test_weight_traces_average_episodes_at_each_step(tmp_path):
    path = str(tmp_path / "traces.npz")
    vec_env = VecEnv(lambda: TargetActionEnv(horizon=3), 2)
    script.save_weight_traces(path, vec_env, lambda: _adaptive([0.2, 0.8]), {"p": lambda: FixedActionAgent(0)}, seed=0)
    assert np.allclose(np.load(path)["p"], [[0.2, 0.8]] * 3)


# --- partners --------------------------------------------------------------------


def test_baselines_meet_every_group_and_populations_only_held_out_ones():
    assert set(script.select_partner_groups(_args(what="baselines"))) == set(experiment.all_partner_groups("unident_s"))
    assert "self_play" not in script.select_partner_groups(_args("--population", "s2-mix"))


def test_groups_can_be_chosen():
    assert list(script.select_partner_groups(_args("--partner-groups", "e3t", "biased"))) == ["e3t", "biased"]


def test_a_partners_seed_does_not_depend_on_which_others_are_evaluated():
    every = [name for group in experiment.all_partner_groups("unident_s").values() for name in group]
    seeds = script.fixed_partner_seeds("unident_s", every, seed=3)
    assert len(set(seeds.values())) == len(every)
    assert script.fixed_partner_seeds("unident_s", ["e3t_1"], seed=3) == {"e3t_1": seeds["e3t_1"]}


# --- main ------------------------------------------------------------------------


def test_main_evaluates_evolved_weights_on_the_chosen_partners(tmp_path, monkeypatch):
    def fake_load(paths, layout, pool_root=None, device=None):
        pool = PolicyPool()
        for i, name in enumerate(paths):
            pool.add(name, one_hot_policy(i % 3))
        return pool

    monkeypatch.setattr(script, "load_pool", fake_load)
    monkeypatch.setattr(script, "make_overcooked_env", lambda layout: TargetActionEnv(horizon=2))
    members = list(experiment.population_paths("s2-mix", "unident_s"))
    weights = _weights_file(tmp_path, members, [1 / 12] * 12)
    out = str(tmp_path / "eval")
    script.main(
        ["--what", "static", "--layout", "unident_s", "--population", "s2-mix", "--weights", weights, "--out", out]
        + ["--partner-groups", "e3t", "--n-episodes", "1", "--device", "cpu"]
    )
    with open(os.path.join(out, "results.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    assert {r["method"] for r in rows} == {"evolved_static_ensemble", "evolved_static_ensemble_argmax"}
    assert len(rows) == 2 * 5 * 2, "methods x E3T partners x positions"
    with open(os.path.join(out, "partner_groups.json")) as f:
        assert json.load(f) == {"e3t": [f"e3t_{i}" for i in range(1, 6)]}
