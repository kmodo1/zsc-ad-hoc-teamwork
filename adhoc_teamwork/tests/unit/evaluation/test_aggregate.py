"""Unit tests for evaluation/aggregate.py.

Usage:
    pytest adhoc_teamwork/tests/unit/evaluation/test_aggregate.py
"""

import numpy as np

from adhoc_teamwork.evaluation.aggregate import (
    best_fixed_sub_policy,
    family_partner_scores,
    group_summary,
    holm_adjust,
    mean_over_members,
    method_family,
    oracle_best_sub_policy,
    paired_bootstrap_difference,
    partner_cluster,
    population_steps,
    sign_flip_p_value,
    uniform_vs_baselines,
)


def test_method_family_groups_seeds_of_one_algorithm():
    assert method_family("traj_s36_3") == "traj_s36"
    assert method_family("mappo_sp2_final") == "mappo"
    assert method_family("sub_traj4_final") == "single_sub_policy"
    assert method_family("subargmax_traj4_final") == "single_sub_policy_argmax"
    assert method_family("static_ensemble") == "static_ensemble"
    assert method_family("static_ensemble_vote") == "static_ensemble_vote"
    assert method_family("cole_s75_2") == "cole_s75"
    assert method_family("e3t_4") == "e3t"


def test_family_scores_and_summary():
    tables = [{"traj_s36_1": {"p1": 10.0, "p2": 20.0}, "traj_s36_2": {"p1": 30.0, "p2": 40.0}}]
    scores = family_partner_scores(tables)
    assert scores["traj_s36"] == {"p1": [10.0, 30.0], "p2": [20.0, 40.0]}
    summary = group_summary(scores["traj_s36"], ["p1", "p2"])
    assert summary["mean"] == 25.0
    assert summary["n_seeds"] == 2
    assert np.isclose(summary["std_across_seeds"], np.std([15.0, 35.0], ddof=1))


def test_oracle_takes_best_sub_policy_per_partner_and_ignores_other_methods():
    table = {
        "sub_a": {"p1": 10.0, "p2": 0.0},
        "sub_b": {"p1": 0.0, "p2": 5.0},
        "subargmax_a": {"p1": 99.0, "p2": 99.0},
        "static_ensemble": {"p1": 99.0, "p2": 99.0},
    }
    assert oracle_best_sub_policy(table) == {"p1": 10.0, "p2": 5.0}


def test_best_fixed_sub_policy_is_one_policy_not_a_per_partner_max():
    table = {
        "sub_a": {"p1": 10.0, "p2": 0.0},
        "sub_b": {"p1": 6.0, "p2": 6.0},
        "static_ensemble": {"p1": 99.0, "p2": 99.0},
    }
    assert best_fixed_sub_policy(table, ["p1", "p2"]) == {"p1": 6.0, "p2": 6.0}


def test_paired_bootstrap_detects_consistent_difference_and_not_a_lucky_one():
    partners = [f"p{i}" for i in range(20)]
    base = {p: float(i * 10) for i, p in enumerate(partners)}
    consistent = paired_bootstrap_difference({p: v + 5.0 for p, v in base.items()}, base, partners)
    assert consistent["ci95_low"] == consistent["ci95_high"] == consistent["mean_difference"] == 5.0
    assert consistent["partners_better"] == 20

    one_partner = dict(base)
    one_partner["p0"] += 100.0
    lucky = paired_bootstrap_difference(one_partner, base, partners)
    assert lucky["mean_difference"] == 5.0
    assert lucky["ci95_low"] == 0.0, "a difference from one partner must not look significant"


def test_bootstrap_resamples_agents_not_their_checkpoints():
    # Two agents, one with a large difference at both checkpoints. Treating the
    # four checkpoints as independent would understate the uncertainty.
    partners = ["bias1_mid", "bias1_final", "bias2_mid", "bias2_final"]
    a = {"bias1_mid": 10.0, "bias1_final": 10.0, "bias2_mid": 0.0, "bias2_final": 0.0}
    b = {p: 0.0 for p in partners}
    result = paired_bootstrap_difference(a, b, partners)
    assert result["n_independent_partners"] == 2
    assert result["n_partners"] == 4
    assert result["ci95_low"] == 0.0 and result["ci95_high"] == 10.0


def test_population_steps_separate_argmax_from_ensembling():
    partners = ["bias1_mid", "bias1_final", "bias2_mid", "bias2_final"]

    def family(*member_values):
        return {p: list(member_values) for p in partners}

    scores = {
        "single_sub_policy": family(100.0, 120.0),  # mean 110
        "single_sub_policy_argmax": family(110.0, 130.0),  # mean 120
        "static_ensemble": family(130.0),
        "static_ensemble_argmax": family(170.0),
    }
    steps = population_steps(scores, partners)
    assert steps["ensembling_sampled"]["mean_difference"] == 20.0
    assert steps["ensembling_argmax"]["mean_difference"] == 50.0
    assert steps["argmax_on_ensemble"]["mean_difference"] == 40.0
    assert steps["argmax_on_single"]["mean_difference"] == 10.0
    assert steps["argmax_interaction"]["mean_difference"] == 30.0


def test_population_steps_skip_families_without_results():
    partners = ["p1", "p2"]
    scores = {
        "single_sub_policy": {"p1": [1.0], "p2": [2.0]},
        "static_ensemble": {"p1": [3.0], "p2": [4.0]},
        "static_ensemble_argmax": {"p1": [5.0]},
    }
    assert set(population_steps(scores, partners)) == {"ensembling_sampled"}


def test_uniform_ensemble_compares_with_baselines_like_for_like():
    partners = ["p1", "p2"]

    def family(value):
        return {p: [value] for p in partners}

    scores = {
        "static_ensemble": family(10.0),
        "static_ensemble_argmax": family(30.0),
        "e3t": family(4.0),
        "e3t_argmax": family(25.0),
        "cole_s75": {"p1": [1.0]},  # unfinished, so left out
    }
    result = uniform_vs_baselines(scores, partners)
    assert set(result["static_ensemble"]) == {"e3t"}
    assert result["static_ensemble"]["e3t"]["mean_difference"] == 6.0
    assert set(result["static_ensemble_argmax"]) == {"e3t_argmax"}
    assert result["static_ensemble_argmax"]["e3t_argmax"]["mean_difference"] == 5.0


def test_sign_flip_p_value_is_exact_for_small_samples():
    assert sign_flip_p_value(np.ones(10)) == 2 / 1024, "only all-positive and all-negative are as extreme"
    assert sign_flip_p_value(np.ones(5)) == 2 / 32, "5 partners can never reach 0.05"
    assert sign_flip_p_value(np.zeros(6)) == 1.0
    assert sign_flip_p_value(np.array([1.0, -1.0, 1.0, -1.0])) == 1.0
    assert 0.0 < sign_flip_p_value(np.ones(30)) < 0.001, "Monte Carlo above 16 differences"


def test_holm_adjustment_is_monotone_and_capped():
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adjusted == {"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5}
    assert holm_adjust({"a": 0.6, "b": 0.7}) == {"a": 1.0, "b": 1.0}


def test_paired_difference_reports_p_value_over_distinct_agents():
    partners = [f"bias{i}_{t}" for i in range(10) for t in ("mid", "final")]
    base = {p: 0.0 for p in partners}
    result = paired_bootstrap_difference({p: 1.0 for p in partners}, base, partners)
    assert result["p_value"] == 2 / 1024, "10 agents, not 20 checkpoints"


def test_partner_cluster_strips_the_checkpoint_tag():
    assert partner_cluster("bias3_mid") == partner_cluster("bias3_final") == "bias3"
    assert partner_cluster("cole_s25_1") == "cole_s25_1"


def test_mean_over_members_averages_each_partner():
    assert mean_over_members({"p1": [1.0, 3.0], "p2": [5.0]}) == {"p1": 2.0, "p2": 5.0}


def test_a_single_seed_has_no_spread():
    assert group_summary({"p1": [4.0]}, ["p1"])["std_across_seeds"] == 0.0


def test_the_bootstrap_interval_is_reproducible():
    partners = [f"p{i}" for i in range(6)]
    a = {p: float(i) for i, p in enumerate(partners)}
    b = {p: 0.0 for p in partners}
    assert paired_bootstrap_difference(a, b, partners) == paired_bootstrap_difference(a, b, partners)
