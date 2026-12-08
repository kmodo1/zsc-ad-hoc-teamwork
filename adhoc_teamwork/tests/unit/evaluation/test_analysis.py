"""Unit tests for evaluation/analysis.py, on a small hand-made experiment.

Usage:
    pytest adhoc_teamwork/tests/unit/evaluation/test_analysis.py
"""

import json
import os

import pytest

from adhoc_teamwork.evaluation import analysis
from adhoc_teamwork.evaluation.analysis import build_population_steps, build_summary, load_experiment

PARTNERS = {"biased": ["bias1_mid", "bias1_final", "bias2_mid"], "e3t": ["e3t_1"]}
ALL = [p for group in PARTNERS.values() for p in group]


def _write(path, values):
    """``values``: {method: return with every partner, or {partner: return}}."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for method, value in values.items():
            for partner, v in value.items() if isinstance(value, dict) else [(p, value) for p in ALL]:
                for position in (0, 1):
                    f.write(
                        json.dumps({"method": method, "partner": partner, "position": position, "returns": [v]}) + "\n"
                    )


def _write_arm(root, arm, seed, values, learned_weights=None):
    folder = os.path.join(root, "lay", "pop", arm, f"seed{seed}", "eval")
    _write(os.path.join(folder, "results.jsonl"), values)
    if learned_weights is not None:
        with open(os.path.join(folder, "learned_static_weights.json"), "w") as f:
            json.dump(learned_weights, f)


@pytest.fixture
def root(tmp_path):
    """Two members, two baselines, a main arm with two seeds, and ablated and evolved arms."""
    root = str(tmp_path)
    population = os.path.join(root, "lay", "pop", "population_eval")
    # Member a is better on average, member b with e3t_1.
    sub_a = {"bias1_mid": 10.0, "bias1_final": 10.0, "bias2_mid": 40.0, "e3t_1": 0.0}
    sub_b = {"bias1_mid": 20.0, "bias1_final": 20.0, "bias2_mid": 0.0, "e3t_1": 5.0}
    _write(
        os.path.join(population, "results.jsonl"),
        {"sub_a": sub_a, "sub_b": sub_b, "static_ensemble": 12.0, "static_ensemble_argmax": 14.0},
    )
    with open(os.path.join(population, "partner_groups.json"), "w") as f:
        json.dump(PARTNERS, f)
    _write(
        os.path.join(root, "lay", "baselines", "results.jsonl"), {"fcp_s36_1": 20.0, "fcp_s36_2": 24.0, "e3t_1": 30.0}
    )
    _write(os.path.join(root, "lay", "baselines_argmax", "results.jsonl"), {"fcp_s36_1": 26.0})
    _write_arm(root, "main", 0, {"adaptive_ensemble": 30.0, "learned_static_ensemble": 15.0}, [0.2, 0.8])
    _write_arm(root, "main", 1, {"adaptive_ensemble": 32.0, "learned_static_ensemble": 17.0}, [0.9, 0.1])
    _write_arm(root, "main-memoryless", 0, {"adaptive_ensemble": 25.0})
    _write_arm(root, "main-static", 0, {"adaptive_ensemble": 18.0})
    _write_arm(root, "cmaes", 0, {"evolved_static_ensemble": 19.0})
    _write_arm(root, "running", 0, {"adaptive_ensemble": {"bias1_mid": 99.0}})
    return root


@pytest.fixture
def experiment(root):
    return load_experiment(root, "lay", "pop")


@pytest.fixture
def summary(experiment):
    return build_summary(experiment)


# --- loading ---------------------------------------------------------------------


def test_arms_are_the_folders_with_evaluated_seeds(experiment):
    assert experiment.arms == ["cmaes", "main", "main-memoryless", "main-static", "running"]


def test_seeds_become_members_of_one_family(experiment):
    assert experiment.scores["main/adaptive_ensemble"]["bias1_mid"] == [30.0, 32.0]


def test_baseline_seeds_become_members_and_argmax_is_kept_apart(experiment):
    assert experiment.scores["fcp_s36"]["e3t_1"] == [20.0, 24.0]
    assert experiment.scores["fcp_s36_argmax"]["e3t_1"] == [26.0]


def test_the_oracle_picks_the_best_member_per_partner(experiment):
    assert experiment.scores["oracle_best_sub_policy"]["bias1_mid"] == [20.0]
    assert experiment.scores["oracle_best_sub_policy"]["bias2_mid"] == [40.0]


def test_the_best_fixed_member_is_chosen_for_each_group(experiment):
    assert experiment.group_scores("biased")["best_fixed_sub_policy"]["bias2_mid"] == [40.0], "member a"
    assert experiment.group_scores("e3t")["best_fixed_sub_policy"]["e3t_1"] == [5.0], "member b"


def test_the_favored_member_of_each_seed_comes_from_its_weights(experiment):
    # Seed 0 favored member b, seed 1 member a.
    assert experiment.scores["main/top_learned_sub_policy"]["bias1_mid"] == [20.0, 10.0]


def test_missing_baselines_are_no_error(root):
    os.remove(os.path.join(root, "lay", "baselines_argmax", "results.jsonl"))
    assert "fcp_s36_argmax" not in load_experiment(root, "lay", "pop").scores


# --- selecting -------------------------------------------------------------------


def test_partially_finished_families_are_incomplete():
    assert analysis.complete_partners(["p1", "p2"], {"p1": [1.0, 2.0], "p2": [3.0, 4.0]})
    assert not analysis.complete_partners(["p1", "p2"], {"p1": [1.0]})
    assert not analysis.complete_partners(["p1", "p2"], {"p1": [1.0, 2.0], "p2": [3.0]})


def test_a_group_is_not_compared_with_baselines_that_are_in_it(experiment):
    assert "e3t" in analysis.baseline_families_for("biased", experiment.scores)
    assert "e3t" not in analysis.baseline_families_for("e3t", experiment.scores)


def test_the_best_baseline_has_the_same_action_rule(summary):
    assert summary["best_baselines"]["biased"] == {"best_baseline": "e3t", "best_baseline_argmax": "fcp_s36_argmax"}


def test_without_candidates_there_is_no_best_baseline():
    assert analysis.best_baseline({}, ["fcp_s36"], argmax=False) is None


# --- summarizing -----------------------------------------------------------------


def test_group_rows_are_sorted_and_leave_out_unfinished_families(summary):
    rows = summary["groups"]["biased"]
    means = [row["mean"] for row in rows.values()]
    assert means == sorted(means, reverse=True)
    assert rows["main/adaptive_ensemble"] == {"mean": 31.0, "std_across_seeds": pytest.approx(2**0.5), "n_seeds": 2}
    assert "running/adaptive_ensemble" not in rows


def test_comparisons_are_paired_differences(summary):
    comparisons = summary["comparisons"]["main/adaptive_ensemble"]
    assert comparisons["static_ensemble"]["mean_difference"] == 19.0
    assert comparisons["best_baseline"]["mean_difference"] == 1.0
    assert comparisons["main/learned_static_ensemble"]["mean_difference"] == 15.0


def test_evolved_weights_are_compared_with_the_references(summary):
    assert summary["comparisons"]["cmaes/evolved_static_ensemble"]["static_ensemble"]["mean_difference"] == 7.0


def test_only_the_primary_group_is_compared_with_every_baseline(summary):
    assert "fcp_s36" in summary["comparisons"]["main/adaptive_ensemble"]
    assert "fcp_s36" not in summary["group_comparisons"]["e3t"]["main/adaptive_ensemble"]
    assert "biased" not in summary["group_comparisons"], "not stored twice"


def test_ablations_compare_the_complete_arm_with_each_ablated_one(summary):
    assert summary["ablations"]["main-memoryless/adaptive_ensemble"]["mean_difference"] == 6.0
    assert summary["ablations"]["main-static/adaptive_ensemble"]["mean_difference"] == 13.0


def test_partner_means_average_the_seeds(summary):
    assert summary["partner_means"]["main/adaptive_ensemble"]["e3t_1"] == 31.0
    assert summary["partner_means"]["best_fixed_sub_policy@e3t"]["e3t_1"] == 5.0


def test_population_steps_hold_what_needs_no_network(experiment, summary):
    steps = build_population_steps(experiment, summary)
    assert steps["means"]["static_ensemble"] == 12.0
    assert steps["steps"]["argmax_on_ensemble"]["mean_difference"] == 2.0
    assert steps["baseline_means"] == {"e3t": 30.0, "fcp_s36": 22.0, "fcp_s36_argmax": 26.0}


def test_rounding_reaches_every_nested_float():
    assert analysis.rounded({"a": [1.23456, {"b": 2.0}], "c": "x", "d": 3}) == {
        "a": [1.235, {"b": 2.0}],
        "c": "x",
        "d": 3,
    }
