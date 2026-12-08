"""Turns one experiment directory (a layout and a population) into a summary.

This module does the computing; ``scripts/analyze_overcooked.py`` prints and plots
the result. Expects the directories that ``slurm/submit_overcooked.sh`` produces::

    <root>/<layout>/baselines/results.jsonl
    <root>/<layout>/baselines_argmax/results.jsonl
    <root>/<layout>/<population>/population_eval/{results.jsonl, partner_groups.json}
    <root>/<layout>/<population>/<arm>/seed<S>/eval/results.jsonl

An *arm* is one way of training (e.g. ``actor_critic-sp+biased``). Every method of
an arm is one family, ``<arm>/<method>``, whose members are the training seeds.
An experiment can be analyzed while it is still running: families that do not have
a result for every seed and partner of a group are left out of that group.

Usage:
    experiment = load_experiment("/scratch/runs", "unident_s", "hsp-w1")
    summary = build_summary(experiment)
    steps = build_population_steps(experiment, summary)
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from adhoc_teamwork.evaluation.aggregate import (
    BASELINE_FAMILIES,
    best_fixed_sub_policy,
    family_partner_scores,
    group_summary,
    mean_over_members,
    oracle_best_sub_policy,
    paired_bootstrap_difference,
    population_steps,
    uniform_vs_baselines,
)
from adhoc_teamwork.evaluation.benchmark import load_table
from adhoc_teamwork.experiment import GROUP_SEEN_BY_BASELINES

Scores = Dict[str, Dict[str, List[float]]]  # {family: {partner: [score of each member]}}

PRIMARY_GROUP = "biased"
POPULATION_FAMILIES = (
    "single_sub_policy",
    "single_sub_policy_argmax",
    "static_ensemble",
    "static_ensemble_argmax",
    "static_ensemble_vote",
)
# Methods of a training arm that get paired comparisons with the references below.
ENSEMBLE_METHODS = (
    "adaptive_ensemble",
    "adaptive_ensemble_argmax",
    "policy_selection",
    "policy_selection_argmax",
    "learned_static_ensemble",
    "learned_static_ensemble_argmax",
    "evolved_static_ensemble",
    "evolved_static_ensemble_argmax",
)
REFERENCE_FAMILIES = (
    "static_ensemble",
    "static_ensemble_argmax",
    "single_sub_policy",
    "best_fixed_sub_policy",
    "oracle_best_sub_policy",
)
# What each ablated arm's name ends with; its complete arm is the rest of the name.
ABLATION_SUFFIXES = ("-memoryless", "-no_partner_action", "-static")
ABLATED_METHODS = ("adaptive_ensemble", "adaptive_ensemble_argmax", "policy_selection", "policy_selection_argmax")


@dataclass
class Experiment:
    """All results of one layout and population."""

    layout: str
    population: str
    directory: str
    partner_groups: Dict[str, List[str]]
    population_table: Dict[str, Dict[str, float]]  # members and uniform ensembles
    scores: Scores
    arms: List[str]
    # The best single member in hindsight, chosen separately for each group.
    best_fixed: Dict[str, Dict[str, List[float]]]

    def group_scores(self, group: str) -> Scores:
        """Every family, with the best fixed sub-policy chosen for this group."""
        return {**self.scores, "best_fixed_sub_policy": self.best_fixed[group]}


# --- loading -------------------------------------------------------------------


def _baseline_scores(layout_dir: str) -> Scores:
    """Baseline families, sampled and (with ``_argmax`` added to the name) argmax."""
    scores: Scores = {}
    for folder, suffix in (("baselines", ""), ("baselines_argmax", "_argmax")):
        path = os.path.join(layout_dir, folder, "results.jsonl")
        if os.path.exists(path):
            for family, family_scores in family_partner_scores([load_table(path)]).items():
                scores[f"{family}{suffix}"] = family_scores
    return scores


def eval_files(population_dir: str, arm: str) -> List[str]:
    """Result files of an arm's training seeds, in order."""
    return sorted(glob.glob(os.path.join(population_dir, arm, "seed*", "eval", "results.jsonl")))


def _add_table(scores: Scores, prefix: str, table: Dict[str, Dict[str, float]]) -> None:
    """Append one training seed's results to its families."""
    for method, partners in table.items():
        family = scores.setdefault(f"{prefix}/{method}", {})
        for partner, value in partners.items():
            family.setdefault(partner, []).append(value)


def top_learned_sub_policy(weights: Sequence[float], population_table: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Results of the sub-policy that training favored most. Unlike the best fixed
    sub-policy, this choice uses no evaluation results, so it is a fair comparison."""
    members = [m for m in population_table if m.startswith("sub_")]
    return population_table[members[int(np.argmax(weights))]]


def _add_arm(scores: Scores, population_dir: str, arm: str, population_table: Dict[str, Dict[str, float]]) -> None:
    for path in eval_files(population_dir, arm):
        _add_table(scores, arm, load_table(path))
        weights_path = os.path.join(os.path.dirname(path), "learned_static_weights.json")
        if os.path.exists(weights_path):
            with open(weights_path) as f:
                weights = json.load(f)
            _add_table(scores, arm, {"top_learned_sub_policy": top_learned_sub_policy(weights, population_table)})


def load_experiment(root: str, layout: str, population: str) -> Experiment:
    """Read every result file of one layout and population."""
    layout_dir = os.path.join(root, layout)
    population_dir = os.path.join(layout_dir, population)
    with open(os.path.join(population_dir, "population_eval", "partner_groups.json")) as f:
        partner_groups: Dict[str, List[str]] = json.load(f)
    population_table = load_table(os.path.join(population_dir, "population_eval", "results.jsonl"))

    scores = family_partner_scores([population_table])
    scores.update(_baseline_scores(layout_dir))
    scores["oracle_best_sub_policy"] = {p: [v] for p, v in oracle_best_sub_policy(population_table).items()}
    best_fixed = {
        group: {p: [v] for p, v in best_fixed_sub_policy(population_table, partners).items()}
        for group, partners in partner_groups.items()
    }
    scores["best_fixed_sub_policy"] = best_fixed[PRIMARY_GROUP]

    arms = sorted(d for d in os.listdir(population_dir) if eval_files(population_dir, d))
    for arm in arms:
        _add_arm(scores, population_dir, arm, population_table)
    return Experiment(layout, population, population_dir, partner_groups, population_table, scores, arms, best_fixed)


# --- selecting -----------------------------------------------------------------


def complete_partners(partners: Sequence[str], scores: Dict[str, List[float]]) -> bool:
    """True once every member has a result for every partner."""
    return all(p in scores for p in partners) and len({len(scores[p]) for p in partners}) == 1


def baseline_families_for(group: str, scores: Scores) -> List[str]:
    """Baseline families (sampled and argmax) that this group is held out from."""
    seen = set(GROUP_SEEN_BY_BASELINES.get(group, ()))
    families = [f for f in BASELINE_FAMILIES if f not in seen]
    return [f for f in families + [f"{f}_argmax" for f in families] if f in scores]


def best_baseline(group_rows: Dict[str, dict], families: Sequence[str], argmax: bool) -> Optional[str]:
    """The eligible baseline family with the best mean on a group, for one action rule."""
    candidates = [f for f in families if f.endswith("_argmax") == argmax and f in group_rows]
    return max(candidates, key=lambda f: group_rows[f]["mean"]) if candidates else None


# --- summarizing ---------------------------------------------------------------


def group_table(scores: Scores, partners: Sequence[str]) -> Dict[str, dict]:
    """{family: mean and spread over seeds} on one group, best first."""
    rows = {family: group_summary(s, partners) for family, s in scores.items() if complete_partners(partners, s)}
    return dict(sorted(rows.items(), key=lambda kv: -kv[1]["mean"]))


def _references_for(
    arm: str, method: str, references: Sequence[str], best: Dict[str, Optional[str]], scores: Scores
) -> Dict[str, str]:
    """{name to report under: family} of everything one method is compared with."""
    own = [f"{arm}/learned_static_ensemble", f"{arm}/learned_static_ensemble_argmax", f"{arm}/top_learned_sub_policy"]
    families = ([] if method.startswith(("learned_static", "evolved_static")) else own) + list(references)
    named = {family: family for family in families if family in scores}
    named.update({alias: family for alias, family in best.items() if family is not None})
    return named


def group_comparisons(
    scores: Scores,
    partners: Sequence[str],
    arms: Sequence[str],
    references: Sequence[str],
    best: Dict[str, Optional[str]],
) -> Dict[str, Dict[str, dict]]:
    """{arm/method: {reference: paired difference}} on one group."""
    comparisons = {}
    for arm in arms:
        for method in ENSEMBLE_METHODS:
            family = f"{arm}/{method}"
            if family not in scores or not complete_partners(partners, scores[family]):
                continue
            ours = mean_over_members(scores[family])
            comparisons[family] = {
                alias: paired_bootstrap_difference(ours, mean_over_members(scores[reference]), partners)
                for alias, reference in _references_for(arm, method, references, best, scores).items()
                if complete_partners(partners, scores[reference])
            }
    return comparisons


def partner_means(experiment: Experiment) -> Dict[str, Dict[str, float]]:
    """Per-partner means (over seeds) of every family, so that the report can pair
    any two of them. A partner is kept once every seed has a result for it."""
    best_fixed = {f"best_fixed_sub_policy@{group}": s for group, s in experiment.best_fixed.items()}
    all_partners = [p for group in experiment.partner_groups.values() for p in group]
    means = {}
    for family, s in {**experiment.scores, **best_fixed}.items():
        have = [p for p in all_partners if p in s]
        if have:
            n = max(len(s[p]) for p in have)
            means[family] = {p: round(float(np.mean(s[p])), 3) for p in have if len(s[p]) == n}
    return means


def ablation_differences(scores: Scores, arms: Sequence[str], partners: Sequence[str]) -> Dict[str, dict]:
    """{ablated arm/method: complete minus ablated}, same method and partners."""
    differences = {}
    for arm in arms:
        for suffix in ABLATION_SUFFIXES:
            base = arm[: -len(suffix)]
            if not arm.endswith(suffix) or base not in arms:
                continue
            for method in ABLATED_METHODS:
                complete, ablated = scores.get(f"{base}/{method}"), scores.get(f"{arm}/{method}")
                if (
                    complete
                    and ablated
                    and complete_partners(partners, complete)
                    and complete_partners(partners, ablated)
                ):
                    differences[f"{arm}/{method}"] = paired_bootstrap_difference(
                        mean_over_members(complete), mean_over_members(ablated), partners
                    )
    return differences


def build_summary(experiment: Experiment) -> dict:
    """Everything the tables and plots need, as one JSON-serializable dict."""
    summary = {
        "layout": experiment.layout,
        "population": experiment.population,
        "groups": {},
        "best_baselines": {},
        "group_comparisons": {},
    }
    for group, partners in experiment.partner_groups.items():
        summary["groups"][group] = group_table(experiment.group_scores(group), partners)

    # Is the adaptive ensemble better than its ablations and than each baseline the
    # group is held out from? Biased partners are the primary comparison; the other
    # groups test other generators.
    for group, partners in experiment.partner_groups.items():
        scores = experiment.group_scores(group)
        families = baseline_families_for(group, scores)
        best = {
            "best_baseline": best_baseline(summary["groups"][group], families, argmax=False),
            "best_baseline_argmax": best_baseline(summary["groups"][group], families, argmax=True),
        }
        summary["best_baselines"][group] = best
        references = [f for f in REFERENCE_FAMILIES if f in scores]
        # Every baseline on the primary group; elsewhere only the best, to keep summaries small.
        references += families if group == PRIMARY_GROUP else []
        summary["group_comparisons"][group] = group_comparisons(scores, partners, experiment.arms, references, best)

    # The primary group's comparisons keep their original key, and are not stored twice.
    summary["comparisons"] = summary["group_comparisons"].pop(PRIMARY_GROUP)
    summary["partner_groups"] = experiment.partner_groups
    summary["partner_means"] = partner_means(experiment)
    summary["ablations"] = ablation_differences(
        experiment.scores, experiment.arms, experiment.partner_groups[PRIMARY_GROUP]
    )
    return summary


def build_population_steps(experiment: Experiment, summary: dict) -> dict:
    """What ensembling and argmax contribute on their own; needs no trained network."""
    rows = summary["groups"][PRIMARY_GROUP]
    primary = experiment.partner_groups[PRIMARY_GROUP]
    return {
        "means": {f: rows[f]["mean"] for f in POPULATION_FAMILIES if f in rows},
        "baseline_means": {f: row["mean"] for f, row in rows.items() if f.removesuffix("_argmax") in BASELINE_FAMILIES},
        "steps": population_steps(experiment.scores, primary),
        "vs_baselines": uniform_vs_baselines(experiment.scores, primary),
    }


def rounded(x, digits: int = 3):
    """Round every float in a nested structure, to keep summaries small enough to commit."""
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, dict):
        return {k: rounded(v, digits) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v, digits) for v in x]
    return x
