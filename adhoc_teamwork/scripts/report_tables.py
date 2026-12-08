#!/usr/bin/env python
"""Print the result tables of docs/RESULTS.md from
``results/overcooked/<layout>/<population>/summary.json``
(written by ``slurm/analyze_all.sh``).

Each cell that compares two methods is a mean paired difference over a group's
partners, with a 95% bootstrap CI over the distinct partner agents. Each column
of a table asks one question across layouts and populations, so it is one family
of comparisons: its p-values (exact sign-flip tests over the same agents) are
Holm-adjusted together, and a cell marked † is significant at 0.05 after that
correction. With 10 agents no p-value is below 2/1024, so a whole table as one
family could leave nothing significant by construction. Cells whose runs have
not finished are shown as "-".

Usage:
    python -m adhoc_teamwork.scripts.report_tables [--results adhoc_teamwork/results/overcooked] [--only NAME ...]
"""

from __future__ import annotations

import argparse
from typing import List, Optional

from adhoc_teamwork.evaluation.aggregate import paired_bootstrap_difference
from adhoc_teamwork.evaluation.reporting import Results, Table

LAYOUTS = ("unident_s", "random0_medium", "random3")
# The training partners of each population's main results.
MAIN_ARMS = {"traj-full10": "actor_critic-sp", "s2-mix": "actor_critic-sp+biased", "hsp-w1": "actor_critic-sp+biased"}
GROUP_NAMES = {
    "biased": "Biased",
    "mep": "MEP",
    "self_play": "Self-play",
    "traj": "TrajeDi",
    "cole": "COLE",
    "e3t": "E3T",
}
# Which partner group holds each training generator's unseen agents.
GENERATOR_GROUPS = {"sp": "self_play", "biased": "biased", "mep": "mep", "traj": "traj"}
MIXES = ("s2-mix", "mix-g8s4", "mix-g4s8", "mix-g4s4t4", "hsp-w1")
MIX_LABELS = {
    "s2-mix": "12 : 0 : 0",
    "mix-g8s4": "8 : 4 : 0",
    "mix-g4s8": "4 : 8 : 0",
    "mix-g4s4t4": "4 : 4 : 4",
    "hsp-w1": "0 : 10 : 0",
}


def code(s: str) -> str:
    """Markdown inline code."""
    return f"`{s}`"


def adaptive_vs_uniform(r: Results) -> Table:
    """Does learning the weights help, with the population held fixed?"""
    t = Table("Adaptive against uniform weights, same population", ["Layout", "Population", "Sampled", "Argmax"])
    for layout in LAYOUTS:
        for population, arm in MAIN_ARMS.items():
            t.add(
                code(layout),
                code(population),
                r.difference(layout, population, f"{arm}/adaptive_ensemble", "static_ensemble"),
                r.difference(layout, population, f"{arm}/adaptive_ensemble_argmax", "static_ensemble_argmax"),
            )
    return t


def adaptive_vs_best_baseline(r: Results) -> Table:
    """Is it better than the best existing method, with the same action rule?"""
    t = Table("Adaptive against the best baseline, like for like", ["Layout", "Population", "Sampled", "Argmax"])
    for layout in LAYOUTS:
        for population, arm in MAIN_ARMS.items():
            cells = []
            for method, argmax in (("adaptive_ensemble", False), ("adaptive_ensemble_argmax", True)):
                best = r.best_baseline(layout, population, "biased", argmax)
                cells.append(r.difference(layout, population, f"{arm}/{method}", best) if best else None)
            t.add(code(layout), code(population), *cells)
    return t


def encoder_ablations(r: Results) -> Table:
    """What do memory and the partner's actions contribute?"""
    t = Table(
        "Encoder ablations (complete encoder minus ablated one)",
        [
            "Layout",
            "Population",
            "No memory, sampled",
            "No memory, argmax",
            "Partner actions hidden, sampled",
            "Partner actions hidden, argmax",
        ],
    )
    for layout in LAYOUTS:
        for population, arm in (
            ("hsp-w1", "actor_critic-sp+biased"),
            ("s2-mix", "actor_critic-sp+biased"),
            ("traj-full10", "actor_critic-sp"),
        ):
            cells = [
                r.difference(layout, population, f"{arm}/{method}", f"{arm}-{ablation}/{method}")
                for ablation in ("memoryless", "no_partner_action")
                for method in ("adaptive_ensemble", "adaptive_ensemble_argmax")
            ]
            if any(cells):
                t.add(code(layout), code(population), *[c if c else "not run" for c in cells])
    return t


def training_partners(r: Results) -> Table:
    """How much do results depend on the training partners resembling the test partners?"""
    t = Table("Training partners: `hsp-w1` against uniform weights", ["Layout", "Trained against", "Sampled", "Argmax"])
    for layout in LAYOUTS:
        for arm, label in (
            ("actor_critic-sp", "Self-play only"),
            ("actor_critic-sp+biased", "Self-play + other biased agents"),
        ):
            t.add(
                code(layout),
                label,
                r.difference(layout, "hsp-w1", f"{arm}/adaptive_ensemble", "static_ensemble"),
                r.difference(layout, "hsp-w1", f"{arm}/adaptive_ensemble_argmax", "static_ensemble_argmax"),
            )
    return t


OTHER_GROUPS = ("mep", "self_play", "traj", "cole", "e3t")


def other_groups(r: Results) -> List[Table]:
    """The main runs on every held-out group but the biased one, argmax actions."""
    note = (
        'Each population\'s main training run, argmax actions. "n/a": the group overlaps the population or what its '
        "members trained with."
    )
    against_uniform = Table(
        "Other partner groups: adaptive against uniform weights",
        ["Layout", "Population"] + [GROUP_NAMES[g] for g in OTHER_GROUPS],
        note,
    )
    against_best = Table(
        "Other partner groups: adaptive against the best baseline",
        ["Layout", "Population"] + [GROUP_NAMES[g] for g in OTHER_GROUPS],
        note + " Baselines that trained with a group's agents are left out of it (MAPPO and FCP for self-play, TrajeDi "
        "for TrajeDi, E3T for E3T).",
    )
    for layout in LAYOUTS:
        for population, arm in MAIN_ARMS.items():
            groups = r.partners_by_group(layout, population)
            ours = f"{arm}/adaptive_ensemble_argmax"
            uniform_cells, best_cells = [], []
            for g in OTHER_GROUPS:
                if g not in groups:
                    uniform_cells.append("n/a")
                    best_cells.append("n/a")
                    continue
                best = r.best_baseline(layout, population, g, argmax=True)
                uniform_cells.append(r.difference(layout, population, ours, "static_ensemble_argmax", g))
                best_cells.append(r.difference(layout, population, ours, best, g) if best else None)
            against_uniform.add(code(layout), code(population), *uniform_cells)
            against_best.add(code(layout), code(population), *best_cells)
    return [against_uniform, against_best]


def generator_transfer(r: Results) -> List[Table]:
    """Does what the network learned carry over to a generator it never trained with?"""
    returns = Table(
        "Generator held out: `hsp-w1`, argmax actions, mean return",
        ["Layout", "Trained against"] + [GROUP_NAMES[g] for g in GROUP_NAMES],
        "Rows train against different generators; each column is a group of unseen partners. Training on all four "
        "generators balances them; the original two sets sample agents uniformly.",
    )
    arms = [
        ("actor_critic-sp", "Self-play"),
        ("actor_critic-sp+biased", "Self-play + biased"),
        ("actor_critic-all-gen", "All four"),
    ]
    arms += [
        (f"actor_critic-no-{g}", f"All but {GROUP_NAMES[GENERATOR_GROUPS[g]].lower() if g != 'sp' else 'self-play'}")
        for g in GENERATOR_GROUPS
    ]
    for layout in LAYOUTS:
        returns.add(
            code(layout),
            "*Uniform weights*",
            *[r.mean(layout, "hsp-w1", "static_ensemble_argmax", g) for g in GROUP_NAMES],
        )
        for arm, label in arms:
            returns.add(
                code(layout),
                label,
                *[r.mean(layout, "hsp-w1", f"{arm}/adaptive_ensemble_argmax", g) for g in GROUP_NAMES],
            )
    gaps = Table(
        "Generator held out: the cost of not having trained with it",
        [
            "Layout",
            "Held-out generator",
            "Trained with it",
            "Trained without it",
            "With minus without",
            "Without, against uniform",
        ],
        "`hsp-w1`, argmax actions, on the unseen agents of the held-out generator.",
    )
    for layout in LAYOUTS:
        for generator, group in GENERATOR_GROUPS.items():
            with_it, without = (
                "actor_critic-all-gen/adaptive_ensemble_argmax",
                f"actor_critic-no-{generator}/adaptive_ensemble_argmax",
            )
            gaps.add(
                code(layout),
                GROUP_NAMES[group],
                r.mean(layout, "hsp-w1", with_it, group),
                r.mean(layout, "hsp-w1", without, group),
                r.difference(layout, "hsp-w1", with_it, without, group),
                r.difference(layout, "hsp-w1", without, "static_ensemble_argmax", group),
            )
    return [returns, gaps]


def action_rules(r: Results) -> Table:
    """Does training with the evaluation's own action rule help?"""
    t = Table(
        "Training the way it acts",
        [
            "Layout",
            "Population",
            "Ensemble, argmax (noisy weights)",
            "Policy selection, sampled",
            "Policy selection, argmax",
        ],
        "Each cell: trained with the evaluation's action rule minus trained by sampling from the mixture, both evaluated "
        "the same way, on the biased partners. The annealed-temperature rule has its own table.",
    )
    for layout in LAYOUTS:
        for population, arm in MAIN_ARMS.items():
            t.add(
                code(layout),
                code(population),
                *[
                    r.difference(layout, population, f"{arm}-{rule}/{method}", f"{arm}/{method}")
                    for rule, method in (
                        ("argmax", "adaptive_ensemble_argmax"),
                        ("select", "policy_selection"),
                        ("select_argmax", "policy_selection_argmax"),
                    )
                ],
            )
    return t


def action_rule_returns(r: Results) -> Table:
    """The mean returns behind :func:`action_rules`."""
    t = Table(
        "Training the way it acts: mean return on the biased partners",
        [
            "Layout",
            "Population",
            "Uniform, argmax",
            "Ensemble, argmax (trained sampling / argmax)",
            "Policy selection, argmax (trained sampling / selecting)",
        ],
    )
    for layout in LAYOUTS:
        for population, arm in MAIN_ARMS.items():

            def pair(a, b):
                va, vb = r.mean(layout, population, a), r.mean(layout, population, b)
                return None if va is None or vb is None else f"{va:.1f} / {vb:.1f}"

            t.add(
                code(layout),
                code(population),
                r.mean(layout, population, "static_ensemble_argmax"),
                pair(f"{arm}/adaptive_ensemble_argmax", f"{arm}-argmax/adaptive_ensemble_argmax"),
                pair(f"{arm}/policy_selection_argmax", f"{arm}-select_argmax/policy_selection_argmax"),
            )
    return t


def policy_selection(r: Results) -> Table:
    """Does blending beat acting with the top-weighted member alone?"""
    t = Table(
        "Policy selection against the adaptive ensemble, argmax actions",
        ["Layout", "Population", "Selection", "Ensemble", "Ensemble minus selection"],
        "Mean return on the biased partners. Both use the same trained network (each population's main run); selection "
        "acts with the highest-weighted sub-policy, the ensemble with the weighted mixture.",
    )
    for layout in LAYOUTS:
        for population, arm in MAIN_ARMS.items():
            t.add(
                code(layout),
                code(population),
                r.mean(layout, population, f"{arm}/policy_selection_argmax"),
                r.mean(layout, population, f"{arm}/adaptive_ensemble_argmax"),
                r.difference(layout, population, f"{arm}/adaptive_ensemble_argmax", f"{arm}/policy_selection_argmax"),
            )
    return t


def mixed_populations(r: Results) -> Table:
    """What ratio of generalists, specialists and TrajeDi members works best?"""
    t = Table(
        "Mixed populations, argmax actions, biased partners",
        [
            "Layout",
            "Generalists : specialists : TrajeDi",
            "Uniform",
            "Adaptive (trained sampling)",
            "Adaptive (trained argmax)",
            "Adaptive (sampling) against uniform",
            "Adaptive (sampling) against best baseline",
        ],
    )
    for layout in LAYOUTS:
        for population in MIXES:
            arm = "actor_critic-sp+biased"
            best = r.best_baseline(layout, population, "biased", argmax=True)
            t.add(
                code(layout),
                MIX_LABELS[population],
                r.mean(layout, population, "static_ensemble_argmax"),
                r.mean(layout, population, f"{arm}/adaptive_ensemble_argmax"),
                r.mean(layout, population, f"{arm}-argmax/adaptive_ensemble_argmax"),
                r.difference(layout, population, f"{arm}/adaptive_ensemble_argmax", "static_ensemble_argmax"),
                r.difference(layout, population, f"{arm}/adaptive_ensemble_argmax", best) if best else None,
            )
    return t


def mixed_populations_other_groups(r: Results) -> Table:
    """The same question on partners from unseen generators."""
    t = Table(
        "Mixed populations on unseen generators, argmax actions",
        ["Layout", "Generalists : specialists : TrajeDi", "MEP", "COLE", "E3T", "Mean against `s2-mix`"],
        "Mean return of the adaptive ensemble (trained by sampling) on the groups every mix is held out from, then the "
        "difference from `s2-mix` over all their partners together.",
    )
    groups = ("mep", "cole", "e3t")
    for layout in LAYOUTS:
        for population in MIXES:
            arm = "actor_critic-sp+biased"
            ours = f"{arm}/adaptive_ensemble_argmax"
            pooled = {}
            for g in groups:
                a, b = r.scores(layout, population, ours, g), r.scores(layout, "s2-mix", ours, g)
                if a is None or b is None:
                    pooled = None
                    break
                pooled.update({p: (a[p], b[p]) for p in a})
            diff = (
                paired_bootstrap_difference(
                    {p: v[0] for p, v in pooled.items()}, {p: v[1] for p, v in pooled.items()}, sorted(pooled)
                )
                if pooled and population != "s2-mix"
                else None
            )
            t.add(code(layout), MIX_LABELS[population], *[r.mean(layout, population, ours, g) for g in groups], diff)
    return t


ANNEAL_POPULATIONS = {
    "hsp-w1": "actor_critic-sp+biased",
    "s2-mix": "actor_critic-sp+biased",
    "mix-g4s8": "actor_critic-sp+biased",
    "traj-full10": "actor_critic-sp",
}
ANNEAL_SCHEDULES = (
    ("anneal", "1 to 0.3"),
    ("anneal0.5", "1 to 0.5"),
    ("anneal0.7", "1 to 0.7"),
    ("anneal0.5-0.5", "0.5 throughout"),
)


def annealing(r: Results) -> List[Table]:
    """Saurav's anneal rule: sample from softmax(log(mixture) / T) while training."""
    schedules = Table(
        "Annealed temperature against training by sampling",
        ["Layout", "Population"] + [f"T {label}" for _, label in ANNEAL_SCHEDULES],
        "Argmax actions, biased partners. Each cell: trained at the annealed temperature minus trained by sampling (T = 1).",
    )
    for layout in LAYOUTS:
        for population, arm in ANNEAL_POPULATIONS.items():
            cells = [
                r.difference(
                    layout, population, f"{arm}-{rule}/adaptive_ensemble_argmax", f"{arm}/adaptive_ensemble_argmax"
                )
                for rule, _ in ANNEAL_SCHEDULES
            ]
            if any(cells):
                schedules.add(code(layout), code(population), *[c if c else "not run" for c in cells])
    arm, method = "actor_critic-sp+biased", "adaptive_ensemble_argmax"
    warm = Table(
        "Annealing from a trained network: `hsp-w1`",
        [
            "Layout",
            "Original",
            "Sampling, 1000 more",
            "Annealed 1 to 0.5, 1000 more",
            "Annealed minus sampling, from the same start",
            "Sampling 1000 more minus original",
            "From the trained network minus from scratch (both annealed)",
        ],
        "Argmax actions, biased partners. Both continuations start from each seed of the original run, which trained 1000 "
        'iterations by sampling; "from scratch" is the annealed 1 to 0.5 run without a warm start.',
        text_columns=1,
    )
    for layout in LAYOUTS:
        warm.add(
            code(layout),
            r.mean(layout, "hsp-w1", f"{arm}/{method}"),
            r.mean(layout, "hsp-w1", f"{arm}-ft/{method}"),
            r.mean(layout, "hsp-w1", f"{arm}-anneal0.5-ft/{method}"),
            r.difference(layout, "hsp-w1", f"{arm}-anneal0.5-ft/{method}", f"{arm}-ft/{method}"),
            r.difference(layout, "hsp-w1", f"{arm}-ft/{method}", f"{arm}/{method}"),
            r.difference(layout, "hsp-w1", f"{arm}-anneal0.5-ft/{method}", f"{arm}-anneal0.5/{method}"),
        )
    return [schedules, warm]


def reinforce(r: Results) -> Table:
    """The two policy-gradient estimators."""
    t = Table(
        "Actor-critic against REINFORCE",
        [
            "Layout",
            "Population",
            "REINFORCE, sampled",
            "Actor-critic minus REINFORCE, sampled",
            "REINFORCE, argmax",
            "Actor-critic minus REINFORCE, argmax",
        ],
    )
    for layout in LAYOUTS:
        for population, arm in MAIN_ARMS.items():
            other = arm.replace("actor_critic", "reinforce")
            t.add(
                code(layout),
                code(population),
                r.mean(layout, population, f"{other}/adaptive_ensemble"),
                r.difference(layout, population, f"{arm}/adaptive_ensemble", f"{other}/adaptive_ensemble"),
                r.mean(layout, population, f"{other}/adaptive_ensemble_argmax"),
                r.difference(
                    layout, population, f"{arm}/adaptive_ensemble_argmax", f"{other}/adaptive_ensemble_argmax"
                ),
            )
    return t


def evolved_family(arm: str, argmax: bool) -> str:
    """Weights that CMA-ES learned for a population's main arm, under the action rule they were learned for."""
    partners = arm.split("-", 1)[1]  # actor_critic-sp+biased -> sp+biased
    if argmax:
        return f"cmaes-{partners}-argmax/evolved_static_ensemble_argmax"
    return f"cmaes-{partners}/evolved_static_ensemble"


def _fixed_weight_families(arm: str, argmax: bool) -> dict:
    """The families the fixed-weight tables compare, for one action rule."""
    suffix = "_argmax" if argmax else ""
    return {
        "uniform": f"static_ensemble{suffix}",
        "average": f"{arm}/learned_static_ensemble{suffix}",
        "evolved": evolved_family(arm, argmax),
        "gradient": f"{arm}-static/adaptive_ensemble{suffix}",
        "adaptive": f"{arm}/adaptive_ensemble{suffix}",
        "member": "best_fixed_sub_policy",  # members sample; argmax changes a single member by little
    }


def _main_rows():
    """(layout, population, arm, action label, argmax) of every main run, under both action rules."""
    for layout in LAYOUTS:
        for population, arm in MAIN_ARMS.items():
            for label, argmax in (("Sampled", False), ("Argmax", True)):
                yield layout, population, arm, label, argmax


def fixed_weight_means(r: Results) -> Table:
    """The mean return of every kind of fixed weights, and of adapting them."""
    t = Table(
        "Fixed weights: mean return on the biased partners",
        ["Layout", "Population", "Actions"]
        + ["Uniform", "Network's average", "CMA-ES", "Policy gradient", "Best member", "Adaptive"],
        "Each population's main training partners. *Network's average*: the trained network's weights averaged over "
        "its training partners. *CMA-ES*: learned directly, with the same action rule and number of episodes as the "
        "network. *Policy gradient*: one constant vector learned by the network's own trainer. *Best member*: the "
        "single member with the best mean on these test partners, in hindsight.",
        text_columns=3,
    )
    for layout, population, arm, label, argmax in _main_rows():
        f = _fixed_weight_families(arm, argmax)
        families = [f[k] for k in ("uniform", "average", "evolved", "gradient", "member", "adaptive")]
        t.add(code(layout), code(population), label, *[r.mean(layout, population, family) for family in families])
    return t


def fixed_weight_differences(r: Results) -> Table:
    """What learning fixed weights adds, and what adapting them adds on top."""
    t = Table(
        "Fixed weights: what learning them adds, and what adapting adds on top",
        ["Layout", "Population", "Actions", "CMA-ES minus uniform", "CMA-ES minus network's average"]
        + ["CMA-ES minus policy gradient", "CMA-ES minus best baseline", "Adaptive minus CMA-ES"]
        + ["Adaptive minus policy gradient"],
        "Biased partners. Like for like: weights learned for sampled actions are evaluated sampling, and those learned "
        "for argmax with argmax.",
        text_columns=3,
    )
    pairs = [("evolved", "uniform"), ("evolved", "average"), ("evolved", "gradient")]
    pairs += [("adaptive", "evolved"), ("adaptive", "gradient")]
    for layout, population, arm, label, argmax in _main_rows():
        f = _fixed_weight_families(arm, argmax)
        cells = [r.difference(layout, population, f[a], f[b]) for a, b in pairs]
        best = r.best_baseline(layout, population, "biased", argmax)
        cells.insert(3, r.difference(layout, population, f["evolved"], best) if best else None)
        t.add(code(layout), code(population), label, *cells)
    return t


def fixed_weights_other_groups(r: Results) -> Table:
    """Whether adapting beats learned fixed weights with partners from other generators."""
    t = Table(
        "Fixed weights on other partner groups: adaptive minus CMA-ES, argmax actions",
        ["Layout", "Population"] + [GROUP_NAMES[g] for g in OTHER_GROUPS],
        'Partners from generators that (but for self-play) neither trained with. "n/a": the group overlaps the '
        "population or what its members trained with.",
    )
    for layout, population, arm, _, argmax in _main_rows():
        if argmax:
            groups, f = r.partners_by_group(layout, population), _fixed_weight_families(arm, argmax)
            cells = [
                r.difference(layout, population, f["adaptive"], f["evolved"], g) if g in groups else "n/a"
                for g in OTHER_GROUPS
            ]
            t.add(code(layout), code(population), *cells)
    return t


def static_weights(r: Results) -> List[Table]:
    """Is the gain from adapting, or just from learning which members to favor?"""
    return [fixed_weight_means(r), fixed_weight_differences(r), fixed_weights_other_groups(r)]


TABLES = {
    "adaptive_vs_uniform": adaptive_vs_uniform,
    "static_weights": static_weights,
    "adaptive_vs_best_baseline": adaptive_vs_best_baseline,
    "encoder_ablations": encoder_ablations,
    "training_partners": training_partners,
    "other_groups": other_groups,
    "generator_transfer": generator_transfer,
    "action_rules": action_rules,
    "action_rule_returns": action_rule_returns,
    "policy_selection": policy_selection,
    "mixed_populations": mixed_populations,
    "mixed_populations_other_groups": mixed_populations_other_groups,
    "annealing": annealing,
    "reinforce": reinforce,
}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line arguments (``argv`` defaults to ``sys.argv``)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="adhoc_teamwork/results/overcooked")
    parser.add_argument("--only", nargs="+", choices=list(TABLES), default=None)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Print the requested tables (default: all)."""
    args = parse_args(argv)
    results = Results(args.results)
    for name in args.only or TABLES:
        made = TABLES[name](results)
        for table in made if isinstance(made, list) else [made]:
            print(table.render())


if __name__ == "__main__":
    main()
