"""Full evaluation table: every method against every held-out partner, in both
player positions (Overcooked layouts are not symmetric, so one position alone
is not a fair measure).

Results are appended to a JSONL file one cell at a time and finished cells are
skipped on restart, so a preempted Slurm job loses at most one cell of work.

Usage:
    rows = run_benchmark(
        vec_env,
        methods={"static_ensemble": lambda: StaticEnsembleAgent(sub_policies)},
        partners={"bias1_mid": lambda: NNAgent(policy)},
        out_path="results.jsonl")
    means = method_partner_means(rows)           # {method: {partner: mean return}}
    table = load_table("results.jsonl")          # the same, from a file
"""

from __future__ import annotations

import json
import os
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from adhoc_teamwork.envs.vec_env import VecEnv
from adhoc_teamwork.evaluation.rollout import run_episodes_batched
from adhoc_teamwork.policies.agent_api import Agent

Cell = Tuple[str, str, int]  # (method, partner, ego position)
AgentFactories = Dict[str, Callable[[], Agent]]


def load_finished_cells(path: str) -> Dict[Cell, dict]:
    """{(method, partner, position): row} of a results file, {} if there is none."""
    done: Dict[Cell, dict] = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line truncated by preemption; that cell gets redone
                done[(row["method"], row["partner"], row["position"])] = row
    return done


def end_truncated_line(path: str) -> None:
    """After a line truncated by preemption, start a new line; otherwise the next
    row would be glued onto the fragment and lost as well."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) != b"\n":
            f.write(b"\n")


def play_cell(
    vec_env: VecEnv, make_method: Callable[[], Agent], make_partner: Callable[[], Agent], position: int, seed: int
) -> List[float]:
    """Returns of ``vec_env.n`` episodes with the method in player ``position``."""
    pair = [make_method(), make_partner()]
    if position == 1:
        pair.reverse()
    return [float(r) for r in run_episodes_batched(vec_env, pair, seed=seed).returns]


def run_benchmark(
    vec_env: VecEnv,
    methods: AgentFactories,
    partners: AgentFactories,
    out_path: str,
    seed: int = 0,
    verbose: bool = True,
    partner_seeds: Optional[Dict[str, int]] = None,
) -> List[dict]:
    """Returns one row per (method, partner, position). The same episode seed
    is used for every method on a given (partner, position), so comparisons
    between methods share partner sampling noise as far as possible. By default
    a partner's seed follows its place in ``partners``; ``partner_seeds`` fixes
    them instead, so they agree between files that evaluate different partners.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    done = load_finished_cells(out_path)
    end_truncated_line(out_path)
    partner_seed = partner_seeds or {name: seed + 1000 * i for i, name in enumerate(partners)}
    with open(out_path, "a") as f:
        for method, make_method in methods.items():
            for partner, make_partner in partners.items():
                for position in (0, 1):
                    if (method, partner, position) in done:
                        continue
                    returns = play_cell(vec_env, make_method, make_partner, position, partner_seed[partner] + position)
                    row = {"method": method, "partner": partner, "position": position, "returns": returns}
                    done[(method, partner, position)] = row
                    f.write(json.dumps(row) + "\n")
                    f.flush()  # a preempted job keeps every finished cell
            if verbose:
                cells = [r for k, r in done.items() if k[0] == method]
                mean = np.mean([np.mean(r["returns"]) for r in cells])
                print(f"[benchmark] {method}: mean return {mean:.1f} over {len(cells)} cells", flush=True)
    return list(done.values())


def method_partner_means(rows: Iterable[dict]) -> Dict[str, Dict[str, float]]:
    """{method: {partner: mean return, averaged over the two positions}}."""
    table: Dict[str, Dict[str, List[float]]] = {}
    for row in rows:
        table.setdefault(row["method"], {}).setdefault(row["partner"], []).append(float(np.mean(row["returns"])))
    return {m: {p: float(np.mean(v)) for p, v in partners.items()} for m, partners in table.items()}


def load_table(path: str) -> Dict[str, Dict[str, float]]:
    """:func:`method_partner_means` of a results file."""
    return method_partner_means(load_finished_cells(path).values())
