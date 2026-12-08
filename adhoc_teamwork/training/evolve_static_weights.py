"""Learns one fixed set of ensemble weights by evolution (the learned-static baseline).

The adaptive ensemble is usually compared with *uniform* fixed weights, which
confounds two benefits of learning: favoring the better sub-policies, and
adapting to the partner. This baseline gets only the first. It searches directly
for the single weight vector that maximizes mean team return over the training
partners, and then never changes it.

The search is CMA-ES (Hansen & Ostermeier, 2001) over the K weight logits. It
needs no gradient, so it can optimize the argmax action rule as it is, and K is
small (10-12), where CMA-ES is a standard choice for noisy objectives.

* **Start**: all-zero logits, i.e. the uniform ensemble.
* **Objective**: mean return of a candidate over episodes against sampled training
  partners, in both player positions. Within a generation, every candidate meets
  the same partners, so candidates are ranked on equal terms.
* **Result**: the mean of the final search distribution, not the best single
  candidate, whose score is the luckiest of many noisy ones.

One generation plays all its candidates' episodes as one batch: episode row ``r``
uses the weights of the candidate it belongs to.

Runs are resumable. CMA-ES is deterministic given its candidates' scores, so only
the scores are saved, and a restarted run replays them.

Usage (see scripts/evolve_static_weights.py for the command line):
    weights, history = evolve_static_weights(
        env, sub_policies, sample_partner, EvolutionConfig(action_rule="argmax"),
        seed=0, state_path="run/state.json")

Requires the ``cma`` package (``pip install cma``).
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

from adhoc_teamwork.baselines.static_ensemble import StaticEnsembleAgent
from adhoc_teamwork.envs.vec_env import VecEnv, as_env_fn
from adhoc_teamwork.evaluation.rollout import run_mixed_episodes
from adhoc_teamwork.policies.agent_api import Agent
from adhoc_teamwork.training.partner_sampling import assign_partners, tile_assignment

ACTION_RULES = ("sample", "argmax")


@dataclass
class EvolutionConfig:
    """Settings of one search. The defaults play 125 x 16 x 32 = 64,000 episodes,
    the same budget as the adaptive ensemble's main runs (1000 x 64)."""

    n_generations: int = 125
    candidates: int = 16  # CMA-ES population size (lambda)
    episodes_per_candidate: int = 32
    partners_per_generation: int = 16
    sigma0: float = 1.0  # initial standard deviation of the logits
    action_rule: str = "sample"  # how the ensemble acts: "sample" or "argmax"

    def validate(self) -> None:
        """Raise ``ValueError`` for settings that cannot work."""
        if self.action_rule not in ACTION_RULES:
            raise ValueError(f"unknown action rule {self.action_rule!r}; choose from {ACTION_RULES}")
        if self.candidates < 2:
            raise ValueError("CMA-ES needs at least 2 candidates per generation")
        if self.episodes_per_candidate < 2 * self.partners_per_generation:
            raise ValueError(
                "episodes_per_candidate must cover both positions with every partner (>= 2 * partners_per_generation)"
            )


@dataclass
class EvolutionHistory:
    """One entry per generation. ``scores`` alone is enough to resume."""

    scores: List[List[float]] = field(default_factory=list)  # mean return of each candidate
    sigma: List[float] = field(default_factory=list)  # overall step size, after the generation
    weights: List[List[float]] = field(default_factory=list)  # softmax of the distribution mean

    def __len__(self) -> int:
        return len(self.scores)


def softmax_weights(logits: np.ndarray) -> np.ndarray:
    """(..., K) logits -> weights that are positive and sum to 1 along the last axis."""
    logits = np.asarray(logits, dtype=np.float64)
    exponentials = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


class _OwnRandomStream:
    """Gaussian noise for CMA-ES from its own generator. By default it draws from
    numpy's global one, which the environments reseed, so every generation would
    get candidates determined by the episode seed."""

    def __init__(self, seed: int):
        self._rng = np.random.default_rng(seed)

    def __call__(self, *shape) -> np.ndarray:
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return self._rng.standard_normal(shape)


def make_optimizer(num_policies: int, cfg: EvolutionConfig, seed: int):
    """A CMA-ES optimizer (ask/tell interface) that starts at uniform weights."""
    import cma  # only this baseline needs it

    # seed=nan: do not touch numpy's global generator (see _OwnRandomStream).
    options = {"popsize": cfg.candidates, "randn": _OwnRandomStream(seed), "seed": np.nan, "verbose": -9, "verb_log": 0}
    return cma.CMAEvolutionStrategy(np.zeros(num_policies), cfg.sigma0, options)


def score_candidates(
    vec_env: VecEnv,
    sub_policies: list,
    candidate_weights: np.ndarray,
    partners: List[Agent],
    action_rule: str,
    seed: int,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """Mean team return of each row of ``candidate_weights`` (C, K), shape (C,).

    ``vec_env`` must hold a multiple of C environments; every candidate plays the
    same number of episodes, against the same partners in the same positions.
    """
    n_candidates = len(candidate_weights)
    episodes, remainder = divmod(vec_env.n, n_candidates)
    if remainder:
        raise ValueError(f"{vec_env.n} environments cannot be split evenly between {n_candidates} candidates")
    groups, ego_positions = tile_assignment(*assign_partners(partners, episodes), copies=n_candidates)
    per_episode_weights = np.repeat(candidate_weights, episodes, axis=0).astype(np.float32)
    ego = StaticEnsembleAgent(
        sub_policies, weights=per_episode_weights, device=device, argmax_actions=action_rule == "argmax"
    )
    returns = run_mixed_episodes(vec_env, ego, groups, ego_positions, seed=seed)
    return returns.reshape(n_candidates, episodes).mean(axis=1)


def save_state(path: str, history: EvolutionHistory) -> None:
    """Write atomically: a preempted job must never leave a truncated file behind."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(asdict(history), f)
    os.replace(tmp, path)


def load_state(path: Optional[str]) -> EvolutionHistory:
    """The saved history, or an empty one if there is none."""
    if not path or not os.path.exists(path):
        return EvolutionHistory()
    with open(path) as f:
        return EvolutionHistory(**json.load(f))


def replay(optimizer, scores: List[List[float]]) -> None:
    """Bring a fresh optimizer to where it was after generations with these scores."""
    for generation_scores in scores:
        logits = optimizer.ask()
        optimizer.tell(logits, [-s for s in generation_scores])


def evolve_static_weights(
    env,
    sub_policies: list,
    sample_partner: Callable[[random.Random], Agent],
    cfg: Optional[EvolutionConfig] = None,
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
    state_path: Optional[str] = None,
    verbose: bool = False,
) -> Tuple[np.ndarray, EvolutionHistory]:
    """Search for the best fixed weights. ``env`` is a ``TwoAgentEnv`` or a
    callable constructing one; ``sample_partner(rng)`` draws a training partner.

    With ``state_path``, progress is saved after every generation and resumed
    from if the file exists. Returns (weights (K,), history).
    """
    cfg = cfg or EvolutionConfig()
    cfg.validate()
    vec_env = VecEnv(as_env_fn(env), cfg.candidates * cfg.episodes_per_candidate)
    optimizer = make_optimizer(len(sub_policies), cfg, seed)
    history = load_state(state_path)
    replay(optimizer, history.scores)
    if verbose and len(history):
        print(f"[evolve] resumed from {state_path} at generation {len(history)}", flush=True)

    for generation in range(len(history), cfg.n_generations):
        # Seeded per generation, so that a resumed run meets the partners an
        # uninterrupted one would have met.
        generation_seed = 1_000_003 * (seed + 1) + generation
        rng = random.Random(generation_seed)
        partners = [sample_partner(rng) for _ in range(cfg.partners_per_generation)]

        logits = optimizer.ask()
        scores = score_candidates(
            vec_env, sub_policies, softmax_weights(np.stack(logits)), partners, cfg.action_rule, generation_seed, device
        )
        optimizer.tell(logits, [-float(s) for s in scores])  # CMA-ES minimizes

        history.scores.append([float(s) for s in scores])
        history.sigma.append(float(optimizer.sigma))
        history.weights.append(softmax_weights(optimizer.result.xfavorite).tolist())
        if state_path:
            save_state(state_path, history)
        if verbose:
            weights = np.array(history.weights[-1])
            print(
                f"[evolve] generation {generation:3d}  return={scores.mean():7.2f}  best={scores.max():7.2f}  "
                f"sigma={optimizer.sigma:.3f}  top weight={weights.max():.2f} (member {weights.argmax()})",
                flush=True,
            )

    return softmax_weights(optimizer.result.xfavorite), history
