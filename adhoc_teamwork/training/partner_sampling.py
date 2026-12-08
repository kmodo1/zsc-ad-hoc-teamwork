"""Choosing training partners and laying them out over parallel episodes.

Everything that learns by playing with a population of training partners (the
adaptive ensemble and the evolved static weights) needs the same two steps: draw
some partners, then split a batch of parallel episodes between them so that the
ensemble sits in each player position equally often.

Usage:
    from adhoc_teamwork.training.partner_sampling import assign_partners, make_partner_sampler

    sample = make_partner_sampler({"sp": [agent_a, agent_b], "biased": [agent_c]}, balanced=False)
    rng = random.Random(0)
    groups, ego_positions = assign_partners([sample(rng) for _ in range(8)], n_envs=64)
    for partner, env_indices in groups:
        ...  # ``partner`` plays the episodes in ``env_indices``
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Tuple

import numpy as np

from adhoc_teamwork.policies.agent_api import Agent

# [(partner, indices of the parallel episodes it plays)]
PartnerGroups = List[Tuple[Agent, np.ndarray]]


def make_partner_sampler(
    agents_by_generator: Dict[str, List[Agent]], balanced: bool
) -> Callable[[random.Random], Agent]:
    """Returns ``sample(rng)``, which draws one training partner.

    ``balanced``: draw a generator first and then one of its agents, so that a
    large generator does not dominate. Otherwise every agent is equally likely.
    """
    if balanced:
        by_generator = [list(agents) for agents in agents_by_generator.values()]
        return lambda rng: rng.choice(rng.choice(by_generator))
    everyone = [agent for agents in agents_by_generator.values() for agent in agents]
    return lambda rng: rng.choice(everyone)


def assign_partners(partners: List[Agent], n_envs: int) -> Tuple[PartnerGroups, np.ndarray]:
    """Split ``n_envs`` parallel episodes evenly between ``partners``, merging
    duplicates (one Agent instance can only track one batch), with the ego in
    each player position equally often within each partner's episodes.

    Returns ([(partner, env indices)], ego player position of each env).
    """
    unique: Dict[int, Agent] = {}
    for p in partners:
        unique.setdefault(id(p), p)
    agents = list(unique.values())
    slots = np.arange(n_envs) % len(agents)
    groups = [(agent, np.flatnonzero(slots == i)) for i, agent in enumerate(agents)]
    ego_positions = np.zeros(n_envs, dtype=np.int64)
    for _agent, idx in groups:
        ego_positions[idx] = np.arange(len(idx)) % 2
    return groups, ego_positions


def tile_assignment(groups: PartnerGroups, ego_positions: np.ndarray, copies: int) -> Tuple[PartnerGroups, np.ndarray]:
    """Repeat one assignment of ``n`` episodes for each of ``copies`` competitors.

    Episodes ``c * n`` to ``(c + 1) * n - 1`` belong to competitor ``c``, and all
    competitors meet the same partners in the same positions, so differences
    between their returns are not differences in who they happened to meet.
    """
    n = len(ego_positions)
    offsets = n * np.arange(copies)
    tiled = [(partner, (offsets[:, None] + idx[None, :]).reshape(-1)) for partner, idx in groups]
    return tiled, np.tile(ego_positions, copies)
