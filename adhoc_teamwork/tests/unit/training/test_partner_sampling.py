"""Unit tests for training/partner_sampling.py.

Usage:
    pytest adhoc_teamwork/tests/unit/training/test_partner_sampling.py
"""

import random
from collections import Counter

import numpy as np

from adhoc_teamwork.tests.helpers import FixedActionAgent
from adhoc_teamwork.training.partner_sampling import assign_partners, make_partner_sampler, tile_assignment


def _agents(n):
    return [FixedActionAgent(0) for _ in range(n)]


def test_unbalanced_sampler_draws_every_agent_equally_often():
    big, small = _agents(9), _agents(1)
    sample, rng = make_partner_sampler({"big": big, "small": small}, balanced=False), random.Random(0)
    counts = Counter(id(sample(rng)) for _ in range(5000))
    assert len(counts) == 10
    assert all(abs(c / 5000 - 0.1) < 0.03 for c in counts.values())


def test_balanced_sampler_draws_every_generator_equally_often():
    big, small = _agents(9), _agents(1)
    sample, rng = make_partner_sampler({"big": big, "small": small}, balanced=True), random.Random(0)
    share_small = np.mean([sample(rng) is small[0] for _ in range(5000)])
    assert abs(share_small - 0.5) < 0.03


def test_sampler_is_deterministic_given_the_generator():
    sample = make_partner_sampler({"a": _agents(5)}, balanced=False)
    first = [id(sample(random.Random(3))) for _ in range(3)]
    second = [id(sample(random.Random(3))) for _ in range(3)]
    assert first == second


def test_assignment_covers_every_episode_once():
    groups, _ = assign_partners(_agents(3), 12)
    assert sorted(np.concatenate([idx for _, idx in groups]).tolist()) == list(range(12))


def test_assignment_merges_duplicate_partners():
    a, b = _agents(2)
    groups, _ = assign_partners([a, b, a, b], 8)
    assert [partner for partner, _ in groups] == [a, b]


def test_assignment_balances_the_ego_position_within_each_partner():
    groups, ego_positions = assign_partners(_agents(2), 8)
    for _, idx in groups:
        assert ego_positions[idx].sum() == len(idx) // 2


def test_tiling_gives_every_copy_the_same_partners_and_positions():
    groups, ego_positions = assign_partners(_agents(2), 4)
    tiled, tiled_positions = tile_assignment(groups, ego_positions, copies=3)
    owner = np.empty(12, dtype=object)
    for partner, idx in tiled:
        for i in idx:
            assert owner[i] is None, "an episode was assigned twice"
            owner[i] = partner
    for copy in range(1, 3):
        assert all(owner[i] is owner[copy * 4 + i] for i in range(4))
        assert (tiled_positions[copy * 4 : (copy + 1) * 4] == ego_positions).all()
