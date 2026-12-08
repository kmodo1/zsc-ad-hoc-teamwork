"""Unit tests for ensemble/weighting_network.py.

Usage:
    pytest adhoc_teamwork/tests/unit/ensemble/test_weighting_network.py
"""

import pytest
import torch

from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting, WeightingNetwork

EMBED, K = 8, 3
NETWORKS = [lambda: WeightingNetwork(EMBED, K), lambda: ConstantWeighting(K)]


@pytest.mark.parametrize("make", NETWORKS)
def test_weights_are_a_distribution_per_row(make):
    weights = make()(torch.randn(5, EMBED))
    assert weights.shape == (5, K)
    assert (weights > 0).all() and torch.allclose(weights.sum(dim=-1), torch.ones(5), atol=1e-5)


@pytest.mark.parametrize("make", NETWORKS)
def test_weights_are_the_softmax_of_the_logits(make):
    net, embedding = make(), torch.randn(5, EMBED)
    assert torch.allclose(net(embedding), torch.softmax(net.logits(embedding), dim=-1))


@pytest.mark.parametrize("make", NETWORKS)
def test_both_kinds_report_the_number_of_policies(make):
    assert make().num_policies == K


def test_the_network_depends_on_the_embedding():
    net = WeightingNetwork(EMBED, K)
    a, b = net(torch.randn(2, EMBED))
    assert not torch.allclose(a, b)


def test_constant_weights_ignore_the_embedding():
    net = ConstantWeighting(K)
    net.free_logits.data = torch.tensor([0.0, 1.0, 2.0])
    a, b = net(torch.randn(2, EMBED))
    assert torch.equal(a, b)


def test_constant_weights_start_uniform():
    assert torch.allclose(ConstantWeighting(4)(torch.zeros(1, EMBED)), torch.full((1, 4), 0.25))


def test_constant_weights_have_one_trainable_number_per_policy():
    net = ConstantWeighting(K)
    net.logits(torch.zeros(2, EMBED))[:, 0].sum().backward()
    assert sum(p.numel() for p in net.parameters()) == K
    assert net.free_logits.grad.tolist() == [2.0, 0.0, 0.0]
