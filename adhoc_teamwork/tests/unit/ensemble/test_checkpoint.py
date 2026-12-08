"""Unit tests for ensemble/checkpoint.py.

Usage:
    pytest adhoc_teamwork/tests/unit/ensemble/test_checkpoint.py
"""

import pytest
import torch

from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder
from adhoc_teamwork.ensemble.checkpoint import load_ensemble_checkpoint
from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting, WeightingNetwork

OBS_DIM, NUM_ACTIONS, EMBED = 4, 2, 4


def _save(path, weighting_net, members, encoder_flags=None, **extra):
    """A checkpoint as scripts/train_adaptive_ensemble.py writes it."""
    encoder = TrajectoryEncoder(OBS_DIM, NUM_ACTIONS, hidden_size=8, embed_dim=EMBED, **(encoder_flags or {}))
    content = {
        "encoder_state_dict": encoder.state_dict(),
        "weighting_state_dict": weighting_net.state_dict(),
        "held_in": members,
        "embed_dim": EMBED,
        "encoder_hidden": 8,
        "weighting_hidden": 8,
        "obs_dim": OBS_DIM,
        "num_actions": NUM_ACTIONS,
        **(encoder_flags or {}),
        **extra,
    }
    torch.save(content, path)
    return encoder


def test_both_networks_are_restored(tmp_path):
    path = str(tmp_path / "ensemble.pt")
    weighting = WeightingNetwork(EMBED, 2, hidden_size=8)
    encoder = _save(path, weighting, ["a", "b"])
    loaded_encoder, loaded_weighting, members = load_ensemble_checkpoint(path)
    assert members == ["a", "b"]
    assert all(torch.equal(x, y) for x, y in zip(encoder.parameters(), loaded_encoder.parameters()))
    assert all(torch.equal(x, y) for x, y in zip(weighting.parameters(), loaded_weighting.parameters()))


@pytest.mark.parametrize("members", [["a", "b"], ["a", "b", "c"]])
def test_the_output_size_is_the_number_of_members_trained_with(tmp_path, members):
    path = str(tmp_path / "ensemble.pt")
    _save(path, WeightingNetwork(EMBED, len(members), hidden_size=8), members)
    assert load_ensemble_checkpoint(path)[1].num_policies == len(members)


def test_encoder_ablation_flags_are_restored(tmp_path):
    path = str(tmp_path / "ensemble.pt")
    _save(
        path, WeightingNetwork(EMBED, 2, hidden_size=8), ["a", "b"], {"use_partner_actions": False, "use_memory": False}
    )
    encoder, _, _ = load_ensemble_checkpoint(path)
    assert encoder.use_partner_actions is False and encoder.use_memory is False


def test_checkpoints_without_flags_have_the_complete_encoder(tmp_path):
    path = str(tmp_path / "ensemble.pt")
    _save(path, WeightingNetwork(EMBED, 2, hidden_size=8), ["a", "b"])
    encoder, _, _ = load_ensemble_checkpoint(path)
    assert encoder.use_partner_actions and encoder.use_memory


def test_constant_weights_are_restored(tmp_path):
    path = str(tmp_path / "ensemble.pt")
    weighting = ConstantWeighting(2)
    weighting.free_logits.data = torch.tensor([1.0, -1.0])
    _save(path, weighting, ["a", "b"], static_weights=True)
    _, loaded, _ = load_ensemble_checkpoint(path)
    assert isinstance(loaded, ConstantWeighting) and loaded.free_logits.tolist() == [1.0, -1.0]
