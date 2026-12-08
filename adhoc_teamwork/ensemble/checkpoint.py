"""Loads a trained (encoder, weighting_net) pair saved by
``scripts/train_adaptive_ensemble.py``.

Usage:
    encoder, weighting_net, member_names = load_ensemble_checkpoint("run/ensemble.pt")
    # member_names: the sub-policies the weights belong to, in order
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from adhoc_teamwork.encoder.trajectory_encoder import TrajectoryEncoder
from adhoc_teamwork.ensemble.weighting_network import ConstantWeighting, WeightingNetwork


def load_ensemble_checkpoint(
    path: str, device: torch.device = torch.device("cpu")
) -> Tuple[TrajectoryEncoder, nn.Module, List[str]]:
    """Returns (encoder, weighting_net, names of the sub-policies it was trained with).

    The weighting network's output size is the number of sub-policies it was
    *trained* with (``len(held_in)``), which is saved in the checkpoint itself
    and may be smaller than the full population.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    encoder = TrajectoryEncoder(
        ckpt["obs_dim"],
        ckpt["num_actions"],
        hidden_size=ckpt["encoder_hidden"],
        embed_dim=ckpt["embed_dim"],
        use_partner_actions=ckpt.get("use_partner_actions", True),
        use_memory=ckpt.get("use_memory", True),
    )
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    if ckpt.get("static_weights", False):
        weighting_net = ConstantWeighting(len(ckpt["held_in"]))
    else:
        weighting_net = WeightingNetwork(
            ckpt["embed_dim"], len(ckpt["held_in"]), hidden_size=ckpt.get("weighting_hidden", 32)
        )
    weighting_net.load_state_dict(ckpt["weighting_state_dict"])
    return encoder.to(device), weighting_net.to(device), ckpt["held_in"]
