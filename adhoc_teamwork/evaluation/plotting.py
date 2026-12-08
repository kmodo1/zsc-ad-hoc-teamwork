"""Plotting helpers (Section 7 deliverable: "plots showing performance and
policy-weight changes"). Kept dependency-light (matplotlib only) so these
run anywhere pytest does.

Usage:
    plot_method_comparison({"self_play": [0, 20], "ours": [40, 60]}, "comparison.png")
    plot_weight_trajectory(weights, names, "weights.png")  # weights: (T, K)
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _make_parent(path: str) -> None:
    """Create the directory a file will be written to."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def plot_method_comparison(results: Dict[str, List[float]], out_path: str, title: str = "Team return by method"):
    """``results``: {method_name: [per-episode returns]}."""
    _make_parent(out_path)
    names = list(results.keys())
    means = [float(np.mean(results[n])) for n in names]
    stds = [float(np.std(results[n])) for n in names]
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 1.3), 4))
    ax.bar(names, means, yerr=stds, capsize=4)
    ax.set_ylabel("mean team return")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_crossplay_matrix(
    names: List[str], matrix: np.ndarray, out_path: str, title: str = "Cross-play compatibility matrix"
):
    """``matrix[i, j]``: return of member i in slot 0 with member j in slot 1."""
    _make_parent(out_path)
    fig, ax = plt.subplots(figsize=(1.2 * len(names) + 2, 1.2 * len(names) + 2))
    im = ax.imshow(matrix, cmap="viridis")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("agent-1 slot")
    ax.set_ylabel("agent-0 slot")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8, label="mean team return")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_weight_trajectory(
    weight_history: np.ndarray, policy_names: List[str], out_path: str, title: str = "Ensemble weights over an episode"
):
    """``weight_history``: (T, K) array of weights over time."""
    _make_parent(out_path)
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, name in enumerate(policy_names):
        ax.plot(weight_history[:, k], label=name)
    ax.set_xlabel("timestep")
    ax.set_ylabel("ensemble weight")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_family_comparison(rows: Dict[str, Dict[str, float]], out_path: str, title: str = "Team return by method"):
    """``rows``: {family: {"mean": ..., "std_across_seeds": ...}}, already sorted."""
    _make_parent(out_path)
    names = list(rows.keys())
    means = [rows[n]["mean"] for n in names]
    stds = [rows[n]["std_across_seeds"] for n in names]
    fig, ax = plt.subplots(figsize=(8, max(3.0, 0.38 * len(names) + 1)))
    y = np.arange(len(names))
    ax.barh(y, means, xerr=stds, capsize=3, color="#4c78a8")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("mean team return (error bars: std across seeds)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_weight_trace_grid(
    traces: Dict[str, np.ndarray],
    policy_names: List[str],
    out_path: str,
    title: str = "Ensemble weights over an episode",
):
    """``traces``: {partner: (T, K) weights}. Small multiples so that partner
    dependence and within-episode change are both visible at a glance."""
    _make_parent(out_path)
    partners = list(traces.keys())
    cols = 5
    rows = int(np.ceil(len(partners) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 1.9 * rows), sharex=True, sharey=True, squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, partner in zip(axes.flat, partners):
        ax.set_visible(True)
        ax.stackplot(np.arange(traces[partner].shape[0]), traces[partner].T, labels=policy_names, linewidth=0)
        ax.set_title(partner, fontsize=8)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 10), fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
