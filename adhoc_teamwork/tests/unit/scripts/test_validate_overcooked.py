"""Unit tests for scripts/validate_overcooked.py. Running it is itself the validation
of the adapter; here only its own pieces are tested.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_validate_overcooked.py
"""

import json
import os

import pytest

from adhoc_teamwork.scripts import validate_overcooked as script
from adhoc_teamwork.tests.helpers import TargetActionEnv, one_hot_policy


@pytest.mark.parametrize(
    "agent, path",
    [
        ("sp-2", "lay/fcp/s1/sp/sp2_final_actor.pt"),
        ("e3t-4", "lay/e3t/s1/e3t/4.pt"),
        ("traj-S2-s36-1", "lay/traj/s2/traj-S2-s36/1.pt"),
        ("cole-S2-s75-3", "lay/cole/s2/cole-S2-s75/3.pt"),
    ],
)
def test_agents_map_to_their_checkpoints(agent, path):
    assert script.agent_checkpoint("lay", agent) == path


def test_published_results_are_found_by_algorithm():
    path = script.published_results_path("/repo", "lay", "fcp-S2-s36-1")
    assert path == "/repo/ZSC-Eval/zsceval/scripts/overcooked/eval/results/lay/fcp/eval-fcp-S2-s36-1.json"


def test_the_summary_measures_agreement():
    rows = [{"ours": 10.0, "published": 12.0}, {"ours": 20.0, "published": 22.0}, {"ours": 30.0, "published": 32.0}]
    summary = script.summarize(rows)
    assert summary["n_cells"] == 3 and summary["mean_abs_diff"] == pytest.approx(2.0)
    assert summary["ours_mean"] == 20.0 and summary["published_mean"] == 22.0
    assert summary["pearson_r"] == pytest.approx(1.0)


def test_every_published_pairing_is_replayed_in_both_positions(tmp_path, monkeypatch):
    # Our agent takes the rewarded action and the partner never does: 2 steps, return 2.
    monkeypatch.setattr(script, "make_overcooked_env", lambda layout: TargetActionEnv(target_action=1, horizon=2))
    monkeypatch.setattr(script, "benchmark_partner_paths", lambda layout: {"bias1_mid": "p"})
    monkeypatch.setattr(
        script,
        "load_zsceval_policy",
        lambda root, layout, path, device, name: one_hot_policy(0 if name == "bias1_mid" else 1),
    )
    path = script.published_results_path(str(tmp_path), "lay", "sp-1")
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump({"sp-1-bias1_mid-eval_ep_sparse_r": 2.5, "bias1_mid-sp-1-eval_ep_sparse_r": 3.5}, f)
    result = script.validate_layout("lay", ["sp-1"], "root", str(tmp_path), "cpu", n_episodes=2, seed=0)
    assert [(r["agent_position"], r["ours"], r["published"]) for r in result["rows"]] == [(0, 2.0, 2.5), (1, 2.0, 3.5)]
    assert result["per_agent"]["sp-1"]["n_cells"] == 2


def test_preparing_only_builds_the_environments(monkeypatch, capsys):
    pytest.importorskip("zsceval")

    class _Env(TargetActionEnv):
        obs_shape = (1,)

    monkeypatch.setattr(script, "make_overcooked_env", lambda layout: _Env())
    monkeypatch.setattr(script, "validate_layout", lambda *args: pytest.fail("should not validate"))
    script.main(["--layouts", "a", "b", "--prepare-only", "--device", "cpu"])
    out = capsys.readouterr().out
    assert "[a] env ready" in out and "[b] env ready" in out
