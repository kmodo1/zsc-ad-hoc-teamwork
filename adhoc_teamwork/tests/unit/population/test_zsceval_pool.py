"""Unit tests for population/zsceval_pool.py. They check names and paths, so they
need no policy pool; a few need ZSC-Eval itself.

Usage:
    pytest adhoc_teamwork/tests/unit/population/test_zsceval_pool.py
"""

import pytest
import torch

from adhoc_teamwork.population import zsceval_pool
from adhoc_teamwork.population.zsceval_pool import (
    benchmark_partner_paths,
    biased_counterpart_paths,
    default_pool_root,
    e3t_baseline_paths,
    load_pool,
    non_benchmark_biased_paths,
    non_benchmark_exps,
    self_play_paths,
    stage1_population_paths,
    stage2_baseline_paths,
)

LAYOUT = "unident_s"


@pytest.fixture
def pool_root(tmp_path, monkeypatch):
    """A pool with biased agents 1-30, of which 2 and 3 are the benchmark's."""
    folder = tmp_path / LAYOUT / "hsp" / "s1" / "hsp"
    folder.mkdir(parents=True)
    for exp in range(1, 31):
        for tag in ("w0", "w1"):
            (folder / f"hsp{exp}_final_{tag}_actor.pt").write_text("")
    monkeypatch.setattr(zsceval_pool, "benchmark_exps", lambda layout: [2, 3])
    return str(tmp_path)


def test_the_pool_root_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("ZSC_POLICY_POOL", "/somewhere")
    assert default_pool_root() == "/somewhere"
    monkeypatch.delenv("ZSC_POLICY_POOL")
    assert default_pool_root().endswith("policy_pool")


def test_self_play_paths_cover_every_seed_and_skill_level():
    paths = self_play_paths(LAYOUT, [1, 2], tags=("mid", "final"))
    assert list(paths) == ["sp1_mid", "sp1_final", "sp2_mid", "sp2_final"]
    assert paths["sp2_mid"] == "unident_s/fcp/s1/sp/sp2_mid_actor.pt"


def test_stage1_paths_name_the_population_by_its_size():
    paths = stage1_population_paths(LAYOUT, "mep", 10, [3])
    assert paths == {"mep3_final": "unident_s/mep/s1/mep-S1-s10/mep3_final_actor.pt"}


def test_stage2_paths():
    assert stage2_baseline_paths(LAYOUT, "fcp", 36, [1]) == {"fcp_s36_1": "unident_s/fcp/s2/fcp-S2-s36/1.pt"}


def test_e3t_is_filed_under_stage_one():
    assert e3t_baseline_paths(LAYOUT, [4]) == {"e3t_4": "unident_s/e3t/s1/e3t/4.pt"}


def test_benchmark_partners_are_renamed_in_order(pool_root):
    paths = benchmark_partner_paths(LAYOUT)
    assert list(paths) == ["bias1_mid", "bias1_final", "bias2_mid", "bias2_final"]
    assert paths["bias2_final"].endswith("hsp3_final_w0_actor.pt")


def test_non_benchmark_experiments_exclude_the_held_out_ones(pool_root):
    exps = non_benchmark_exps(LAYOUT, pool_root)
    assert exps == [1] + list(range(4, 31))


def test_training_partners_are_the_first_non_benchmark_agents(pool_root):
    paths = non_benchmark_biased_paths(LAYOUT, count=2, pool_root=pool_root)
    assert list(paths) == ["hsp1_final", "hsp4_final"]
    assert all(path.endswith("_w0_actor.pt") for path in paths.values())


def test_specialists_are_spread_over_all_experiments(pool_root):
    paths = biased_counterpart_paths(LAYOUT, 4, pool_root=pool_root)
    assert len(paths) == 4
    assert list(paths)[0] == "hsp1_w1" and list(paths)[-1] == "hsp30_w1"
    assert all(path.endswith("_final_w1_actor.pt") for path in paths.values())


def test_loading_keeps_names_and_order(monkeypatch):
    calls = []

    def fake_load(root, layout, rel_path, device, name):
        calls.append((root, layout, rel_path, name))
        return f"policy {name}"

    monkeypatch.setattr(zsceval_pool, "load_zsceval_policy", fake_load)
    pool = load_pool({"b": "x/b.pt", "a": "x/a.pt"}, LAYOUT, pool_root="/root", device=torch.device("cpu"))
    assert pool.names() == ["b", "a"] and pool["a"] == "policy a"
    assert calls == [("/root", LAYOUT, "x/b.pt", "b"), ("/root", LAYOUT, "x/a.pt", "a")]


def test_zscevals_own_benchmark_set_is_used():
    pytest.importorskip("zsceval")
    exps = zsceval_pool.benchmark_exps(LAYOUT)
    assert len(exps) == 10 and len(set(exps)) == 10
