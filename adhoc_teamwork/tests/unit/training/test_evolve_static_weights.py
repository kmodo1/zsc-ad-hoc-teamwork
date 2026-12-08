"""Unit tests for training/evolve_static_weights.py (skipped without ``cma``).

Usage:
    pytest adhoc_teamwork/tests/unit/training/test_evolve_static_weights.py
"""

import json

import numpy as np
import pytest

from adhoc_teamwork.envs.vec_env import VecEnv
from adhoc_teamwork.tests.helpers import FixedActionAgent, TargetActionEnv, one_hot_policy
from adhoc_teamwork.training.evolve_static_weights import (
    EvolutionConfig,
    EvolutionHistory,
    evolve_static_weights,
    load_state,
    make_optimizer,
    replay,
    save_state,
    score_candidates,
    softmax_weights,
)

# Sub-policy k always takes action k, so a weight vector *is* an action distribution.
SUB_POLICIES = [one_hot_policy(a) for a in range(3)]
SMALL = dict(candidates=6, episodes_per_candidate=4, partners_per_generation=2)


def _env():
    return TargetActionEnv(target_action=1, horizon=4)


def _idle_partner(_rng=None):
    return FixedActionAgent(0)  # never takes the rewarded action


# --- softmax_weights ---------------------------------------------------------


def test_softmax_of_zero_logits_is_uniform():
    assert np.allclose(softmax_weights(np.zeros(4)), 0.25)


def test_softmax_is_a_distribution_over_the_last_axis():
    weights = softmax_weights(np.random.default_rng(0).normal(size=(5, 3)))
    assert (weights > 0).all() and np.allclose(weights.sum(axis=1), 1.0)


def test_softmax_ignores_a_shift_and_does_not_overflow():
    logits = np.array([0.0, 1.0, 2.0])
    assert np.allclose(softmax_weights(logits), softmax_weights(logits + 1000.0))


# --- EvolutionConfig ---------------------------------------------------------


def test_default_budget_matches_the_adaptive_ensembles_main_runs():
    cfg = EvolutionConfig()
    assert cfg.n_generations * cfg.candidates * cfg.episodes_per_candidate == 1000 * 64


@pytest.mark.parametrize(
    "bad", [dict(action_rule="vote"), dict(candidates=1), dict(episodes_per_candidate=4, partners_per_generation=3)]
)
def test_config_rejects_invalid_settings(bad):
    with pytest.raises(ValueError):
        EvolutionConfig(**bad).validate()


# --- score_candidates --------------------------------------------------------


def test_each_candidate_is_scored_with_its_own_weights():
    candidates = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    scores = score_candidates(VecEnv(_env, 8), SUB_POLICIES, candidates, [_idle_partner()], "sample", seed=0)
    assert scores.tolist() == [0.0, 4.0], "only the second candidate ever takes the rewarded action"


def test_argmax_rule_takes_the_heaviest_members_action():
    candidates = np.array([[0.4, 0.3, 0.3], [0.3, 0.4, 0.3]])
    scores = score_candidates(VecEnv(_env, 8), SUB_POLICIES, candidates, [_idle_partner()], "argmax", seed=0)
    assert scores.tolist() == [0.0, 4.0]


def test_sample_rule_scores_the_mixture_itself():
    candidates = np.array([[0.5, 0.5, 0.0]] * 2)
    scores = score_candidates(VecEnv(_env, 400), SUB_POLICIES, candidates, [_idle_partner()], "sample", seed=0)
    assert np.allclose(scores, 2.0, atol=0.3), "half of 4 steps in expectation"


def test_scoring_rejects_an_uneven_split():
    with pytest.raises(ValueError):
        score_candidates(VecEnv(_env, 7), SUB_POLICIES, np.eye(3)[:2], [_idle_partner()], "sample", seed=0)


def test_scoring_is_reproducible_with_the_same_seed():
    candidates = np.full((2, 3), 1 / 3)
    scores = [
        score_candidates(VecEnv(_env, 8), SUB_POLICIES, candidates, [_idle_partner()], "sample", seed=5)
        for _ in range(2)
    ]
    assert np.array_equal(scores[0], scores[1])


# --- optimizer: start, noise and replay --------------------------------------


def test_optimizer_starts_at_uniform_weights():
    pytest.importorskip("cma")
    assert np.allclose(softmax_weights(make_optimizer(3, EvolutionConfig(), seed=0).mean), 1 / 3)


def test_candidates_do_not_depend_on_the_global_random_state():
    pytest.importorskip("cma")
    draws = []
    for global_seed in (0, 1):
        optimizer = make_optimizer(3, EvolutionConfig(), seed=7)
        np.random.seed(global_seed)  # as an environment reset would
        draws.append(np.stack(optimizer.ask()))
    assert np.array_equal(draws[0], draws[1])


def test_different_seeds_search_differently():
    pytest.importorskip("cma")
    a, b = (np.stack(make_optimizer(3, EvolutionConfig(), seed=s).ask()) for s in (0, 1))
    assert not np.allclose(a, b)


def test_replaying_scores_restores_the_optimizer():
    pytest.importorskip("cma")
    original, scores = make_optimizer(3, EvolutionConfig(), seed=0), []
    for _ in range(5):
        logits = original.ask()
        scores.append([float(-np.sum((x - 1) ** 2)) for x in logits])
        original.tell(logits, [-s for s in scores[-1]])
    restored = make_optimizer(3, EvolutionConfig(), seed=0)
    replay(restored, scores)
    assert np.array_equal(original.mean, restored.mean) and original.sigma == restored.sigma


# --- saved state -------------------------------------------------------------


def test_state_round_trips_exactly(tmp_path):
    history = EvolutionHistory(scores=[[0.1, 1 / 3]], sigma=[0.9], weights=[[0.25, 0.75]])
    save_state(str(tmp_path / "state.json"), history)
    assert load_state(str(tmp_path / "state.json")) == history
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"], "no temporary file left behind"


def test_missing_state_is_an_empty_history(tmp_path):
    assert len(load_state(str(tmp_path / "none.json"))) == 0
    assert len(load_state(None)) == 0


# --- evolve_static_weights ---------------------------------------------------


@pytest.mark.parametrize("rule", ["sample", "argmax"])
def test_search_finds_the_sub_policy_that_earns_the_reward(rule):
    pytest.importorskip("cma")
    cfg = EvolutionConfig(n_generations=25, action_rule=rule, **SMALL)
    weights, history = evolve_static_weights(_env, SUB_POLICIES, _idle_partner, cfg, seed=0)
    assert weights.argmax() == 1
    assert np.isclose(weights.sum(), 1.0)
    assert np.mean(history.scores[-1]) > np.mean(history.scores[0])


def test_an_interrupted_search_resumes_to_the_same_result(tmp_path):
    pytest.importorskip("cma")
    path = str(tmp_path / "state.json")
    full, _ = evolve_static_weights(
        _env, SUB_POLICIES, _idle_partner, EvolutionConfig(n_generations=6, **SMALL), seed=0
    )
    evolve_static_weights(
        _env, SUB_POLICIES, _idle_partner, EvolutionConfig(n_generations=2, **SMALL), seed=0, state_path=path
    )
    resumed, history = evolve_static_weights(
        _env, SUB_POLICIES, _idle_partner, EvolutionConfig(n_generations=6, **SMALL), seed=0, state_path=path
    )
    assert np.array_equal(full, resumed)
    assert len(history) == 6
    with open(path) as f:
        assert len(json.load(f)["scores"]) == 6


def test_a_finished_search_returns_its_result_without_playing(tmp_path):
    pytest.importorskip("cma")
    path = str(tmp_path / "state.json")
    cfg = EvolutionConfig(n_generations=2, **SMALL)
    weights, _ = evolve_static_weights(_env, SUB_POLICIES, _idle_partner, cfg, seed=0, state_path=path)

    def no_more_partners(_rng):
        raise AssertionError("a finished search should not sample partners")

    again, _ = evolve_static_weights(_env, SUB_POLICIES, no_more_partners, cfg, seed=0, state_path=path)
    assert np.array_equal(weights, again)
