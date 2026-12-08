"""Unit tests for scripts/train_population.py.

Usage:
    pytest adhoc_teamwork/tests/unit/scripts/test_train_population.py
"""

from adhoc_teamwork.population.policy_pool import PolicyPool
from adhoc_teamwork.scripts import train_population

SMALL = ["--n-iterations", "1", "--episodes-per-iteration", "1", "--horizon", "5", "--hidden-size", "8", "--quiet"]


def test_arguments_have_defaults():
    args = train_population.parse_args([])
    assert args.n_policies == 3 and args.seed == 0 and not args.no_reward_shaping


def test_the_population_is_saved(tmp_path):
    train_population.main(["--out", str(tmp_path), "--n-policies", "2", *SMALL])
    pool = PolicyPool.load(str(tmp_path))
    assert pool.names() == ["policy_0", "policy_1"] and pool["policy_0"].hidden_size == 8


def test_settings_reach_training(tmp_path, monkeypatch):
    seen = {}

    def fake_train(env, **kwargs):
        seen.update(kwargs, env=env)
        return PolicyPool()

    monkeypatch.setattr(train_population, "train_population", fake_train)
    train_population.main(
        ["--out", str(tmp_path), "--entropy-coef", "0.5", "--seed", "7", "--no-reward-shaping", *SMALL]
    )
    assert seen["cfg"].entropy_coef == 0.5 and seen["base_seed"] == 7
    assert seen["env"].horizon == 5 and not seen["env"].reward_shaping
