"""Unit tests for policies/zsceval_policy.py.

The wrapper's own logic is tested with a fake actor. Whether it reproduces real
ZSC-Eval actors is tested on a policy pool, and skipped without one.

Usage:
    pytest adhoc_teamwork/tests/unit/policies/test_zsceval_policy.py
"""

import os

import numpy as np
import pytest
import torch
import torch.nn as nn

from adhoc_teamwork.policies.nn_agent import NNAgent
from adhoc_teamwork.policies.zsceval_policy import ZSCEvalPolicy, load_zsceval_policy
from adhoc_teamwork.population.zsceval_pool import default_pool_root

LAYOUT = "unident_s"
GRID = (2, 3, 4)


class _FakeActHead:
    """Softmax of the first two features, with masked actions removed."""

    def get_probs(self, features, available):
        logits = features[:, :2]
        return torch.softmax(logits if available is None else logits.masked_fill(~available, -1e10), dim=-1)


class _FakeActor(nn.Module):
    """Records the raw observations it was given; its GRU adds one to the state."""

    def __init__(self, recurrent):
        super().__init__()
        self.hidden_size, self._recurrent_N = 2, 1
        self._use_recurrent_policy, self._use_naive_recurrent_policy = recurrent, False
        self.act = _FakeActHead()

    def base(self, raw_obs):
        self.raw_obs = raw_obs
        return raw_obs.reshape(raw_obs.shape[0], -1)[:, :2]

    def rnn(self, features, state, not_done):
        assert (not_done == 1).all(), "episodes end together, so no state is reset midway"
        return features, state + 1


def _policy(recurrent=False):
    return ZSCEvalPolicy(_FakeActor(recurrent), GRID, num_actions=2)


def test_observations_are_restored_to_the_raw_grid_and_scale():
    policy = _policy()
    obs = torch.rand(5, policy.obs_dim)
    policy.action_probs(obs, policy.initial_state(5))
    assert policy.obs_dim == 24
    assert torch.allclose(policy.actor.raw_obs, obs.reshape(5, *GRID) * 255.0)


def test_a_feed_forward_actor_leaves_its_state_unchanged():
    policy = _policy(recurrent=False)
    _, state = policy.action_probs(torch.rand(2, 24), policy.initial_state(2))
    assert (state == 0).all()


def test_a_recurrent_actor_advances_its_state():
    policy = _policy(recurrent=True)
    _, state = policy.action_probs(torch.rand(2, 24), policy.initial_state(2))
    assert state.shape == (2, 1, 2) and (state == 1).all()


def test_the_mask_reaches_the_action_head():
    policy = _policy()
    probs, _ = policy.action_probs(torch.rand(3, 24), policy.initial_state(3), torch.tensor([[True, False]] * 3))
    assert torch.allclose(probs, torch.tensor([[1.0, 0.0]] * 3))


# --- real actors -----------------------------------------------------------------


@pytest.fixture(scope="module")
def env():
    pytest.importorskip("zsceval")
    from adhoc_teamwork.envs.zsceval_adapter import make_overcooked_env

    return make_overcooked_env(LAYOUT, horizon=50)


@pytest.fixture(scope="module")
def pool_root():
    root = default_pool_root()
    if not os.path.isdir(os.path.join(root, LAYOUT)):
        pytest.skip(f"no ZSC-Eval policy pool at {root}")
    return root


def _raw_actor_probs(wrapper, raw_obs, rnn_state, mask):
    """What R_Actor itself computes, going through its own forward path."""
    actor = wrapper.actor
    features = actor.base(raw_obs)
    if wrapper.is_recurrent:
        features, rnn_state = actor.rnn(features, rnn_state, torch.ones(raw_obs.shape[0], 1))
    return actor.act.action_out(features, mask).probs


@pytest.mark.parametrize(
    "rel_path, recurrent",
    [
        (f"{LAYOUT}/hsp/s1/hsp/hsp21_final_w0_actor.pt", False),
        (f"{LAYOUT}/traj/s2/traj-S2-s36/1.pt", True),
        (f"{LAYOUT}/fcp/s1/sp/sp1_final_actor.pt", None),
    ],
)
def test_matches_raw_actor_on_real_observations(env, pool_root, rel_path, recurrent):
    wrapper = load_zsceval_policy(pool_root, LAYOUT, rel_path)
    if recurrent is not None:
        assert wrapper.is_recurrent == recurrent
    obs = torch.as_tensor(env.reset(), dtype=torch.float32)
    raw = env.raw_env.featurize_fn(env.raw_env.base_env.state)
    raw_obs = torch.as_tensor(np.stack(raw), dtype=torch.float32)
    mask = torch.as_tensor(env.legal_actions(), dtype=torch.bool)
    state = wrapper.initial_state(2)
    with torch.no_grad():
        ours, new_state = wrapper.action_probs(obs, state, mask)
        theirs = _raw_actor_probs(wrapper, raw_obs, state, mask)
    assert torch.allclose(ours, theirs, atol=1e-5)
    assert torch.allclose(ours.sum(-1), torch.ones(2))
    if wrapper.is_recurrent:
        assert not torch.allclose(new_state, state)


def test_loaded_actors_are_frozen(pool_root):
    pytest.importorskip("zsceval")
    wrapper = load_zsceval_policy(pool_root, LAYOUT, f"{LAYOUT}/fcp/s1/sp/sp1_final_actor.pt")
    assert not any(p.requires_grad for p in wrapper.parameters())
    assert not wrapper.actor.training


def test_batched_and_single_inference_agree(env, pool_root):
    wrapper = load_zsceval_policy(pool_root, LAYOUT, f"{LAYOUT}/traj/s2/traj-S2-s36/1.pt")
    obs, legal = env.reset(), env.legal_actions()
    batched, single = NNAgent(wrapper), [NNAgent(wrapper), NNAgent(wrapper)]
    batched.reset(batch_size=2)
    for agent in single:
        agent.reset()
    for _ in range(5):
        batch_probs = batched.probs_batch(obs, legal).numpy()
        for i in range(2):
            assert np.allclose(batch_probs[i], single[i].action_probs(obs[i], legal[i]), atol=1e-5)
        result = env.step([4, 4])  # STAY
        obs, legal = result.obs, env.legal_actions()
