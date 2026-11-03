"""Unit tests for QMIX and VDN value factorization in JAX."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from marl_arena.rl.qmix import (
    MultiAgentReplayBuffer,
    QMixTrainer,
    agent_q_forward,
    init_agent_q_params,
    init_qmix_mixer_params,
    qmix_mixer_forward,
    vdn_mixer_forward,
)
from marl_arena.rl.vdn import VDNTrainer


def test_agent_q_network() -> None:
    key = jax.random.PRNGKey(0)
    params = init_agent_q_params(key, obs_dim=9, action_dim=8, hidden_dim=32)

    # Single agent observation
    single_obs = jax.random.normal(key, (9,))
    q_vals = agent_q_forward(params, single_obs)
    assert q_vals.shape == (8,)

    # Batched multi-agent observations (batch=4, agents=3, obs_dim=9)
    batch_obs = jax.random.normal(key, (4, 3, 9))
    batch_q = agent_q_forward(params, batch_obs)
    assert batch_q.shape == (4, 3, 8)


def test_vdn_mixer() -> None:
    agent_qs = jnp.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.5]])  # (2, 3)
    q_tot = vdn_mixer_forward(agent_qs)
    expected = jnp.array([6.0, 2.0])
    np.testing.assert_allclose(np.asarray(q_tot), np.asarray(expected), rtol=1e-5)

    # Test with mask (e.g. agent 3 dead in batch 1)
    mask = jnp.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    q_tot_masked = vdn_mixer_forward(agent_qs, mask)
    expected_masked = jnp.array([3.0, 2.0])
    np.testing.assert_allclose(np.asarray(q_tot_masked), np.asarray(expected_masked), rtol=1e-5)


def test_qmix_monotonicity() -> None:
    """Verify Rashid et al. (2018) monotonicity property: d(Q_tot)/d(Q_i) >= 0."""
    key = jax.random.PRNGKey(42)
    mixer_params = init_qmix_mixer_params(key, n_agents=3, state_dim=45, embed_dim=16)

    # Define scalar Q_tot function for a single sample wrt agent_qs
    def q_tot_wrt_agent_qs(agent_qs_single: jax.Array, state_single: jax.Array) -> jax.Array:
        # Expand to batch=1
        qs_batch = jnp.expand_dims(agent_qs_single, axis=0)
        state_batch = jnp.expand_dims(state_single, axis=0)
        return qmix_mixer_forward(mixer_params, qs_batch, state_batch)[0]

    grad_fn = jax.grad(q_tot_wrt_agent_qs, argnums=0)

    # Test across 20 distinct random states and agent Q-values
    for step in range(20):
        key, subkey1, subkey2 = jax.random.split(key, 3)
        sample_qs = jax.random.normal(subkey1, (3,))
        sample_state = jax.random.normal(subkey2, (45,))

        grads = grad_fn(sample_qs, sample_state)
        # All partial derivatives must be strictly non-negative (allowing for float precision)
        grads_np = np.asarray(grads)
        assert np.all(grads_np >= -1e-6), f"Monotonicity violated at step {step}: grads={grads_np}"


def test_qmix_igm_condition() -> None:
    """Verify Individual-Global-Max (IGM) property: argmax_a Q_tot = [argmax_a Q_i]."""
    key = jax.random.PRNGKey(101)
    mixer_params = init_qmix_mixer_params(key, n_agents=3, state_dim=45, embed_dim=16)
    sample_state = jnp.expand_dims(jax.random.normal(key, (45,)), axis=0)

    # Candidate Q-values for 3 agents with 2 possible actions each
    q1 = [2.0, 5.0]  # argmax is action 1
    q2 = [4.0, 1.0]  # argmax is action 0
    q3 = [3.0, 6.0]  # argmax is action 1
    expected_optimal_actions = (1, 0, 1)

    best_q_tot = -float("inf")
    best_joint_action = None

    for a1 in range(2):
        for a2 in range(2):
            for a3 in range(2):
                agent_qs = jnp.array([[q1[a1], q2[a2], q3[a3]]])
                q_tot = float(qmix_mixer_forward(mixer_params, agent_qs, sample_state)[0])
                if q_tot > best_q_tot:
                    best_q_tot = q_tot
                    best_joint_action = (a1, a2, a3)

    assert best_joint_action == expected_optimal_actions


def test_replay_buffer() -> None:
    buffer = MultiAgentReplayBuffer(capacity=10, n_agents=3, obs_dim=9, state_dim=45, seed=7)
    assert len(buffer) == 0

    obs = np.ones((3, 9), dtype=np.float32)
    actions = np.array([0, 1, 2], dtype=np.int64)
    next_obs = np.ones((3, 9), dtype=np.float32) * 2
    state = np.zeros(45, dtype=np.float32)
    next_state = np.ones(45, dtype=np.float32)

    for i in range(15):
        buffer.add(obs, actions, float(i), next_obs, state, next_state, done=False)

    assert len(buffer) == 10  # Capped at capacity

    batch = buffer.sample(4)
    assert batch["obs"].shape == (4, 3, 9)
    assert batch["actions"].shape == (4, 3)
    assert batch["rewards"].shape == (4,)
    assert batch["states"].shape == (4, 45)


def test_qmix_trainer_step() -> None:
    trainer = QMixTrainer(
        n_agents=3,
        obs_dim=9,
        state_dim=45,
        action_dim=8,
        hidden_dim=32,
        mixer_type="qmix",
        learning_rate=1e-3,
        seed=1,
    )

    batch_size = 8
    rng = np.random.default_rng(0)
    batch = {
        "obs": rng.standard_normal((batch_size, 3, 9)).astype(np.float32),
        "actions": rng.integers(0, 8, size=(batch_size, 3)).astype(np.int64),
        "rewards": rng.standard_normal(batch_size).astype(np.float32),
        "next_obs": rng.standard_normal((batch_size, 3, 9)).astype(np.float32),
        "states": rng.standard_normal((batch_size, 45)).astype(np.float32),
        "next_states": rng.standard_normal((batch_size, 45)).astype(np.float32),
        "dones": np.zeros(batch_size, dtype=np.float32),
        "masks": np.ones((batch_size, 3), dtype=np.float32),
    }

    initial_loss, _ = trainer.train_step(batch)
    assert np.isfinite(initial_loss)

    # Overfit on this single batch for several steps to ensure loss decreases
    losses = [initial_loss]
    for _ in range(20):
        loss, _ = trainer.train_step(batch)
        losses.append(loss)

    assert losses[-1] < losses[0], f"Loss failed to decrease: {losses[0]} -> {losses[-1]}"

    # Action selection test
    actions = trainer.select_actions(batch["obs"][:2], epsilon=0.0)
    assert actions.shape == (2, 3)
    assert np.all((actions >= 0) & (actions < 8))

    # Epsilon explore
    explore_actions = trainer.select_actions(batch["obs"][:2], epsilon=1.0)
    assert explore_actions.shape == (2, 3)


def test_vdn_trainer_step() -> None:
    trainer = VDNTrainer(
        n_agents=3,
        obs_dim=9,
        state_dim=45,
        action_dim=8,
        hidden_dim=32,
        learning_rate=1e-3,
        seed=2,
    )

    batch_size = 4
    rng = np.random.default_rng(42)
    batch = {
        "obs": rng.standard_normal((batch_size, 3, 9)).astype(np.float32),
        "actions": rng.integers(0, 8, size=(batch_size, 3)).astype(np.int64),
        "rewards": rng.standard_normal(batch_size).astype(np.float32),
        "next_obs": rng.standard_normal((batch_size, 3, 9)).astype(np.float32),
        "states": rng.standard_normal((batch_size, 45)).astype(np.float32),
        "next_states": rng.standard_normal((batch_size, 45)).astype(np.float32),
        "dones": np.zeros(batch_size, dtype=np.float32),
        "masks": np.ones((batch_size, 3), dtype=np.float32),
    }

    loss, _ = trainer.train_step(batch)
    assert np.isfinite(loss)
    actions = trainer.select_actions(batch["obs"], epsilon=0.0)
    assert actions.shape == (batch_size, 3)
