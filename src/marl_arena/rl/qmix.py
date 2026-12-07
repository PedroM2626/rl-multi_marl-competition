"""Value Factorization Networks for Cooperative MARL: QMIX and VDN in JAX.

Implements cooperative credit assignment via monotonic value factorization:
1. AgentQNetwork: Independent utility networks Q_i(o_i, a_i) for intra-team agents.
2. VDNMixer: Additive value decomposition Q_tot = sum_i Q_i (Sunehag et al., 2017).
3. QMIXMixer: Non-linear monotonic factorization Q_tot = Mixer(Q_1..Q_N, s)
   satisfying d(Q_tot)/d(Q_i) >= 0 via absolute hypernetwork weights (Rashid et al., 2018).
4. MultiAgentReplayBuffer: Off-policy circular replay storage.
5. QMixTrainer: Double Q-learning TD updates with JIT compilation.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------------------
# Weight initialization helpers matching repo conventions
# ---------------------------------------------------------------------------

def _dense_init(key: jax.Array, input_dim: int, output_dim: int) -> Dict[str, jax.Array]:
    bound = 1.0 / np.sqrt(max(1, input_dim))
    weight_key, bias_key = jax.random.split(key)
    return {
        "kernel": jax.random.uniform(weight_key, (input_dim, output_dim), minval=-bound, maxval=bound),
        "bias": jax.random.uniform(bias_key, (output_dim,), minval=-bound, maxval=bound),
    }


def _mlp_init(key: jax.Array, input_dim: int, output_dim: int, hidden_dim: int) -> Tuple[Dict[str, jax.Array], ...]:
    dimensions = (input_dim, hidden_dim, hidden_dim, output_dim)
    keys = jax.random.split(key, len(dimensions) - 1)
    return tuple(_dense_init(k, before, after) for k, before, after in zip(keys, dimensions, dimensions[1:]))


def _mlp_forward(layers: Tuple[Dict[str, jax.Array], ...], x: jax.Array) -> jax.Array:
    val = x
    for i, layer in enumerate(layers):
        val = val @ layer["kernel"] + layer["bias"]
        if i + 1 < len(layers):
            val = jax.nn.relu(val)
    return val


# ---------------------------------------------------------------------------
# Agent Q-Network
# ---------------------------------------------------------------------------

def init_agent_q_params(
    key: jax.Array, obs_dim: int, action_dim: int, hidden_dim: int = 64
) -> Dict[str, Any]:
    """Initialize weights for the local observation Q-network."""
    keys = jax.random.split(key, 3)
    return {
        "fc1": _dense_init(keys[0], obs_dim, hidden_dim),
        "fc2": _dense_init(keys[1], hidden_dim, hidden_dim),
        "out": _dense_init(keys[2], hidden_dim, action_dim),
    }


@jax.jit
def agent_q_forward(params: Dict[str, Any], obs: jax.Array) -> jax.Array:
    """Forward pass of Agent Q network.

    Args:
        params: Agent network parameters.
        obs: Observation tensor of shape (..., obs_dim).

    Returns:
        Q-values of shape (..., action_dim).
    """
    x = jax.nn.relu(obs @ params["fc1"]["kernel"] + params["fc1"]["bias"])
    x = jax.nn.relu(x @ params["fc2"]["kernel"] + params["fc2"]["bias"])
    q = x @ params["out"]["kernel"] + params["out"]["bias"]
    return q


# ---------------------------------------------------------------------------
# QMIX Mixer with Monotonic Hypernetworks
# ---------------------------------------------------------------------------

def init_qmix_mixer_params(
    key: jax.Array,
    n_agents: int,
    state_dim: int,
    embed_dim: int = 32,
    hyper_hidden_dim: int = 64,
) -> Dict[str, Any]:
    """Initialize QMIX hypernetworks and bias generators.

    Monotonicity constraint:
        w1 >= 0 and w2 >= 0 enforced via absolute value |W(s)|.
    """
    keys = jax.random.split(key, 5)
    return {
        "hyper_w1": _mlp_init(keys[0], state_dim, n_agents * embed_dim, hyper_hidden_dim),
        "hyper_b1": _dense_init(keys[1], state_dim, embed_dim),
        "hyper_w2": _mlp_init(keys[2], state_dim, embed_dim * 1, hyper_hidden_dim),
        "hyper_b2_1": _dense_init(keys[3], state_dim, embed_dim),
        "hyper_b2_2": _dense_init(keys[4], embed_dim, 1),
    }


@jax.jit
def qmix_mixer_forward(
    params: Dict[str, Any],
    agent_qs: jax.Array,
    state: jax.Array,
    mask: Optional[jax.Array] = None,
) -> jax.Array:
    """Forward pass through QMIX mixing network.

    Args:
        params: Mixer parameters containing hypernetworks.
        agent_qs: Individual selected agent Q-values of shape (batch, n_agents).
        state: Centralized global state of shape (batch, state_dim).
        mask: Optional agent active mask of shape (batch, n_agents). A dead agent's Q-value is zeroed before
            mixing, exactly as `vdn_mixer_forward` does, so the two factorisations treat dead agents alike.

    Returns:
        q_tot: Joint total Q-value of shape (batch,).
    """
    if mask is not None:
        agent_qs = agent_qs * mask
    batch_size = agent_qs.shape[0]
    n_agents = agent_qs.shape[1]
    embed_dim = params["hyper_b1"]["bias"].shape[0]

    # Hypernetwork 1 -> Weights W1 (must be non-negative)
    w1 = _mlp_forward(params["hyper_w1"], state)
    w1 = jnp.abs(w1)
    w1 = jnp.reshape(w1, (batch_size, n_agents, embed_dim))

    # Bias 1
    b1 = state @ params["hyper_b1"]["kernel"] + params["hyper_b1"]["bias"]
    b1 = jnp.reshape(b1, (batch_size, 1, embed_dim))

    # Layer 1
    # agent_qs: (batch, 1, n_agents) @ w1: (batch, n_agents, embed_dim) -> (batch, 1, embed_dim)
    agent_qs_reshaped = jnp.reshape(agent_qs, (batch_size, 1, n_agents))
    hidden = jax.nn.elu(jnp.matmul(agent_qs_reshaped, w1) + b1)

    # Hypernetwork 2 -> Weights W2 (must be non-negative)
    w2 = _mlp_forward(params["hyper_w2"], state)
    w2 = jnp.abs(w2)
    w2 = jnp.reshape(w2, (batch_size, embed_dim, 1))

    # Bias 2 (state -> embed_dim -> 1)
    b2_h = jax.nn.relu(state @ params["hyper_b2_1"]["kernel"] + params["hyper_b2_1"]["bias"])
    b2 = b2_h @ params["hyper_b2_2"]["kernel"] + params["hyper_b2_2"]["bias"]
    b2 = jnp.reshape(b2, (batch_size, 1, 1))

    # Output Layer
    q_tot = jnp.matmul(hidden, w2) + b2
    return jnp.reshape(q_tot, (batch_size,))


# ---------------------------------------------------------------------------
# VDN Mixer (Additive Decomposition)
# ---------------------------------------------------------------------------

@jax.jit
def vdn_mixer_forward(agent_qs: jax.Array, mask: Optional[jax.Array] = None) -> jax.Array:
    """Additive value decomposition: Q_tot = sum_i Q_i.

    Args:
        agent_qs: Individual Q-values of shape (batch, n_agents).
        mask: Optional agent active mask of shape (batch, n_agents).

    Returns:
        q_tot: Joint total Q-value of shape (batch,).
    """
    if mask is not None:
        return jnp.sum(agent_qs * mask, axis=-1)
    return jnp.sum(agent_qs, axis=-1)


def trainable_parameter_count(
    mixer_type: str,
    obs_dim: int,
    state_dim: int,
    hidden_dim: int,
    embed_dim: int = 32,
    n_agents: int = 3,
    action_dim: int = 8,
) -> int:
    """Trainable parameters of one QMIX or VDN team: the agent network, plus the hypernetwork mixer for QMIX.

    Target networks are copies and are not counted, the same convention `rl_controller.parameter_count` uses
    for the PPO arms (actor plus critic, one set of weights each).
    """
    key = jax.random.PRNGKey(0)
    total = sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(
        init_agent_q_params(key, obs_dim, action_dim, hidden_dim)))
    if mixer_type.lower() == "qmix":
        total += sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(
            init_qmix_mixer_params(key, n_agents, state_dim, embed_dim=embed_dim)))
    elif mixer_type.lower() != "vdn":
        raise ValueError(f"Unknown mixer_type '{mixer_type}'; choose 'qmix' or 'vdn'.")
    return total


# ---------------------------------------------------------------------------
# Multi-Agent Replay Buffer
# ---------------------------------------------------------------------------

class MultiAgentReplayBuffer:
    """Off-policy circular replay buffer storing multi-agent transitions."""

    def __init__(
        self,
        capacity: int,
        n_agents: int,
        obs_dim: int,
        state_dim: int,
        seed: int = 42,
    ) -> None:
        self.capacity = int(capacity)
        self.n_agents = int(n_agents)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self._rng = np.random.default_rng(seed)

        self.obs = np.zeros((self.capacity, self.n_agents, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.n_agents), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.n_agents, self.obs_dim), dtype=np.float32)
        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)
        self.masks = np.ones((self.capacity, self.n_agents), dtype=np.float32)
        self.next_masks = np.ones((self.capacity, self.n_agents), dtype=np.float32)

        self._ptr = 0
        self._size = 0

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        state: np.ndarray,
        next_state: np.ndarray,
        done: bool,
        mask: Optional[np.ndarray] = None,
        next_mask: Optional[np.ndarray] = None,
    ) -> None:
        self.obs[self._ptr] = np.asarray(obs, dtype=np.float32)
        self.actions[self._ptr] = np.asarray(actions, dtype=np.int64)
        self.rewards[self._ptr] = float(reward)
        self.next_obs[self._ptr] = np.asarray(next_obs, dtype=np.float32)
        self.states[self._ptr] = np.asarray(state, dtype=np.float32)
        self.next_states[self._ptr] = np.asarray(next_state, dtype=np.float32)
        self.dones[self._ptr] = 1.0 if done else 0.0
        if mask is not None:
            self.masks[self._ptr] = np.asarray(mask, dtype=np.float32)
        else:
            self.masks[self._ptr] = 1.0
        if next_mask is not None:
            self.next_masks[self._ptr] = np.asarray(next_mask, dtype=np.float32)
        else:
            self.next_masks[self._ptr] = self.masks[self._ptr]

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        if self._size < batch_size:
            raise ValueError(f"Cannot sample {batch_size} from buffer of size {self._size}")
        indices = self._rng.integers(0, self._size, size=batch_size)
        return {
            "obs": self.obs[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_obs": self.next_obs[indices],
            "states": self.states[indices],
            "next_states": self.next_states[indices],
            "dones": self.dones[indices],
            "masks": self.masks[indices],
            "next_masks": self.next_masks[indices],
        }

    def __len__(self) -> int:
        return self._size


# ---------------------------------------------------------------------------
# QMIX / VDN JIT-Compiled TD Update
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("mixer_type", "gamma", "max_grad_norm", "learning_rate"))
def _td_update_step(
    online_params: Dict[str, Any],
    target_params: Dict[str, Any],
    opt_state: Dict[str, Any],
    batch: Dict[str, jax.Array],
    mixer_type: str = "qmix",
    gamma: float = 0.99,
    max_grad_norm: float = 10.0,
    learning_rate: float = 5e-4,
) -> Tuple[Dict[str, Any], Dict[str, Any], jax.Array, jax.Array]:
    """One gradient step on Double Q-learning TD error with Adam optimizer."""

    def loss_fn(params: Dict[str, Any]) -> Tuple[jax.Array, jax.Array]:
        agent_p = params["agent"]
        mixer_p = params.get("mixer")

        # 1. Forward online agent network on current obs
        # obs: (batch, n_agents, obs_dim) -> (batch, n_agents, action_dim)
        q_eval = agent_q_forward(agent_p, batch["obs"])
        # Select Q-value for chosen actions
        # batch["actions"]: (batch, n_agents) -> (batch, n_agents, 1)
        actions_expanded = jnp.expand_dims(batch["actions"], axis=-1)
        chosen_agent_qs = jnp.take_along_axis(q_eval, actions_expanded, axis=-1).squeeze(-1)

        # 2. Joint evaluation Q_tot
        if mixer_type == "vdn":
            q_tot = vdn_mixer_forward(chosen_agent_qs, batch["masks"])
        else:
            q_tot = qmix_mixer_forward(mixer_p, chosen_agent_qs, batch["states"], batch["masks"])

        # 3. Double Q target calculation
        # a* = argmax_a Q_online(s', a)
        next_q_online = agent_q_forward(agent_p, batch["next_obs"])
        best_next_actions = jnp.argmax(next_q_online, axis=-1, keepdims=True)

        # Evaluate target network at a*
        next_q_target = agent_q_forward(target_params["agent"], batch["next_obs"])
        target_agent_qs = jnp.take_along_axis(next_q_target, best_next_actions, axis=-1).squeeze(-1)

        next_masks = batch.get("next_masks", batch["masks"])
        if mixer_type == "vdn":
            target_q_tot = vdn_mixer_forward(target_agent_qs, next_masks)
        else:
            target_q_tot = qmix_mixer_forward(
                target_params["mixer"], target_agent_qs, batch["next_states"], next_masks
            )

        # TD target: y = r + gamma * (1 - done) * Q_target
        td_target = batch["rewards"] + gamma * (1.0 - batch["dones"]) * target_q_tot
        td_target = jax.lax.stop_gradient(td_target)

        td_error = q_tot - td_target
        loss = jnp.mean(td_error ** 2)
        return loss, jnp.mean(jnp.abs(td_error))

    (loss, mean_td_error), grads = jax.value_and_grad(loss_fn, has_aux=True)(online_params)

    # Gradient clipping
    sq_norm = sum(jnp.sum(leaf * leaf) for leaf in jax.tree_util.tree_leaves(grads))
    grad_norm = jnp.sqrt(sq_norm)
    clip_scale = jnp.minimum(1.0, max_grad_norm / (grad_norm + 1e-6))
    grads = jax.tree_util.tree_map(lambda g: g * clip_scale, grads)

    # Adam optimizer step
    count = opt_state["count"] + 1
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    first = jax.tree_util.tree_map(lambda m, g: beta1 * m + (1.0 - beta1) * g, opt_state["first"], grads)
    second = jax.tree_util.tree_map(lambda v, g: beta2 * v + (1.0 - beta2) * (g * g), opt_state["second"], grads)
    first_hat = jax.tree_util.tree_map(lambda m: m / (1.0 - beta1 ** count), first)
    second_hat = jax.tree_util.tree_map(lambda v: v / (1.0 - beta2 ** count), second)

    new_params = jax.tree_util.tree_map(
        lambda p, m, v: p - learning_rate * m / (jnp.sqrt(v) + eps),
        online_params,
        first_hat,
        second_hat,
    )
    new_opt_state = {"count": count, "first": first, "second": second}
    return new_params, new_opt_state, loss, mean_td_error


# ---------------------------------------------------------------------------
# QMixTrainer Class
# ---------------------------------------------------------------------------

class QMixTrainer:
    """Trainer for QMIX and VDN multi-agent credit assignment."""

    def __init__(
        self,
        n_agents: int = 3,
        obs_dim: int = 9,
        state_dim: int = 45,
        action_dim: int = 8,
        hidden_dim: int = 64,
        embed_dim: int = 32,
        mixer_type: str = "qmix",
        learning_rate: float = 5e-4,
        gamma: float = 0.99,
        target_update_tau: float = 0.01,
        max_grad_norm: float = 10.0,
        seed: int = 42,
    ) -> None:
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.mixer_type = mixer_type.lower()
        if self.mixer_type not in {"qmix", "vdn"}:
            raise ValueError(f"Unknown mixer_type '{mixer_type}'; choose 'qmix' or 'vdn'.")
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = target_update_tau
        self.max_grad_norm = max_grad_norm
        self.rng = np.random.default_rng(seed)

        key = jax.random.PRNGKey(seed)
        key_agent, key_mixer = jax.random.split(key)

        # Initialize online networks
        agent_params = init_agent_q_params(key_agent, obs_dim, action_dim, hidden_dim)
        online_params: Dict[str, Any] = {"agent": agent_params}
        if self.mixer_type == "qmix":
            online_params["mixer"] = init_qmix_mixer_params(
                key_mixer, n_agents, state_dim, embed_dim=embed_dim
            )

        self.online_params = online_params
        # Target networks initialised identically
        self.target_params = jax.tree_util.tree_map(lambda x: jnp.copy(x), self.online_params)

        # Initialize optimizer state
        zeros_first = jax.tree_util.tree_map(jnp.zeros_like, self.online_params)
        zeros_second = jax.tree_util.tree_map(jnp.zeros_like, self.online_params)
        self.opt_state = {"count": jnp.array(0, dtype=jnp.int32), "first": zeros_first, "second": zeros_second}

    def train_step(self, batch: Dict[str, np.ndarray]) -> Tuple[float, float]:
        """Perform a single Double Q-learning TD gradient step.

        Returns:
            Tuple of (loss, mean_td_error).
        """
        jax_batch = {k: jnp.asarray(v) for k, v in batch.items()}
        self.online_params, self.opt_state, loss, td_err = _td_update_step(
            self.online_params,
            self.target_params,
            self.opt_state,
            jax_batch,
            mixer_type=self.mixer_type,
            gamma=self.gamma,
            max_grad_norm=self.max_grad_norm,
            learning_rate=self.learning_rate,
        )

        # Polyak target network update: theta_target = tau * theta_online + (1 - tau) * theta_target
        self.target_params = jax.tree_util.tree_map(
            lambda o, t: self.tau * o + (1.0 - self.tau) * t,
            self.online_params,
            self.target_params,
        )

        return float(loss), float(td_err)

    def select_actions(
        self,
        obs: np.ndarray,
        epsilon: float = 0.0,
    ) -> np.ndarray:
        """Select actions via epsilon-greedy exploration.

        Args:
            obs: Observations of shape (..., n_agents, obs_dim) or (n_agents, obs_dim).
            epsilon: Epsilon exploration rate in [0, 1].

        Returns:
            actions: Selected discrete actions of shape (..., n_agents).
        """
        obs_arr = np.asarray(obs, dtype=np.float32)
        q_vals = np.asarray(agent_q_forward(self.online_params["agent"], obs_arr))
        greedy_actions = np.argmax(q_vals, axis=-1)

        if epsilon <= 0.0:
            return greedy_actions

        random_actions = self.rng.integers(0, self.action_dim, size=greedy_actions.shape)
        explore_mask = self.rng.random(size=greedy_actions.shape) < epsilon
        return np.where(explore_mask, random_actions, greedy_actions)
