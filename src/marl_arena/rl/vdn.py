"""Value-Decomposition Networks (VDN) in JAX.

Specialization of value factorization with purely additive decomposition:
Q_tot(o, a) = sum_{i=1}^N Q_i(o_i, a_i) (Sunehag et al., 2017).
"""

from __future__ import annotations

from typing import Any

from marl_arena.rl.qmix import (
    MultiAgentReplayBuffer,
    QMixTrainer,
    agent_q_forward,
    init_agent_q_params,
    vdn_mixer_forward,
)


class VDNTrainer(QMixTrainer):
    """Trainer for Value-Decomposition Networks (VDN)."""

    def __init__(
        self,
        n_agents: int = 3,
        obs_dim: int = 9,
        state_dim: int = 45,
        action_dim: int = 8,
        hidden_dim: int = 64,
        learning_rate: float = 5e-4,
        gamma: float = 0.99,
        target_update_tau: float = 0.01,
        max_grad_norm: float = 10.0,
        seed: int = 42,
    ) -> None:
        super().__init__(
            n_agents=n_agents,
            obs_dim=obs_dim,
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            mixer_type="vdn",
            learning_rate=learning_rate,
            gamma=gamma,
            target_update_tau=target_update_tau,
            max_grad_norm=max_grad_norm,
            seed=seed,
        )


__all__ = [
    "VDNTrainer",
    "MultiAgentReplayBuffer",
    "agent_q_forward",
    "init_agent_q_params",
    "vdn_mixer_forward",
]
