"""QMIX and VDN Team Controller for Multi-Agent Reinforcement Learning.

Integrates Value Factorization credit assignment with the Arena simulation lifecycle.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from marl_arena.config import CONFIG
from marl_arena.controllers.base import BaseTeamController, ControllerContext, obstacle_rays
from marl_arena.models import AgentSnapshot, StepDecision, TransitionRecord
from marl_arena.rl.actions import (
    NUM_ACTIONS,
    action_to_decision,
    global_obs_dim,
    local_obs_dim,
)
from marl_arena.rl.qmix import MultiAgentReplayBuffer, QMixTrainer


class QMixTeamController(BaseTeamController):
    """Team controller using QMIX or VDN value factorization in JAX."""

    def __init__(
        self,
        team_name: str,
        paradigm: str = "QMIX",
        rng_seed: int = 42,
        mixer_type: str = "qmix",
        hidden_dim: int = 64,
        embed_dim: int = 32,
        buffer_capacity: int = 10000,
        batch_size: int = 32,
        learning_rate: float = 5e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9995,
        train_every: int = 4,
        load_checkpoints: bool = False,
    ) -> None:
        super().__init__(team_name, rng_seed)
        self.paradigm = paradigm.upper()
        self.paradigm_name = self.paradigm
        self.mixer_type = mixer_type.lower()
        self.ray_count = CONFIG.obs_obstacle_rays
        self.obs_dim = local_obs_dim(self.ray_count)
        self.state_dim = global_obs_dim(self.ray_count)
        self.n_agents = 3

        self.hidden_dim = int(hidden_dim)
        self.batch_size = batch_size
        self.train_every = train_every
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.training_enabled = True
        self.frozen = False
        self.step_counter = 0
        self.last_loss = 0.0
        self.last_td_error = 0.0

        self.trainer = QMixTrainer(
            n_agents=self.n_agents,
            obs_dim=self.obs_dim,
            state_dim=self.state_dim,
            action_dim=NUM_ACTIONS,
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            mixer_type=self.mixer_type,
            learning_rate=learning_rate,
            gamma=gamma,
            seed=rng_seed,
        )

        self.buffer = MultiAgentReplayBuffer(
            capacity=buffer_capacity,
            n_agents=self.n_agents,
            obs_dim=self.obs_dim,
            state_dim=self.state_dim,
            seed=rng_seed + 100,
        )

        self._agent_slot_map: Dict[str, int] = {}
        self._prev_step: Optional[Dict[str, Any]] = None
        self._pending_step: Optional[Dict[str, Any]] = None

        if load_checkpoints:
            self._load_if_exists()

    def set_training(self, enabled: bool) -> None:
        self.training_enabled = enabled

    def _register_agent_slots(self, all_agents: Iterable[AgentSnapshot]) -> None:
        allies = sorted(
            [agent for agent in all_agents if agent.team_name == self.team_name],
            key=lambda item: item.agent_id,
        )
        for index, agent in enumerate(allies):
            self._agent_slot_map[agent.agent_id] = index

    def _get_ray_features(self, all_agents: List[AgentSnapshot], context: ControllerContext, scale: float) -> Dict[str, np.ndarray]:
        if not self.ray_count:
            return {}
        live = [agent for agent in all_agents if agent.alive]
        if not live or context.obstacle_boxes is None:
            return {agent.agent_id: np.zeros(self.ray_count, dtype=float) for agent in all_agents}
        ray_rows = obstacle_rays(
            np.array([[agent.position[0], agent.position[2]] for agent in live], dtype=float),
            np.array([agent.heading_deg for agent in live], dtype=float),
            context.obstacle_boxes,
            scale,
            self.ray_count,
        )
        result = {agent.agent_id: row for agent, row in zip(live, ray_rows, strict=True)}
        for agent in all_agents:
            if agent.agent_id not in result:
                result[agent.agent_id] = np.zeros(self.ray_count, dtype=float)
        return result

    def decide(
        self,
        agent: AgentSnapshot,
        all_agents: Iterable[AgentSnapshot],
        context: ControllerContext,
    ) -> StepDecision:
        return self.decide_many([agent], all_agents, context)[agent.agent_id]

    def decide_many(
        self,
        agents: List[AgentSnapshot],
        all_agents: Iterable[AgentSnapshot],
        context: ControllerContext,
    ) -> Dict[str, StepDecision]:
        all_agents_list = list(all_agents)
        self._register_agent_slots(all_agents_list)
        team_obs, global_state, mask = self.team_features(all_agents_list, context)
        return self._choose(agents, all_agents_list, context, team_obs, global_state, mask)

    def team_features(self, all_agents_list, context):
        """Encode the current snapshot without advancing the policy RNG."""
        scale = context.arena_size * 0.5
        rays_by_id = self._get_ray_features(all_agents_list, context, scale)

        # Team agents ordered by ID
        team_members = sorted(
            [a for a in all_agents_list if a.team_name == self.team_name],
            key=lambda item: item.agent_id,
        )

        team_obs = np.zeros((self.n_agents, self.obs_dim), dtype=np.float32)
        mask = np.zeros((self.n_agents,), dtype=np.float32)

        for i, member in enumerate(team_members):
            if member.alive:
                mask[i] = 1.0
                feat = self.build_local_features(member, all_agents_list, scale)
                if self.ray_count > 0:
                    feat = np.concatenate((feat, rays_by_id.get(member.agent_id, np.zeros(self.ray_count))))
                team_obs[i] = feat.astype(np.float32)

        # Centralized global state
        global_state = self.build_global_features(all_agents_list, scale, rays_by_id, self.ray_count).astype(np.float32)

        return team_obs, global_state, mask

    def _choose(self, agents, all_agents_list, context, team_obs, global_state, mask):
        # Action selection
        current_eps = 0.0 if (not self.training_enabled or self.frozen) else self.epsilon
        actions = self.trainer.select_actions(team_obs, epsilon=current_eps)

        # Store pending step for transition collection
        self._pending_step = {
            "obs": team_obs,
            "actions": actions,
            "state": global_state,
            "mask": mask,
        }

        # Generate physics decisions for requesting agents
        decisions: Dict[str, StepDecision] = {}
        for agent in agents:
            if not agent.alive:
                continue
            slot_idx = self._agent_slot_map.get(agent.agent_id, 0)
            action_idx = int(actions[slot_idx])
            decisions[agent.agent_id] = action_to_decision(
                self, agent, all_agents_list, action_idx, context.shoot_range
            )
        return decisions

    def update(self, transitions: List[TransitionRecord]) -> None:
        team_trans = [t for t in transitions if t.team_name == self.team_name]
        if not team_trans or self._pending_step is None:
            return

        team_reward = float(sum(t.reward for t in team_trans))
        team_done = bool(all(t.done for t in team_trans))

        if self.training_enabled and not self.frozen:
            if self._prev_step is not None:
                self.buffer.add(
                    obs=self._prev_step["obs"],
                    actions=self._prev_step["actions"],
                    reward=self._prev_reward,
                    next_obs=self._pending_step["obs"],
                    state=self._prev_step["state"],
                    next_state=self._pending_step["state"],
                    done=False,
                    mask=self._prev_step["mask"],
                    next_mask=self._pending_step["mask"],
                )

            self._prev_step = self._pending_step
            self._prev_reward = team_reward

            if team_done:
                self.buffer.add(
                    obs=self._prev_step["obs"],
                    actions=self._prev_step["actions"],
                    reward=self._prev_reward,
                    next_obs=np.zeros_like(self._prev_step["obs"]),
                    state=self._prev_step["state"],
                    next_state=self._prev_step["state"],
                    done=True,
                    mask=self._prev_step["mask"],
                    next_mask=np.zeros(self.n_agents, dtype=np.float32),
                )
                self._prev_step = None

            # Periodic TD learning step
            self.step_counter += 1
            if len(self.buffer) >= self.batch_size and self.step_counter % self.train_every == 0:
                batch = self.buffer.sample(self.batch_size)
                loss, td_err = self.trainer.train_step(batch)
                self.last_loss = loss
                self.last_td_error = td_err
                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def finish_episode(self, final_features=None) -> Dict[str, Any]:
        # If `_prev_step` is still pending at match end, the team still had surviving agents
        # (a true team wipe already flushed with `done=True` inside `update`). Treat the match
        # boundary as a truncation (`done=False`) so TD targets bootstrap through it, matching PPO.
        if self._prev_step is not None and self.training_enabled and not self.frozen:
            if final_features is None:
                raise ValueError("Surviving teams require final post-action features")
            obs, state, mask = final_features
            self.buffer.add(
                obs=self._prev_step["obs"],
                actions=self._prev_step["actions"],
                reward=self._prev_reward,
                next_obs=obs,
                state=self._prev_step["state"],
                next_state=state,
                done=False,
                mask=self._prev_step["mask"],
                next_mask=mask,
            )
            self._prev_step = None
        self._pending_step = None

        return {
            "loss": float(self.last_loss),
            "td_error": float(self.last_td_error),
            "epsilon": float(self.epsilon),
            "buffer_size": len(self.buffer),
        }

    def _checkpoint_path(self, directory: Optional[Path] = None) -> Path:
        root = CONFIG.rl_checkpoint_dir if directory is None else directory
        slug = self.team_name.lower().replace(" ", "_")
        suffix = self.paradigm.lower()
        return root / f"{slug}_{suffix}.npz"

    def _load_if_exists(self) -> None:
        path = self._checkpoint_path()
        if path.exists():
            self.load(path.parent)

    def save(self, directory: Path) -> None:
        path = self._checkpoint_path(directory)
        path.parent.mkdir(parents=True, exist_ok=True)

        arrays: Dict[str, np.ndarray] = {}
        # Save online params
        for net_key, net_params in self.trainer.online_params.items():
            for p_name, p_val in net_params.items():
                if isinstance(p_val, dict):
                    for sub_name, sub_val in p_val.items():
                        arrays[f"online::{net_key}::{p_name}::{sub_name}"] = np.asarray(sub_val)
                elif isinstance(p_val, tuple):
                    for layer_idx, layer_dict in enumerate(p_val):
                        for sub_name, sub_val in layer_dict.items():
                            arrays[f"online::{net_key}::{p_name}::{layer_idx}::{sub_name}"] = np.asarray(sub_val)
                else:
                    arrays[f"online::{net_key}::{p_name}"] = np.asarray(p_val)

        metadata = {
            "paradigm": self.paradigm,
            "mixer_type": self.mixer_type,
            "epsilon": self.epsilon,
            "step_counter": self.step_counter,
        }
        arrays["__metadata__"] = np.asarray(json.dumps(metadata))

        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                np.savez_compressed(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    def load(self, directory: Path) -> None:
        path = self._checkpoint_path(directory)
        if not path.exists():
            return
        with np.load(path, allow_pickle=False) as saved:
            if "__metadata__" in saved:
                meta = json.loads(str(saved["__metadata__"]))
                self.epsilon = meta.get("epsilon", self.epsilon)
                self.step_counter = meta.get("step_counter", self.step_counter)
            # Until A-59 only the two metadata fields above were restored: a loaded controller kept its fresh
            # random weights, so no QMIX/VDN checkpoint could be evaluated from disk.
            restored = {
                net_key: {
                    name: self._restore_leaf(saved, f"online::{net_key}::{name}", value)
                    for name, value in net_params.items()
                }
                for net_key, net_params in self.trainer.online_params.items()
            }
        self.trainer.online_params = restored
        # The target network starts as a copy of what was saved; the Adam moments are not stored, so they restart.
        self.trainer.target_params = jax.tree_util.tree_map(lambda leaf: jnp.copy(leaf), restored)

    @classmethod
    def _restore_leaf(cls, saved: Any, prefix: str, template: Any) -> Any:
        """Rebuild one entry of the parameter tree from the arrays `save` flattened it into."""
        if isinstance(template, dict):
            return {name: cls._restore_leaf(saved, f"{prefix}::{name}", value) for name, value in template.items()}
        if isinstance(template, tuple):
            return tuple(cls._restore_leaf(saved, f"{prefix}::{index}", layer) for index, layer in enumerate(template))
        if prefix not in saved:
            raise ValueError(f"checkpoint has no array {prefix!r}; it was written by a different network layout")
        array = saved[prefix]
        if tuple(array.shape) != tuple(template.shape):
            raise ValueError(
                f"{prefix}: checkpoint shape {tuple(array.shape)} does not match this controller's "
                f"{tuple(template.shape)}; build the controller at the width it was trained at"
            )
        return jnp.asarray(array, dtype=template.dtype)
