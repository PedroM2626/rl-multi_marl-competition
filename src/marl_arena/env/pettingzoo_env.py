"""PettingZoo ParallelEnv interface for the 3v3v3 MARL Arena.

Provides a standard multi-agent environment conforming to the PettingZoo ParallelEnv
and Gymnasium spaces specification. Supports 9 heterogeneous agents (3 teams of 3),
local Box observations, Discrete(8) action spaces, and global state space for CTDE/value
factorization algorithms.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from marl_arena.config import CONFIG
from marl_arena.controllers.base import BaseTeamController, ControllerContext, obstacle_rays
from marl_arena.models import AgentSnapshot, StepDecision
from marl_arena.rl.actions import (
    NUM_ACTIONS,
    action_to_decision,
    global_obs_dim,
    local_obs_dim,
)
from marl_arena.systems.simulation import ArenaSimulation

# ---------------------------------------------------------------------------
# Space definitions (Gymnasium compatible, zero external dependency fallback)
# ---------------------------------------------------------------------------

try:
    from gymnasium.spaces import Box as _GymBox, Discrete as _GymDiscrete  # type: ignore
except ImportError:
    try:
        from gym.spaces import Box as _GymBox, Discrete as _GymDiscrete  # type: ignore
    except ImportError:
        _GymBox = None
        _GymDiscrete = None


class Discrete:
    """Discrete action space [0, n - 1]."""

    def __init__(self, n: int, start: int = 0, seed: Optional[int] = None) -> None:
        if n <= 0:
            raise ValueError(f"Discrete space size must be positive, got {n}")
        self.n = int(n)
        self.start = int(start)
        self.shape: Tuple[int, ...] = ()
        self.dtype = np.int64
        self._rng = np.random.default_rng(seed)

    def seed(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)

    def sample(self, mask: Optional[np.ndarray] = None) -> int:
        if mask is not None:
            probabilities = mask.astype(np.float64) / mask.sum()
            return int(self.start + self._rng.choice(self.n, p=probabilities))
        return int(self.start + self._rng.integers(0, self.n))

    def contains(self, x: Any) -> bool:
        if isinstance(x, (int, np.integer)):
            return self.start <= x < self.start + self.n
        return False

    def __repr__(self) -> str:
        return f"Discrete({self.n})"

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Discrete) and self.n == other.n and self.start == other.start


class Box:
    """Continuous observation / state space bounded by [low, high]."""

    def __init__(
        self,
        low: Union[float, np.ndarray],
        high: Union[float, np.ndarray],
        shape: Optional[Tuple[int, ...]] = None,
        dtype: type = np.float32,
        seed: Optional[int] = None,
    ) -> None:
        self.dtype = np.dtype(dtype)
        if shape is None:
            if isinstance(low, np.ndarray):
                shape = low.shape
            elif isinstance(high, np.ndarray):
                shape = high.shape
            else:
                raise ValueError("shape must be provided if low and high are scalar")
        self.shape = tuple(shape)
        self.low = np.full(self.shape, low, dtype=self.dtype) if np.isscalar(low) else np.asarray(low, dtype=self.dtype)
        self.high = np.full(self.shape, high, dtype=self.dtype) if np.isscalar(high) else np.asarray(high, dtype=self.dtype)
        self._rng = np.random.default_rng(seed)

    def seed(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed)

    def sample(self, mask: Optional[np.ndarray] = None) -> np.ndarray:
        # For unbounded spaces (-inf to inf), sample from standard normal
        unbounded = np.isinf(self.low) | np.isinf(self.high)
        sample = np.zeros(self.shape, dtype=self.dtype)
        if np.any(unbounded):
            sample[unbounded] = self._rng.standard_normal(size=np.count_nonzero(unbounded)).astype(self.dtype)
        bounded = ~unbounded
        if np.any(bounded):
            sample[bounded] = self._rng.uniform(
                low=self.low[bounded], high=self.high[bounded], size=np.count_nonzero(bounded)
            ).astype(self.dtype)
        return sample

    def contains(self, x: Any) -> bool:
        arr = np.asarray(x, dtype=self.dtype)
        if arr.shape != self.shape:
            return False
        return bool(np.all(arr >= self.low) and np.all(arr <= self.high))

    def __repr__(self) -> str:
        return f"Box(low={self.low.min()}, high={self.high.max()}, shape={self.shape}, dtype={self.dtype})"

    def __eq__(self, other: Any) -> bool:
        return (
            isinstance(other, Box)
            and self.shape == other.shape
            and self.dtype == other.dtype
            and np.allclose(self.low, other.low)
            and np.allclose(self.high, other.high)
        )


# If Gymnasium is installed and user wants native gym spaces, we aliased them.
# The custom Box and Discrete above match Gymnasium API 1:1.

try:
    from pettingzoo import ParallelEnv as _PettingZooParallelEnv  # type: ignore
except ImportError:
    class _PettingZooParallelEnv:  # type: ignore
        """Fallback ParallelEnv interface when PettingZoo is not installed."""
        pass


class ArenaParallelEnv(_PettingZooParallelEnv):
    """PettingZoo-compliant Parallel Environment for the 3v3v3 Marl Arena.

    Agents: 9 agents named '1-1', '1-2', '1-3', '2-1', '2-2', '2-3', '3-1', '3-2', '3-3'.
    Action space: Discrete(8) for each agent (4 waypoints x 2 shoot triggers).
    Observation space: Box(local_obs_dim) for each agent.
    State space: Box(global_obs_dim) representing the full game state.
    """

    metadata = {
        "render_modes": ["rgb_array", "human"],
        "name": "marl_arena_parallel_v1",
        "is_parallel": True,
    }

    def __init__(
        self,
        seed: int = 0,
        dt: float = 0.05,
        domain_randomization: bool = False,
        ray_count: Optional[int] = None,
        paradigm_rotation: int = 0,
        load_checkpoints: bool = False,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.dt = dt
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unknown render mode {render_mode}")
        self._figure = None
        self.render_mode = render_mode
        self.ray_count = CONFIG.obs_obstacle_rays if ray_count is None else ray_count
        self.sim = ArenaSimulation(
            seed=seed,
            domain_randomization=domain_randomization,
            load_checkpoints=load_checkpoints,
            paradigm_rotation=paradigm_rotation,
        )
        self.possible_agents = [agent.agent_id for agent in self.sim.agents]
        self.agents = list(self.possible_agents)

        self.obs_dim = local_obs_dim(self.ray_count)
        self.state_dim = global_obs_dim(self.ray_count)

        self._action_spaces: Dict[str, Discrete] = {
            agent: (_GymDiscrete or Discrete)(NUM_ACTIONS) for agent in self.possible_agents
        }
        self._observation_spaces: Dict[str, Box] = {
            agent: (_GymBox or Box)(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
            for agent in self.possible_agents
        }
        self.state_space = (_GymBox or Box)(low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32)

        # Map agent ID to its SimAgent and controller
        self._agent_team_map = {agent.agent_id: agent.team_name for agent in self.sim.agents}

    def observation_space(self, agent: str) -> Box:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> Discrete:
        return self._action_spaces[agent]

    def _get_ray_features(self, scale: float) -> Dict[str, np.ndarray]:
        if not self.ray_count:
            return {}
        boxes = self.sim._obstacle_boxes()
        live = [agent for agent in self.sim.agents if agent.alive]
        if not live:
            return {agent.agent_id: np.zeros(self.ray_count, dtype=np.float32) for agent in self.sim.agents}
        ray_rows = obstacle_rays(
            np.array([[agent.position[0], agent.position[2]] for agent in live], dtype=float),
            np.array([agent.heading_deg for agent in live], dtype=float),
            boxes,
            scale,
            self.ray_count,
        )
        result = {agent.agent_id: row.astype(np.float32) for agent, row in zip(live, ray_rows, strict=True)}
        for agent in self.sim.agents:
            if agent.agent_id not in result:
                result[agent.agent_id] = np.zeros(self.ray_count, dtype=np.float32)
        return result

    def state(self) -> np.ndarray:
        """Returns the centralized global state vector of shape (global_obs_dim,)."""
        scale = self.sim.match_variant.arena_size * 0.5
        rays_by_id = self._get_ray_features(scale)
        controller = next(iter(self.sim.controllers.values()))
        snapshots = self.sim.build_snapshots()
        global_features = controller.build_global_features(snapshots, scale, rays_by_id, self.ray_count)
        return np.asarray(global_features, dtype=np.float32)

    def _build_agent_observation(
        self,
        agent_id: str,
        snapshots: List[AgentSnapshot],
        scale: float,
        rays_by_id: Dict[str, np.ndarray],
    ) -> np.ndarray:
        target_snapshot = next((s for s in snapshots if s.agent_id == agent_id), None)
        if target_snapshot is None or not target_snapshot.alive:
            return np.zeros(self.obs_dim, dtype=np.float32)

        team_name = target_snapshot.team_name
        controller = self.sim.controllers.get(team_name)
        if controller is None:
            controller = next(iter(self.sim.controllers.values()))

        local_features = controller.build_local_features(target_snapshot, snapshots, scale)
        if self.ray_count > 0:
            ray_feat = rays_by_id.get(agent_id, np.zeros(self.ray_count, dtype=float))
            local_features = np.concatenate((local_features, ray_feat))
        return np.asarray(local_features, dtype=np.float32)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
        if seed is not None:
            self.sim.match_index = 0
            self.sim.seed = seed
            self.sim.rng = random.Random(seed)
        self.sim.reset_match()
        self.agents = [agent.agent_id for agent in self.sim.agents if agent.alive]

        scale = self.sim.match_variant.arena_size * 0.5
        rays_by_id = self._get_ray_features(scale)
        snapshots = self.sim.build_snapshots()

        observations: Dict[str, np.ndarray] = {}
        infos: Dict[str, Dict[str, Any]] = {}
        for agent in self.sim.agents:
            if agent.alive:
                observations[agent.agent_id] = self._build_agent_observation(
                    agent.agent_id, snapshots, scale, rays_by_id
                )
                infos[agent.agent_id] = {
                    "team": agent.team_name,
                    "alive": agent.alive,
                    "kills": agent.kills,
                    "hits": agent.hits,
                }
        return observations, infos

    def step(
        self,
        actions: Dict[str, int],
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict[str, Any]],
    ]:
        snapshots, context = self.sim.begin_step(self.dt)
        snapshot_map = {s.agent_id: s for s in snapshots}

        # Build decisions dictionary for all agents
        decisions: Dict[str, StepDecision] = {}
        for agent in self.sim.agents:
            if not agent.alive:
                continue
            snapshot = snapshot_map.get(agent.agent_id)
            if snapshot is None or not snapshot.alive:
                continue

            team_name = agent.team_name
            controller = self.sim.controllers.get(team_name)
            if controller is None:
                controller = next(iter(self.sim.controllers.values()))

            if agent.agent_id in actions:
                action_idx = int(actions[agent.agent_id])
                decisions[agent.agent_id] = action_to_decision(
                    controller, snapshot, snapshots, action_idx, context.shoot_range
                )
            else:
                decisions[agent.agent_id] = controller.decide(snapshot, snapshots, context)

        # Advance physics and projectiles
        match_finished = self.sim.finish_step(self.dt, snapshots, decisions)

        scale = self.sim.match_variant.arena_size * 0.5
        rays_by_id = self._get_ray_features(scale)
        next_snapshots = self.sim.build_snapshots()

        observations: Dict[str, np.ndarray] = {}
        rewards: Dict[str, float] = {}
        terminations: Dict[str, bool] = {}
        truncations: Dict[str, bool] = {}
        infos: Dict[str, Dict[str, Any]] = {}

        # Fill outputs for each agent active in this step
        for agent in self.sim.agents:
            agent_id = agent.agent_id
            was_active = agent_id in actions or agent_id in self.agents
            if not was_active:
                continue

            is_terminated = not agent.alive
            is_truncated = match_finished and agent.alive

            terminations[agent_id] = is_terminated
            truncations[agent_id] = is_truncated
            rewards[agent_id] = float(self.sim.last_rewards.get(agent_id, 0.0))
            observations[agent_id] = self._build_agent_observation(
                agent_id, next_snapshots, scale, rays_by_id
            )
            infos[agent_id] = {
                "team": agent.team_name,
                "alive": agent.alive,
                "kills": agent.kills,
                "hits": agent.hits,
                "misses": agent.misses,
                "survival_time": agent.survival_time,
            }

        # Update active agents list: only keep agents that are not terminated and not truncated
        self.agents = [
            agent_id
            for agent_id in self.agents
            if not (terminations.get(agent_id, False) or truncations.get(agent_id, False))
        ]

        return observations, rewards, terminations, truncations, infos

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode is None:
            return None
        from PIL import Image, ImageDraw

        size = 512
        scale = (size - 24) / self.sim.match_variant.arena_size
        image = Image.new("RGB", (size, size), "#0e1725")
        draw = ImageDraw.Draw(image)
        for i in range(13):
            offset = 12 + i * (size - 24) / 12
            draw.line((12, offset, size - 12, offset), fill="#203044")
            draw.line((offset, 12, offset, size - 12), fill="#203044")
        draw.rectangle((12, 12, size - 12, size - 12), outline="#8196aa", width=2)

        def point(position):
            return size / 2 + position[0] * scale, size / 2 - position[2] * scale

        for box in self.sim.obstacles:
            x, y = point(box.position)
            w, h = box.size[0] * scale / 2, box.size[2] * scale / 2
            draw.rectangle((x-w, y-h, x+w, y+h), fill="#46576b", outline="#a2b5c5")
        for agent in self.sim.agents:
            if not agent.alive:
                continue
            x, y = point(agent.position)
            angle = math.radians(agent.heading_deg)
            color = tuple(round(255 * c) for c in agent.color_rgb)
            draw.line((x, y, x+13*math.sin(angle), y-13*math.cos(angle)), fill=color, width=3)
            draw.ellipse((x-6, y-6, x+6, y+6), fill=color, outline="white")
        for shot in self.sim.projectiles:
            x, y = point(shot.position)
            draw.ellipse((x-2, y-2, x+2, y+2), fill="#ffe69a")
        frame = np.asarray(image)
        if self.render_mode == "rgb_array":
            return frame
        import matplotlib.pyplot as plt
        if self._figure is None:
            self._figure, ax = plt.subplots(figsize=(6, 6))
            ax.axis("off")
            self._artist = ax.imshow(frame)
            plt.show(block=False)
        self._artist.set_data(frame)
        self._figure.canvas.draw_idle()
        self._figure.canvas.flush_events()
        return None

    def close(self) -> None:
        if self._figure is not None:
            import matplotlib.pyplot as plt
            plt.close(self._figure)
            self._figure = None
        self.sim.projectiles.clear()
        self.agents.clear()


def arena_parallel_env(**kwargs: Any) -> ArenaParallelEnv:
    """Factory creating an ArenaParallelEnv instance."""
    return ArenaParallelEnv(**kwargs)
