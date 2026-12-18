"""Unit tests for PettingZoo ParallelEnv wrapper and Gymnasium-compatible spaces."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pytest

from marl_arena.env import ArenaParallelEnv, Box, Discrete, arena_parallel_env
from marl_arena.rl.actions import NUM_ACTIONS, global_obs_dim, local_obs_dim


def test_discrete_space() -> None:
    space = Discrete(8)
    assert space.n == 8
    assert space.shape == ()
    assert space.dtype == np.int64
    assert space.contains(0)
    assert space.contains(7)
    assert not space.contains(8)
    assert not space.contains(-1)
    assert not space.contains("0")

    sampled = [space.sample() for _ in range(50)]
    assert all(0 <= s < 8 for s in sampled)
    assert len(set(sampled)) > 1


def test_box_space() -> None:
    space = Box(low=-1.0, high=1.0, shape=(9,), dtype=np.float32)
    assert space.shape == (9,)
    assert space.dtype == np.float32
    assert space.contains(np.zeros(9, dtype=np.float32))
    assert not space.contains(np.full(9, 2.0, dtype=np.float32))
    assert not space.contains(np.zeros(8, dtype=np.float32))

    sample = space.sample()
    assert sample.shape == (9,)
    assert sample.dtype == np.float32
    assert np.all(sample >= -1.0) and np.all(sample <= 1.0)


def test_box_unbounded_space() -> None:
    space = Box(low=-np.inf, high=np.inf, shape=(45,), dtype=np.float32)
    sample = space.sample()
    assert sample.shape == (45,)
    assert sample.dtype == np.float32
    assert space.contains(sample)


def test_env_initialization() -> None:
    env = ArenaParallelEnv(seed=42, ray_count=0)
    assert len(env.possible_agents) == 9
    assert env.agents == env.possible_agents
    assert env.obs_dim == local_obs_dim(0)
    assert env.state_dim == global_obs_dim(0)

    for agent in env.possible_agents:
        obs_sp = env.observation_space(agent)
        act_sp = env.action_space(agent)
        assert obs_sp.shape == (env.obs_dim,)
        assert act_sp.n == NUM_ACTIONS

    state = env.state()
    assert state.shape == (env.state_dim,)
    assert state.dtype == np.float32
    assert env.state_space.contains(state)


def test_env_reset() -> None:
    env = arena_parallel_env(seed=123)
    obs, infos = env.reset(seed=123)
    assert len(obs) == 9
    assert len(infos) == 9
    for agent_id, agent_obs in obs.items():
        assert agent_obs.shape == (env.obs_dim,)
        assert agent_obs.dtype == np.float32
        assert env.observation_space(agent_id).contains(agent_obs)
        assert infos[agent_id]["alive"] is True


def test_env_step_full_actions() -> None:
    env = ArenaParallelEnv(seed=777)
    obs, infos = env.reset()

    actions = {agent: env.action_space(agent).sample() for agent in env.agents}
    next_obs, rewards, terminations, truncations, next_infos = env.step(actions)

    assert set(rewards.keys()) == set(actions.keys())
    assert set(terminations.keys()) == set(actions.keys())
    assert set(truncations.keys()) == set(actions.keys())
    assert set(next_infos.keys()) == set(actions.keys())

    for agent_id in actions:
        assert isinstance(rewards[agent_id], float)
        assert isinstance(terminations[agent_id], bool)
        assert isinstance(truncations[agent_id], bool)
        assert next_obs[agent_id].shape == (env.obs_dim,)


def test_env_partial_actions_fallback() -> None:
    """If actions are provided for only a subset of agents, the remaining act via controller."""
    env = ArenaParallelEnv(seed=999)
    env.reset()

    # Only control team 1
    actions = {"1-1": 0, "1-2": 2, "1-3": 4}
    next_obs, rewards, terminations, truncations, infos = env.step(actions)

    assert "1-1" in rewards
    assert "2-1" in rewards  # Team 2 still acted via controller


def test_env_with_obstacle_rays() -> None:
    env = ArenaParallelEnv(seed=42, ray_count=8)
    assert env.obs_dim == local_obs_dim(8)
    assert env.state_dim == global_obs_dim(8)

    obs, _ = env.reset()
    for agent_id, agent_obs in obs.items():
        assert agent_obs.shape == (local_obs_dim(8),)

    state = env.state()
    assert state.shape == (global_obs_dim(8),)


def test_env_multi_step_loop() -> None:
    env = ArenaParallelEnv(seed=101, render_mode="rgb_array")
    frame = env.render()
    assert frame.shape == (512, 512, 3) and frame.dtype == np.uint8
    assert np.ptp(frame) > 0
    obs, _ = env.reset()

    for step in range(15):
        if not env.agents:
            break
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
        for agent in env.agents:
            assert not terms[agent]
            assert not truncs[agent]
    assert not np.array_equal(frame, env.render())
    env.close()


def test_env_reset_with_seed_and_domain_randomization() -> None:
    """Resetting with an explicit seed under domain_randomization=True must preserve stdlib random.Random."""
    env = ArenaParallelEnv(seed=42, domain_randomization=True)
    obs, infos = env.reset(seed=123)
    assert len(obs) == 9
    assert len(infos) == 9
    for agent_id, agent_obs in obs.items():
        assert env.observation_space(agent_id).contains(agent_obs)
    env.close()
