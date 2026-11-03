"""Multi-agent environment interfaces for MARL Arena.

Includes standard PettingZoo ParallelEnv wrapper, Gymnasium-compatible spaces,
and vectorization utilities.
"""

from marl_arena.env.pettingzoo_env import (
    ArenaParallelEnv,
    Box,
    Discrete,
    arena_parallel_env,
)

__all__ = [
    "ArenaParallelEnv",
    "arena_parallel_env",
    "Box",
    "Discrete",
]
