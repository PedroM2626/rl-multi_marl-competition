"""Unit tests for QMixTeamController and multi-controller arena integration."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pytest

from marl_arena.controllers.qmix_controller import QMixTeamController
from marl_arena.controllers.rl_controller import RLTeamController, resolve_device
from marl_arena.systems.simulation import ArenaSimulation


def test_qmix_controller_lifecycle(tmp_path: Path) -> None:
    ctrl = QMixTeamController(
        team_name="Team 1",
        paradigm="QMIX",
        mixer_type="qmix",
        batch_size=4,
        train_every=1,
    )
    assert ctrl.team_name == "Team 1"
    assert ctrl.paradigm == "QMIX"

    # Save and load checkpoint
    ctrl.step_counter = 42
    ctrl.epsilon = 0.5
    ctrl.save(tmp_path)
    assert (tmp_path / "team_1_qmix.npz").exists()

    new_ctrl = QMixTeamController(
        team_name="Team 1",
        paradigm="QMIX",
        mixer_type="qmix",
    )
    new_ctrl.load(tmp_path)
    assert new_ctrl.step_counter == 42
    assert new_ctrl.epsilon == 0.5


def test_arena_with_heterogeneous_controllers() -> None:
    """Run ArenaSimulation with Team 1 as QMIX, Team 2 as VDN, and Team 3 as PPO."""
    device = resolve_device()
    controllers = {
        "Team 1": QMixTeamController("Team 1", paradigm="QMIX", mixer_type="qmix", batch_size=4, train_every=1),
        "Team 2": QMixTeamController("Team 2", paradigm="VDN", mixer_type="vdn", batch_size=4, train_every=1),
        "Team 3": RLTeamController("Team 3", paradigm="CTDE", rng_seed=42, device=device, load_checkpoints=False),
    }

    sim = ArenaSimulation(seed=777, controllers=controllers, load_checkpoints=False)
    assert sim.controllers["Team 1"].paradigm == "QMIX"
    assert sim.controllers["Team 2"].paradigm == "VDN"
    assert sim.controllers["Team 3"].paradigm == "CTDE"

    # Step simulation for 15 steps
    dt = 0.05
    for _ in range(15):
        if sim._is_match_finished():
            break
        sim.step(dt)

    assert sim.step_index == 15
    # Both QMIX and VDN controllers should have accumulated transitions
    assert len(controllers["Team 1"].buffer) > 0
    assert len(controllers["Team 2"].buffer) > 0

    # Finish episode and collect stats
    sim.finish_match()
    stats_qmix = sim.last_ppo_stats["Team 1"]
    stats_vdn = sim.last_ppo_stats["Team 2"]
    for team in ("Team 1", "Team 2"):
        ctrl = controllers[team]
        expected = ctrl.build_global_features(sim.build_snapshots(), sim.match_variant.arena_size / 2, {}, 0)
        np.testing.assert_allclose(ctrl.buffer.next_states[14], expected, atol=1e-6)
    assert "loss" in stats_qmix
    assert "buffer_size" in stats_vdn
