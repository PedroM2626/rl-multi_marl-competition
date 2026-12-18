"""The value-factorised arms as paradigms of the study (docs/08 § 8.16, docs/11 A-58 and A-59).

QMIX and VDN were controllers of their own with a smoke test; these tests are what lets them be trained, saved,
reloaded, parameter-matched and selected by PARADIGM_CYCLE like the PPO arms.
"""

from __future__ import annotations

import dataclasses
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

from marl_arena.controllers import rl_controller
from marl_arena.controllers.qmix_controller import QMixTeamController
from marl_arena.rl.qmix import (
    QMixTrainer,
    _td_update_step,
    init_qmix_mixer_params,
    qmix_mixer_forward,
    trainable_parameter_count,
)


def test_the_qmix_mixer_treats_a_dead_agent_as_the_vdn_mixer_does() -> None:
    """The VDN loss masked dead agents and the QMIX loss did not, so a dead agent's Q-value still shaped Q_tot
    under QMIX only. With the mask the output cannot depend on it, and equals the zeroed-Q forward."""
    params = init_qmix_mixer_params(jax.random.PRNGKey(0), n_agents=3, state_dim=45)
    state = jax.random.normal(jax.random.PRNGKey(1), (2, 45))
    alive = jnp.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    base = jnp.array([[1.0, -2.0, 3.0], [0.5, 4.0, -1.0]])
    masked = qmix_mixer_forward(params, base, state, alive)
    np.testing.assert_allclose(np.asarray(masked), np.asarray(qmix_mixer_forward(params, base * alive, state)),
                               rtol=1e-6)
    # Rewrite only the dead slots: slot 2 of row 0, slots 1 and 2 of row 1.
    moved = base.at[0, 2].set(99.0).at[1, 1].set(-77.0).at[1, 2].set(55.0)
    np.testing.assert_allclose(np.asarray(qmix_mixer_forward(params, moved, state, alive)), np.asarray(masked),
                               rtol=1e-6)
    assert not np.allclose(np.asarray(qmix_mixer_forward(params, base, state)), np.asarray(masked))


@pytest.mark.parametrize("mixer_type", ["qmix", "vdn"])
def test_the_td_loss_ignores_the_observation_of_a_masked_agent(mixer_type: str) -> None:
    """The loss is the same whatever a dead agent's observation holds, for both mixers."""
    trainer = QMixTrainer(n_agents=3, obs_dim=9, state_dim=45, action_dim=8, hidden_dim=16,
                          mixer_type=mixer_type, seed=3)
    rng = np.random.default_rng(0)
    batch = {
        "obs": rng.normal(size=(6, 3, 9)).astype(np.float32),
        "actions": rng.integers(0, 8, size=(6, 3)),
        "rewards": rng.normal(size=(6,)).astype(np.float32),
        "next_obs": rng.normal(size=(6, 3, 9)).astype(np.float32),
        "states": rng.normal(size=(6, 45)).astype(np.float32),
        "next_states": rng.normal(size=(6, 45)).astype(np.float32),
        "dones": np.zeros((6,), dtype=np.float32),
        "masks": np.array([[1, 1, 0]] * 6, dtype=np.float32),
    }
    other = {key: value.copy() for key, value in batch.items()}
    other["obs"][:, 2] = 50.0
    other["next_obs"][:, 2] = -50.0

    def loss(data: dict) -> float:
        out = _td_update_step(trainer.online_params, trainer.target_params, trainer.opt_state,
                              {k: jnp.asarray(v) for k, v in data.items()}, mixer_type=mixer_type)
        return float(out[2])

    assert loss(batch) == pytest.approx(loss(other), rel=1e-6)


@pytest.mark.parametrize("mixer_type", ["qmix", "vdn"])
def test_the_trainable_parameter_count_is_the_networks_own_leaf_count(mixer_type: str) -> None:
    trainer = QMixTrainer(n_agents=3, obs_dim=9, state_dim=45, action_dim=8, hidden_dim=40,
                          mixer_type=mixer_type, seed=1)
    leaves = sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(trainer.online_params))
    assert trainable_parameter_count(mixer_type, 9, 45, 40) == leaves
    with pytest.raises(ValueError, match="Unknown mixer_type"):
        trainable_parameter_count("sum", 9, 45, 40)


def _leaves(params) -> list[np.ndarray]:
    return [np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(params)]


@pytest.mark.parametrize("mixer_type", ["qmix", "vdn"])
def test_a_loaded_controller_has_the_saved_weights(tmp_path: Path, mixer_type: str) -> None:
    """A-59: `load` restored only epsilon and the step counter, so a QMIX/VDN checkpoint could not be evaluated."""
    name = mixer_type.upper()
    saved = QMixTeamController("Team 2", paradigm=name, mixer_type=mixer_type, rng_seed=1, hidden_dim=24)
    fresh = QMixTeamController("Team 2", paradigm=name, mixer_type=mixer_type, rng_seed=2, hidden_dim=24)
    assert any(not np.array_equal(a, b)
               for a, b in zip(_leaves(saved.trainer.online_params), _leaves(fresh.trainer.online_params)))
    saved.save(tmp_path)
    fresh.load(tmp_path)
    for a, b in zip(_leaves(saved.trainer.online_params), _leaves(fresh.trainer.online_params), strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(_leaves(fresh.trainer.online_params), _leaves(fresh.trainer.target_params), strict=True):
        np.testing.assert_array_equal(a, b)
    obs = np.random.default_rng(0).normal(size=(3, 9)).astype(np.float32)
    np.testing.assert_array_equal(fresh.trainer.select_actions(obs), saved.trainer.select_actions(obs))


def test_loading_a_checkpoint_at_the_wrong_width_names_the_mismatch(tmp_path: Path) -> None:
    QMixTeamController("Team 1", paradigm="VDN", mixer_type="vdn", rng_seed=1, hidden_dim=24).save(tmp_path)
    narrow = QMixTeamController("Team 1", paradigm="VDN", mixer_type="vdn", rng_seed=1, hidden_dim=16)
    with pytest.raises(ValueError, match="does not match this controller"):
        narrow.load(tmp_path)


def test_build_controllers_makes_factorised_teams_when_the_cycle_names_them(monkeypatch) -> None:
    """PARADIGM_CYCLE=QMIX,VDN,CTDE puts an off-policy team where the study puts a PPO one, at the cycle's rotation."""
    cycle = ("QMIX", "VDN", "CTDE")
    monkeypatch.setattr(rl_controller, "paradigm_assignment",
                        lambda rotation: {f"Team {i + 1}": cycle[(i + rotation) % 3] for i in range(3)})
    for rotation in range(3):
        teams = rl_controller.build_controllers(5, load_checkpoints=False, paradigm_rotation=rotation)
        assert {name: ctrl.paradigm for name, ctrl in teams.items()} == {
            f"Team {i + 1}": cycle[(i + rotation) % 3] for i in range(3)}
        for ctrl in teams.values():
            assert isinstance(ctrl, QMixTeamController) == (ctrl.paradigm in ("QMIX", "VDN"))
            assert ctrl.hidden_dim == 128


def test_a_param_target_matches_the_factorised_arms_to_a_ppo_arm(monkeypatch) -> None:
    target = rl_controller.parameter_count("CTDE", 128)
    monkeypatch.setattr(rl_controller, "CONFIG", dataclasses.replace(rl_controller.CONFIG, rl_param_target=target))
    monkeypatch.setattr(rl_controller, "paradigm_assignment",
                        lambda rotation: {"Team 1": "QMIX", "Team 2": "VDN", "Team 3": "CTDE"})
    teams = rl_controller.build_controllers(5, load_checkpoints=False, paradigm_rotation=0)
    for ctrl in teams.values():
        count = rl_controller.parameter_count(ctrl.paradigm, ctrl.hidden_dim)
        assert abs(count - target) / target < 0.01, (ctrl.paradigm, ctrl.hidden_dim, count, target)
    assert teams["Team 3"].hidden_dim == 128
    # QMIX's mixer already holds 25,505 of the total, so its agent network is the narrower of the two.
    assert teams["Team 1"].hidden_dim < teams["Team 2"].hidden_dim


@pytest.mark.parametrize("mixer_type", ["qmix", "vdn"])
def test_td_target_uses_next_masks_not_current_masks(mixer_type: str) -> None:
    """When an agent is alive at t (`masks=1`) and dies at t+1 (`next_masks=0`), its `next_obs` must not enter Q_tot^-."""
    trainer = QMixTrainer(n_agents=3, obs_dim=9, state_dim=45, action_dim=8, hidden_dim=16,
                          mixer_type=mixer_type, seed=11)
    rng = np.random.default_rng(7)
    batch = {
        "obs": rng.normal(size=(6, 3, 9)).astype(np.float32),
        "actions": rng.integers(0, 8, size=(6, 3)),
        "rewards": rng.normal(size=(6,)).astype(np.float32),
        "next_obs": rng.normal(size=(6, 3, 9)).astype(np.float32),
        "states": rng.normal(size=(6, 45)).astype(np.float32),
        "next_states": rng.normal(size=(6, 45)).astype(np.float32),
        "dones": np.zeros((6,), dtype=np.float32),
        "masks": np.ones((6, 3), dtype=np.float32),
        "next_masks": np.array([[1, 1, 0]] * 6, dtype=np.float32),
    }
    perturbed = {key: value.copy() for key, value in batch.items()}
    perturbed["next_obs"][:, 2] = 123.0

    def loss(data: dict) -> float:
        out = _td_update_step(trainer.online_params, trainer.target_params, trainer.opt_state,
                              {k: jnp.asarray(v) for k, v in data.items()}, mixer_type=mixer_type)
        return float(out[2])

    assert loss(batch) == pytest.approx(loss(perturbed), rel=1e-6)


def test_finish_episode_truncation_bootstraps_while_elimination_is_terminal() -> None:
    """Timeout truncation flushes `done=False` (bootstrap); full team elimination flushes `done=True` with zero next_mask."""
    from marl_arena.models import TransitionRecord

    ctrl = QMixTeamController("Team 1", paradigm="QMIX", mixer_type="qmix", rng_seed=5, batch_size=64, train_every=100)
    step_a = {
        "obs": np.ones((3, 9), dtype=np.float32),
        "actions": np.array([0, 1, 2], dtype=np.int64),
        "state": np.ones(45, dtype=np.float32),
        "mask": np.array([1.0, 1.0, 1.0], dtype=np.float32),
    }
    ctrl._pending_step = step_a
    ctrl.update([
        TransitionRecord(agent_id="1-1", team_name="Team 1", reward=0.1, done=False),
        TransitionRecord(agent_id="1-2", team_name="Team 1", reward=0.1, done=False),
        TransitionRecord(agent_id="1-3", team_name="Team 1", reward=0.1, done=False),
    ])
    # Match ends by timeout with survivors -> truncation (`done=False`), not terminal.
    final_obs = step_a["obs"] * 2
    final_obs[2] = 0
    ctrl.finish_episode((final_obs, step_a["state"] * 2, np.array([1., 1., 0.])))
    assert len(ctrl.buffer) == 1
    assert ctrl.buffer.dones[0] == 0.0
    np.testing.assert_array_equal(ctrl.buffer.next_masks[0], np.array([1.0, 1.0, 0.0], dtype=np.float32))
    assert ctrl._pending_step is None

    # Full elimination -> terminal (`done=True`) with zeroed next_mask.
    ctrl._pending_step = step_a
    ctrl.update([
        TransitionRecord(agent_id="1-1", team_name="Team 1", reward=-1.0, done=True),
        TransitionRecord(agent_id="1-2", team_name="Team 1", reward=-1.0, done=True),
        TransitionRecord(agent_id="1-3", team_name="Team 1", reward=-1.0, done=True),
    ])
    assert len(ctrl.buffer) == 2
    assert ctrl.buffer.dones[1] == 1.0
    np.testing.assert_array_equal(ctrl.buffer.next_masks[1], np.zeros(3, dtype=np.float32))
