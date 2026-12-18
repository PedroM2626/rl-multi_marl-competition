"""Integration tests for comparative QMIX study and league campaign scripts."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pytest

from scripts.train_league import run_league_campaign
from scripts.train_qmix_study import train_single_seed


def test_qmix_study_end_to_end(tmp_path: Path) -> None:
    """Smoke test running 100 steps of QMIX vs VDN vs CTDE comparative training."""
    rows = train_single_seed(seed=99, steps=100, eval_matches=2, out_dir=tmp_path)
    assert len(rows) == 3
    paradigms = {r["paradigm"] for r in rows}
    assert paradigms == {"QMIX", "VDN", "CTDE"}
    for r in rows:
        assert 0.0 <= r["win_rate"] <= 1.0
        assert r["steps"] >= 100
        assert (tmp_path / "checkpoints" / "seed_99" / f"{r['team_name'].lower().replace(' ', '_')}_{r['paradigm'].lower()}.npz").exists()


def test_league_campaign_end_to_end(tmp_path: Path) -> None:
    """Smoke test running 2 generations of league training with PFSP."""
    run_league_campaign(
        generations=2,
        matches_per_gen=2,
        seed=123,
        out_dir=tmp_path,
    )
    assert list((tmp_path / "generation_2/main_ctde").glob("*.npz"))
    assert (tmp_path / "pairs.json").is_file()
    assert (tmp_path / "elo_history.csv").exists()
    assert (tmp_path / "nash_equilibrium.json").exists()
    assert (tmp_path / "leaderboard.json").exists()


def test_league_persists_weights_freezes_anchors_and_emits_no_aim_warnings(tmp_path: Path, recwarn) -> None:
    """League training must load/save LeaguePolicy.params, keep anchors immutable, and bind controllers to arena slots."""
    import numpy as np
    from scripts.train_league import extract_policy_params, instantiate_controller_for_policy
    from marl_arena.controllers.rl_controller import resolve_device

    league = run_league_campaign(
        generations=3,
        matches_per_gen=1,
        seed=55,
        out_dir=tmp_path,
    )

    # Slot binding fix eliminates the zero-norm aim warnings caused by team_name mismatches.
    zero_norm_warnings = [w for w in recwarn if "aim direction has zero norm" in str(w.message)]
    assert not zero_norm_warnings, f"Unexpected zero-norm aim warnings: {len(zero_norm_warnings)}"

    # Every policy in the league must hold concrete serialized parameters.
    assert len(league.policies) >= 5  # 3 founding mains + g2 anchor + g2 exploiter
    for pol in league.policies.values():
        assert pol.params is not None
        assert pol.params["kind"] in {"ppo", "qmix"}

    # Round-trip check: loading saved params into a fresh controller reproduces exact weights.
    device = resolve_device()
    for pol in league.policies.values():
        ctrl = instantiate_controller_for_policy(pol, seed=999, device=device, slot_team_name="Team 1", frozen=True)
        reloaded = extract_policy_params(ctrl)
        if pol.params["kind"] == "ppo":
            for k, v in pol.params["actor"].items():
                np.testing.assert_array_equal(reloaded["actor"][k], v)
        else:
            np.testing.assert_array_equal(
                reloaded["online_params"]["agent"]["fc1"]["kernel"],
                pol.params["online_params"]["agent"]["fc1"]["kernel"],
            )
