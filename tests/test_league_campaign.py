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
    assert (tmp_path / "elo_history.csv").exists()
    assert (tmp_path / "nash_equilibrium.json").exists()
    assert (tmp_path / "leaderboard.json").exists()
