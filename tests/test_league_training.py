"""Unit tests for League Training, Elo Rating, and Fictitious Self-Play."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pytest

from marl_arena.rl.league import (
    EloRatingSystem,
    LeagueManager,
    LeaguePolicy,
    OpponentPool,
    PayoffMatrix,
)


def test_opponent_pool_backwards_compatibility() -> None:
    class DummyActor:
        def __init__(self, val: int) -> None:
            self.params = {"w": val}

    class DummyController:
        def __init__(self, val: int) -> None:
            self.actor = DummyActor(val)
            self.training_enabled = True
            self.frozen = False

    controllers = {
        "Team 1": DummyController(1),
        "Team 2": DummyController(2),
        "Team 3": DummyController(3),
    }

    pool = OpponentPool(controllers, seed=42, prob=1.0, every=1, size=5)
    assert pool.active is None

    # Take snapshot
    pool.maybe_snapshot(0)
    assert len(pool.snapshots["Team 1"]) == 1

    # Mutate current controller weights
    controllers["Team 1"].actor.params = {"w": 99}

    # Begin match freezes one team to past snapshot
    frozen_team = pool.begin_match()
    assert frozen_team is not None
    assert controllers[frozen_team].frozen is True

    # End match restores online weights
    pool.end_match()
    assert pool.active is None
    assert controllers[frozen_team].frozen is False


def test_elo_rating_pairwise() -> None:
    elo = EloRatingSystem(initial_rating=1200.0, k_factor=32.0)

    # Equal rating produces 0.5 expected score
    assert elo.expected_score(1200.0, 1200.0) == 0.5
    assert elo.expected_score(1400.0, 1000.0) > 0.9
    assert elo.expected_score(1000.0, 1400.0) < 0.1

    ratings = {"A": 1200.0, "B": 1200.0}
    # A wins (score 1.0), B loses (score 0.0)
    updated = elo.update_ratings(ratings, {"A": 1.0, "B": 0.0}, is_ranks=False)
    assert updated["A"] == 1200.0 + 16.0
    assert updated["B"] == 1200.0 - 16.0
    # Zero-sum total rating conservation
    assert updated["A"] + updated["B"] == ratings["A"] + ratings["B"]


def test_elo_multi_team_ranks() -> None:
    elo = EloRatingSystem(initial_rating=1200.0, k_factor=32.0)
    ratings = {"Team 1": 1200.0, "Team 2": 1200.0, "Team 3": 1200.0}

    # 1st: Team 1, 2nd: Team 2, 3rd: Team 3
    ranks = {"Team 1": 1, "Team 2": 2, "Team 3": 3}
    updated = elo.update_ratings(ratings, ranks, is_ranks=True)

    assert updated["Team 1"] > 1200.0
    assert updated["Team 2"] == 1200.0  # Middle team has actual 0.5 == expected 0.5
    assert updated["Team 3"] < 1200.0
    np.testing.assert_allclose(sum(updated.values()), sum(ratings.values()), atol=1e-6)


def test_league_policy_dataclass() -> None:
    pol = LeaguePolicy(
        policy_id="agent_v1",
        role="main_agent",
        team_name="Team 1",
        params={"w": 1.0},
    )
    assert pol.win_rate == 0.0
    pol.matches_played = 10
    pol.wins = 7
    assert pol.win_rate == 0.7

    with pytest.raises(ValueError, match="Invalid role"):
        LeaguePolicy("bad", "invalid_role", "Team 1", {})


def test_payoff_matrix_and_nash() -> None:
    matrix = PayoffMatrix()

    # Rock-Paper-Scissors cyclic dynamics
    # A beats B, B beats C, C beats A
    matrix.update("A", "B", 1.0, 0.0)
    matrix.update("B", "C", 1.0, 0.0)
    matrix.update("C", "A", 1.0, 0.0)

    assert matrix.get_payoff("A", "B") == 1.0
    assert matrix.get_payoff("B", "A") == 0.0
    assert matrix.get_payoff("A", "C") == 0.0

    # Symmetric Nash equilibrium for Rock-Paper-Scissors should be uniform (1/3 each)
    nash = matrix.nash_equilibrium(["A", "B", "C"], iterations=2000)
    assert len(nash) == 3
    for p in ["A", "B", "C"]:
        assert abs(nash[p] - 1.0 / 3.0) < 0.05, f"Nash not uniform: {nash}"


def test_pfsp_sampling_weights() -> None:
    matrix = PayoffMatrix()
    # Focal agent 'F' struggles against 'Hard' (0% win rate), easily beats 'Easy' (100% win rate)
    matrix.update("F", "Hard", 0.0, 1.0)
    matrix.update("F", "Easy", 1.0, 0.0)

    weights = matrix.pfsp_weights("F", ["Hard", "Easy"])
    # PFSP should assign significantly higher weight to 'Hard'
    assert weights["Hard"] > weights["Easy"]
    assert weights["Hard"] > 0.8
    np.testing.assert_allclose(sum(weights.values()), 1.0, atol=1e-6)


def test_league_manager_lifecycle() -> None:
    manager = LeagueManager(seed=123)

    p1 = LeaguePolicy("main_1", "main_agent", "Team 1", {"w": 1})
    p2 = LeaguePolicy("main_2", "main_agent", "Team 2", {"w": 2})
    p3 = LeaguePolicy("exploiter_1", "main_exploiter", "Team 3", {"w": 3})
    p4 = LeaguePolicy("anchor_1", "historical_anchor", "Team 1", {"w": 4})

    for p in [p1, p2, p3, p4]:
        manager.add_policy(p)

    assert len(manager.policies) == 4
    assert len(manager.policies_by_role("main_agent")) == 2

    # Opponent sampling
    opponents = manager.sample_opponents("main_1", n_opponents=2)
    assert len(opponents) == 2
    assert all(o.policy_id != "main_1" for o in opponents)

    # Match execution and record result
    participants = ["main_1", "main_2", "exploiter_1"]
    ranks = [1, 2, 3]  # main_1 won
    manager.record_match_result(participants, ranks)

    assert p1.matches_played == 1
    assert p1.wins == 1
    assert p1.elo > 1200.0
    assert p3.elo < 1200.0

    # Checkpoint policy
    checkpoint = manager.checkpoint_policy("main_1", "main_1_ckpt1")
    assert checkpoint.role == "historical_anchor"
    assert checkpoint.elo == p1.elo
    assert "main_1_ckpt1" in manager.policies

    # Leaderboard
    board = manager.leaderboard()
    assert board[0].policy_id == "main_1"  # Winner is at top of leaderboard


def test_sample_opponents_with_small_role_subpool_never_crashes() -> None:
    """When a role sub-pool has fewer policies than n_opponents, sampling backfills instead of raising ValueError."""
    manager = LeagueManager(seed=7)
    manager.add_policy(LeaguePolicy("main_1", "main_agent", "Team 1", {"w": 1}))
    manager.add_policy(LeaguePolicy("main_2", "main_agent", "Team 2", {"w": 2}))
    # Only 1 main_exploiter and 1 league_exploiter (both < n_opponents=2)
    manager.add_policy(LeaguePolicy("me_1", "main_exploiter", "Team 3", {"w": 3}))
    manager.add_policy(LeaguePolicy("le_1", "league_exploiter", "Team 3", {"w": 4}))

    for _ in range(50):
        opps = manager.sample_opponents("main_1", n_opponents=2)
        assert len(opps) == 2
        assert len({o.policy_id for o in opps}) == 2
        assert all(o.policy_id != "main_1" for o in opps)


def test_checkpoint_policy_zeroes_counters_and_deepcopies_params() -> None:
    """A newly branched anchor/exploiter starts at 0 matches/wins and owns an independent copy of params."""
    manager = LeagueManager(seed=9)
    p1 = LeaguePolicy("main_1", "main_agent", "Team 1", {"w": np.array([1.0, 2.0])}, elo=1350.0, matches_played=20, wins=12)
    manager.add_policy(p1)

    ckpt = manager.checkpoint_policy("main_1", "anchor_1", role="historical_anchor")
    assert ckpt.matches_played == 0
    assert ckpt.wins == 0
    assert ckpt.elo == 1350.0
    assert ckpt.step_created == 20

    # Mutating parent params must not mutate the frozen anchor
    p1.params["w"][0] = 999.0
    assert ckpt.params["w"][0] == 1.0


def test_record_match_result_tie_for_first_awards_no_win() -> None:
    manager = LeagueManager(seed=11)
    for pid in ("a", "b", "c"):
        manager.add_policy(LeaguePolicy(pid, "main_agent", "Team 1", {}))

    manager.record_match_result(["a", "b", "c"], [1, 1, 3])
    assert manager.get_policy("a").matches_played == 1
    assert manager.get_policy("a").wins == 0
    assert manager.get_policy("b").wins == 0
    assert manager.get_policy("a").elo == pytest.approx(manager.get_policy("b").elo)
    assert manager.get_policy("a").elo > manager.get_policy("c").elo
