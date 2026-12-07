"""Structured League Training, Elo Rating, and Fictitious Self-Play.

Implements multi-agent population-based training and game-theoretic evaluation:
1. OpponentPool: Backwards-compatible past-self opponent sampler for concurrent training.
2. EloRatingSystem: Multi-team Elo rating tracking with Bradley-Terry expected scores.
3. LeaguePolicy: Policy metadata dataclass with role categorization (Main Agent,
   Main Exploiter, League Exploiter, Historical Anchor).
4. PayoffMatrix: Head-to-head empirical payoff matrix with Nash equilibrium solver
   via Fictitious Play and Prioritized Fictitious Self-Play (PFSP) sampling.
5. LeagueManager: Coordinator for role-based matchmaking and league evolution.
"""

from __future__ import annotations

from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


class OpponentPool:
    """Past-self opponents for the three concurrently training teams."""

    def __init__(self, controllers: dict[str, Any], seed: int, prob: float, every: int, size: int) -> None:
        if not 0.0 < prob <= 1.0:
            raise ValueError(f"RL_OPPONENT_POOL_PROB must be in (0, 1], got {prob}")
        self.controllers = controllers
        self.prob, self.every = prob, max(1, every)
        # A dedicated stream: the pool's draws never shift the arena's or the controllers' random streams.
        self.rng = np.random.default_rng(seed + 7919)
        self.snapshots: dict[str, deque] = {team: deque(maxlen=max(1, size)) for team in controllers}
        self.active: tuple[str, Any] | None = None
        self.frozen_matches = 0

    def maybe_snapshot(self, match_index: int) -> None:
        if match_index % self.every:
            return
        for team, controller in self.controllers.items():
            # JAX arrays are immutable and the PPO update rebinds `params`, so keeping the reference is a copy.
            self.snapshots[team].append(controller.actor.params)

    def begin_match(self) -> str | None:
        """Freeze one team to a past snapshot for this match, or none; returns the frozen team."""
        assert self.active is None, "begin_match called twice without end_match"
        if not all(controller.training_enabled for controller in self.controllers.values()):
            return None
        if self.rng.random() >= self.prob:
            return None
        candidates = [team for team, pool in self.snapshots.items() if pool]
        if not candidates:
            return None
        team = candidates[int(self.rng.integers(len(candidates)))]
        pool = self.snapshots[team]
        controller = self.controllers[team]
        self.active = (team, controller.actor.params)
        controller.actor.params = pool[int(self.rng.integers(len(pool)))]
        controller.frozen = True
        self.frozen_matches += 1
        return team

    def end_match(self) -> None:
        if self.active is None:
            return
        team, params = self.active
        controller = self.controllers[team]
        controller.actor.params = params
        controller.frozen = False
        self.active = None


# ---------------------------------------------------------------------------
# Elo Rating System
# ---------------------------------------------------------------------------

class EloRatingSystem:
    """Multi-participant Elo rating system with Bradley-Terry logistic model."""

    def __init__(self, initial_rating: float = 1200.0, k_factor: float = 32.0) -> None:
        self.initial_rating = float(initial_rating)
        self.k_factor = float(k_factor)

    @staticmethod
    def expected_score(rating_a: float, rating_b: float) -> float:
        """Pairwise expected score E_A = 1 / (1 + 10^((R_B - R_A) / 400))."""
        return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

    def multi_team_expected_scores(self, ratings: Dict[str, float]) -> Dict[str, float]:
        """Expected score of each participant against all other participants in the match."""
        keys = list(ratings.keys())
        n = len(keys)
        if n <= 1:
            return {k: 1.0 for k in keys}

        expected: Dict[str, float] = {}
        for i, team_i in enumerate(keys):
            pairwise_sum = 0.0
            for j, team_j in enumerate(keys):
                if i != j:
                    pairwise_sum += self.expected_score(ratings[team_i], ratings[team_j])
            expected[team_i] = pairwise_sum / (n - 1)
        return expected

    def update_ratings(
        self,
        current_ratings: Dict[str, float],
        ranks_or_scores: Dict[str, float],
        is_ranks: bool = False,
    ) -> Dict[str, float]:
        """Update ratings based on match results.

        Args:
            current_ratings: Dict mapping team_id to current float rating.
            ranks_or_scores: If is_ranks is True, lower is better (1st place = 1).
                             If is_ranks is False, actual fractional points in [0, 1].
            is_ranks: Whether ranks_or_scores represents ordinal ranks.

        Returns:
            Dict mapping team_id to updated float rating.
        """
        keys = list(current_ratings.keys())
        n = len(keys)
        if n <= 1:
            return dict(current_ratings)

        expected = self.multi_team_expected_scores(current_ratings)

        # Compute actual scores S_ij
        actual: Dict[str, float] = {}
        if is_ranks:
            for i, team_i in enumerate(keys):
                rank_i = ranks_or_scores[team_i]
                pairwise_actual = 0.0
                for j, team_j in enumerate(keys):
                    if i != j:
                        rank_j = ranks_or_scores[team_j]
                        if rank_i < rank_j:
                            pairwise_actual += 1.0
                        elif rank_i == rank_j:
                            pairwise_actual += 0.5
                actual[team_i] = pairwise_actual / (n - 1)
        else:
            actual = ranks_or_scores

        new_ratings: Dict[str, float] = {}
        for team_id in keys:
            r = current_ratings[team_id]
            s = actual[team_id]
            e = expected[team_id]
            new_ratings[team_id] = float(r + self.k_factor * (s - e))
        return new_ratings


# ---------------------------------------------------------------------------
# League Policy Dataclass
# ---------------------------------------------------------------------------

@dataclass
class LeaguePolicy:
    """Represents an agent policy entry within the structured league."""

    policy_id: str
    role: str  # 'main_agent', 'main_exploiter', 'league_exploiter', 'historical_anchor'
    team_name: str
    params: Any
    elo: float = 1200.0
    matches_played: int = 0
    wins: int = 0
    step_created: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    VALID_ROLES = {"main_agent", "main_exploiter", "league_exploiter", "historical_anchor"}

    def __post_init__(self) -> None:
        if self.role not in self.VALID_ROLES:
            raise ValueError(f"Invalid role '{self.role}'; must be one of {self.VALID_ROLES}")

    @property
    def win_rate(self) -> float:
        return self.wins / max(1, self.matches_played)


# ---------------------------------------------------------------------------
# Empirical Payoff Matrix and Game-Theoretic Solver
# ---------------------------------------------------------------------------

class PayoffMatrix:
    """Tracks empirical pairwise win rates and computes Nash mixed strategies."""

    def __init__(self) -> None:
        # Match statistics: (policy_a, policy_b) -> [wins_a, matches]
        self._matches: Dict[Tuple[str, str], List[float]] = defaultdict(lambda: [0.0, 0.0])
        self._policies: set[str] = set()

    def update(self, policy_a: str, policy_b: str, score_a: float, score_b: float) -> None:
        """Record outcome between policy_a and policy_b."""
        self._policies.add(policy_a)
        self._policies.add(policy_b)

        pair_ab = (policy_a, policy_b)
        pair_ba = (policy_b, policy_a)

        self._matches[pair_ab][0] += float(score_a)
        self._matches[pair_ab][1] += 1.0

        self._matches[pair_ba][0] += float(score_b)
        self._matches[pair_ba][1] += 1.0

    def get_payoff(self, policy_a: str, policy_b: str) -> float:
        """Returns empirical win rate of policy_a against policy_b (0.5 if unplayed)."""
        record = self._matches.get((policy_a, policy_b))
        if record is None or record[1] <= 0:
            return 0.5
        return record[0] / record[1]

    def to_matrix(self, policy_list: Optional[List[str]] = None) -> Tuple[np.ndarray, List[str]]:
        """Construct full 2D payoff matrix for the specified policies."""
        policies = sorted(self._policies) if policy_list is None else list(policy_list)
        n = len(policies)
        mat = np.full((n, n), 0.5, dtype=np.float64)
        for i, pa in enumerate(policies):
            for j, pb in enumerate(policies):
                if i == j:
                    mat[i, j] = 0.5
                else:
                    mat[i, j] = self.get_payoff(pa, pb)
        return mat, policies

    def nash_equilibrium(
        self,
        policy_list: Optional[List[str]] = None,
        iterations: int = 1000,
    ) -> Dict[str, float]:
        """Compute symmetric Nash equilibrium mixed strategy via Fictitious Play.

        Args:
            policy_list: Optional list of policies to include.
            iterations: Fictitious play iteration budget.

        Returns:
            Dict mapping policy_id to its equilibrium probability weight.
        """
        matrix, policies = self.to_matrix(policy_list)
        n = len(policies)
        if n == 0:
            return {}
        if n == 1:
            return {policies[0]: 1.0}

        # Zero-sum skew-symmetric payoff matrix: A[i, j] = M[i, j] - M[j, i]
        payoff_diff = matrix - matrix.T

        # Fictitious play counts
        counts_1 = np.ones(n, dtype=np.float64)
        counts_2 = np.ones(n, dtype=np.float64)

        for _ in range(iterations):
            strategy_2 = counts_2 / counts_2.sum()
            strategy_1 = counts_1 / counts_1.sum()

            # Best response of player 1: maximize expected payoff against strategy_2
            br_1 = int(np.argmax(payoff_diff @ strategy_2))
            # Best response of player 2: minimize player 1's payoff against strategy_1
            br_2 = int(np.argmin(strategy_1 @ payoff_diff))

            counts_1[br_1] += 1.0
            counts_2[br_2] += 1.0

        # Average strategy between the two fictitious players
        eq_strategy = (counts_1 / counts_1.sum() + counts_2 / counts_2.sum()) * 0.5
        return {p: float(weight) for p, weight in zip(policies, eq_strategy)}

    def pfsp_weights(
        self,
        focal_policy_id: str,
        candidates: List[str],
        weighting: str = "linear",
        p: float = 1.0,
        temperature: float = 0.2,
    ) -> Dict[str, float]:
        """Compute Prioritized Fictitious Self-Play (PFSP) sampling weights.

        Higher probability is assigned to opponents that the focal agent struggles against:
        focal_loss = 1.0 - Payoff(focal, opponent).
        """
        if not candidates:
            return {}

        losses = np.array([1.0 - self.get_payoff(focal_policy_id, opp) for opp in candidates], dtype=np.float64)

        if weighting == "softmax":
            logits = losses / max(1e-6, temperature)
            logits -= np.max(logits)
            weights = np.exp(logits)
        else:  # linear power weighting (Vinyals et al. 2019)
            clipped_losses = np.clip(losses, 0.05, 1.0)
            weights = clipped_losses ** p

        total = weights.sum()
        if total <= 1e-12:
            probs = np.full(len(candidates), 1.0 / len(candidates))
        else:
            probs = weights / total

        return {c: float(pr) for c, pr in zip(candidates, probs)}


# ---------------------------------------------------------------------------
# League Manager
# ---------------------------------------------------------------------------

class LeagueManager:
    """Coordinates population training, role-based matchmaking, and league progression."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.policies: Dict[str, LeaguePolicy] = {}
        self.elo_system = EloRatingSystem()
        self.payoff_matrix = PayoffMatrix()

    def add_policy(self, policy: LeaguePolicy) -> None:
        self.policies[policy.policy_id] = policy

    def get_policy(self, policy_id: str) -> LeaguePolicy:
        if policy_id not in self.policies:
            raise KeyError(f"Policy '{policy_id}' not found in league.")
        return self.policies[policy_id]

    def policies_by_role(self, role: str) -> List[LeaguePolicy]:
        return [p for p in self.policies.values() if p.role == role]

    def sample_opponents(self, focal_id: str, n_opponents: int = 2) -> List[LeaguePolicy]:
        """Sample n_opponents for focal_id using role-conditioned PFSP matchmaking."""
        focal = self.get_policy(focal_id)
        candidates = [p for p in self.policies.values() if p.policy_id != focal_id]
        if len(candidates) < n_opponents:
            return candidates

        # Role-based opponent partitioning
        main_agents = [p for p in candidates if p.role == "main_agent"]
        main_exploiters = [p for p in candidates if p.role == "main_exploiter"]
        league_exploiters = [p for p in candidates if p.role == "league_exploiter"]
        anchors = [p for p in candidates if p.role == "historical_anchor"]

        if focal.role == "main_agent":
            # 50% vs historical anchors/main agents, 30% vs main exploiters, 20% vs league exploiters
            preferred: List[LeaguePolicy] = []
            if main_exploiters and self.rng.random() < 0.3:
                preferred = main_exploiters
            elif league_exploiters and self.rng.random() < 0.2:
                preferred = league_exploiters
            else:
                preferred = (main_agents + anchors) or candidates
        elif focal.role == "main_exploiter":
            # Focuses purely on exploiting Main Agents
            preferred = main_agents or candidates
        else:
            # League exploiter / anchor: samples across all policies via PFSP
            preferred = candidates

        chosen_ids: List[str] = []
        if len(preferred) >= n_opponents:
            pool_ids = [p.policy_id for p in preferred]
            weights_dict = self.payoff_matrix.pfsp_weights(focal_id, pool_ids)
            probs = [weights_dict[pid] for pid in pool_ids]
            chosen_ids = list(self.rng.choice(pool_ids, size=n_opponents, replace=False, p=probs))
        else:
            # Keep every preferred opponent and backfill from remaining candidates via PFSP
            chosen_ids = [p.policy_id for p in preferred]
            remaining = [p.policy_id for p in candidates if p.policy_id not in chosen_ids]
            needed = n_opponents - len(chosen_ids)
            if needed > 0 and remaining:
                weights_dict = self.payoff_matrix.pfsp_weights(focal_id, remaining)
                probs = [weights_dict[pid] for pid in remaining]
                extra = list(self.rng.choice(remaining, size=min(needed, len(remaining)), replace=False, p=probs))
                chosen_ids.extend(extra)

        return [self.get_policy(pid) for pid in chosen_ids]

    def record_match_result(
        self,
        participants: List[str],
        ranks: List[int],
    ) -> None:
        """Record match results, updating Elo ratings and head-to-head payoff entries.

        Args:
            participants: List of policy IDs in the match.
            ranks: List of ordinal finish positions (1 = 1st, 2 = 2nd, etc.).
        """
        assert len(participants) == len(ranks)
        ranks_dict = {pid: float(r) for pid, r in zip(participants, ranks)}
        current_ratings = {pid: self.get_policy(pid).elo for pid in participants}

        # Update Elo
        updated_ratings = self.elo_system.update_ratings(current_ratings, ranks_dict, is_ranks=True)
        min_rank = min(ranks_dict.values())
        unique_winner = sum(1 for r in ranks_dict.values() if r == min_rank) == 1
        for pid, new_elo in updated_ratings.items():
            pol = self.get_policy(pid)
            pol.elo = new_elo
            pol.matches_played += 1
            if unique_winner and ranks_dict[pid] == min_rank:
                pol.wins += 1

        # Update pairwise Payoff Matrix
        for i, p_a in enumerate(participants):
            for j, p_b in enumerate(participants):
                if i < j:
                    r_a, r_b = ranks_dict[p_a], ranks_dict[p_b]
                    if r_a < r_b:
                        s_a, s_b = 1.0, 0.0
                    elif r_a == r_b:
                        s_a, s_b = 0.5, 0.5
                    else:
                        s_a, s_b = 0.0, 1.0
                    self.payoff_matrix.update(p_a, p_b, s_a, s_b)

    def checkpoint_policy(
        self,
        policy_id: str,
        checkpoint_id: str,
        role: str = "historical_anchor",
    ) -> LeaguePolicy:
        """Create a frozen checkpoint snapshot with an independent copy of weights and zeroed match counters."""
        original = self.get_policy(policy_id)
        checkpoint = LeaguePolicy(
            policy_id=checkpoint_id,
            role=role,
            team_name=original.team_name,
            params=deepcopy(original.params),
            elo=original.elo,
            matches_played=0,
            wins=0,
            step_created=original.matches_played,
            metadata=dict(original.metadata),
        )
        self.add_policy(checkpoint)
        return checkpoint

    def leaderboard(self) -> List[LeaguePolicy]:
        """Returns all league policies sorted by Elo descending."""
        return sorted(self.policies.values(), key=lambda p: p.elo, reverse=True)
