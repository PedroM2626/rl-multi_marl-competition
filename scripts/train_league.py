"""League bookkeeping check: Elo, payoff matrix, PFSP matchmaking and a Nash solver over real arena matches.

This does NOT train a league. Every controller is rebuilt from random weights for each block of matches and then
discarded; `LeaguePolicy.params` is never loaded or saved, and the "anchors" and "exploiters" are copies of the
leader's counters. The ratings it prints are those of from-scratch learners, not of a population that improves
across generations. docs/08_results.md § 8.17 and docs/11 A-58 / open item 18 say what a league result would need.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from marl_arena.controllers.qmix_controller import QMixTeamController
from marl_arena.controllers.rl_controller import RLTeamController, resolve_device
from marl_arena.rl.league import LeagueManager, LeaguePolicy
from marl_arena.systems.simulation import ArenaSimulation


def instantiate_controller_for_policy(policy: LeaguePolicy, seed: int, device: Any) -> Any:
    """Instantiate live controller configured from LeaguePolicy metadata."""
    team_name = policy.team_name
    role = policy.role
    is_frozen = role == "historical_anchor"

    if "qmix" in policy.policy_id.lower():
        ctrl = QMixTeamController(
            team_name=team_name,
            paradigm="QMIX",
            rng_seed=seed,
            mixer_type="qmix",
            hidden_dim=64,
            embed_dim=32,
            learning_rate=5e-4,
        )
        ctrl.frozen = is_frozen
        return ctrl
    elif "vdn" in policy.policy_id.lower():
        ctrl = QMixTeamController(
            team_name=team_name,
            paradigm="VDN",
            rng_seed=seed,
            mixer_type="vdn",
            hidden_dim=64,
            learning_rate=5e-4,
        )
        ctrl.frozen = is_frozen
        return ctrl
    else:
        ctrl = RLTeamController(
            team_name=team_name,
            paradigm="CTDE",
            rng_seed=seed,
            device=device,
            load_checkpoints=False,
        )
        ctrl.frozen = is_frozen
        return ctrl


def run_league_campaign(
    generations: int,
    matches_per_gen: int,
    seed: int,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device()
    league = LeagueManager(seed=seed)

    # Initialize founding Main Agents
    p_qmix = LeaguePolicy(policy_id="main_qmix", role="main_agent", team_name="Team 1", params=None, elo=1200.0)
    p_vdn = LeaguePolicy(policy_id="main_vdn", role="main_agent", team_name="Team 2", params=None, elo=1200.0)
    p_ctde = LeaguePolicy(policy_id="main_ctde", role="main_agent", team_name="Team 3", params=None, elo=1200.0)

    for p in [p_qmix, p_vdn, p_ctde]:
        league.add_policy(p)

    elo_history_rows: List[Dict[str, Any]] = []

    print(f"Starting League Training Campaign: {generations} generations x {matches_per_gen} matches...")
    start_time = time.time()

    for gen in range(1, generations + 1):
        gen_start = time.time()
        main_agents = league.policies_by_role("main_agent")

        for focal in main_agents:
            opponents = league.sample_opponents(focal.policy_id, n_opponents=2)
            match_policies = [focal] + opponents

            controllers = {
                "Team 1": instantiate_controller_for_policy(match_policies[0], seed + gen, device),
                "Team 2": instantiate_controller_for_policy(match_policies[1], seed + gen + 10, device),
                "Team 3": instantiate_controller_for_policy(match_policies[2], seed + gen + 20, device),
            }

            sim = ArenaSimulation(
                seed=seed + gen * 100,
                domain_randomization=True,
                load_checkpoints=False,
                controllers=controllers,
            )

            for _ in range(matches_per_gen):
                sim.reset_match()
                while not sim._is_match_finished():
                    sim.step(0.05)
                res = sim.finish_match()

                # Determine ranks
                team_alive = sim.live_team_counts()
                kills = {
                    spawn.team_name: sum(a.kills for a in sim.agents if a.team_name == spawn.team_name)
                    for spawn in sim.match_variant.team_spawns
                }
                ranked = sorted(team_alive.keys(), key=lambda t: (team_alive[t], kills[t]), reverse=True)
                ranks = [ranked.index(t) + 1 for t in ["Team 1", "Team 2", "Team 3"]]

                participant_ids = [p.policy_id for p in match_policies]
                league.record_match_result(participant_ids, ranks)

        # Periodic branching and checkpointing
        if gen % 2 == 0:
            top_policy = league.leaderboard()[0]
            anchor_id = f"anchor_{top_policy.policy_id}_g{gen}"
            league.checkpoint_policy(top_policy.policy_id, anchor_id, role="historical_anchor")

            # Spawn an exploiter targeting the top policy
            exploiter_id = f"exploiter_{top_policy.policy_id}_g{gen}"
            league.checkpoint_policy(top_policy.policy_id, exploiter_id, role="main_exploiter")

        # Record Elo snapshot for this generation
        for pid, pol in league.policies.items():
            elo_history_rows.append({
                "generation": gen,
                "policy_id": pid,
                "role": pol.role,
                "elo": pol.elo,
                "matches": pol.matches_played,
                "wins": pol.wins,
                "win_rate": pol.win_rate,
            })

        gen_elapsed = time.time() - gen_start
        top = league.leaderboard()[0]
        print(f"Gen {gen:2d}/{generations}: Top={top.policy_id} (Elo={top.elo:.1f}, WR={top.win_rate:.2f}) [{gen_elapsed:.1f}s]")

    total_time = time.time() - start_time
    print(f"\nLeague campaign finished in {total_time:.1f}s. Computing Nash Equilibrium...")

    # Compute symmetric Nash Equilibrium
    all_pids = list(league.policies.keys())
    nash_weights = league.payoff_matrix.nash_equilibrium(all_pids, iterations=2000)

    # Export results
    elo_csv = out_dir / "elo_history.csv"
    if elo_history_rows:
        with open(elo_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(elo_history_rows[0].keys()))
            writer.writeheader()
            writer.writerows(elo_history_rows)

    nash_json = out_dir / "nash_equilibrium.json"
    with open(nash_json, "w", encoding="utf-8") as f:
        json.dump(nash_weights, f, indent=2)

    leaderboard_rows = [
        {
            "rank": idx + 1,
            "policy_id": p.policy_id,
            "role": p.role,
            "elo": round(p.elo, 1),
            "matches": p.matches_played,
            "wins": p.wins,
            "win_rate": round(p.win_rate, 3),
            "nash_weight": round(nash_weights.get(p.policy_id, 0.0), 4),
        }
        for idx, p in enumerate(league.leaderboard())
    ]

    leaderboard_json = out_dir / "leaderboard.json"
    with open(leaderboard_json, "w", encoding="utf-8") as f:
        json.dump(leaderboard_rows, f, indent=2)

    print("\n=== Final League Leaderboard ===")
    for row in leaderboard_rows:
        print(
            f"Rank {row['rank']:2d} | {row['policy_id']:25s} | Role: {row['role']:17s} | "
            f"Elo: {row['elo']:6.1f} | Win Rate: {row['win_rate']:.3f} | Nash: {row['nash_weight']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Structured League Training with PFSP.")
    parser.add_argument("--generations", type=int, default=6, help="Number of league generations.")
    parser.add_argument("--matches-per-gen", type=int, default=10, help="Matches per generation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out-dir", type=str, default="results/league_campaign", help="Output directory.")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / args.out_dir
    run_league_campaign(
        generations=args.generations,
        matches_per_gen=args.matches_per_gen,
        seed=args.seed,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
