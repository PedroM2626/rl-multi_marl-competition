"""Structured League Training with Prioritized Fictitious Self-Play (PFSP).

Trains a population of policies (`main_agent`, `main_exploiter`, `league_exploiter`,
`historical_anchor`) in the 3v3v3 arena, persisting parameters across generations in
`LeaguePolicy.params`, freezing opponents and historical anchors during each focal
training block, rotating spawn slots to remove slot confounding, and computing
multi-team Bradley-Terry Elo ratings and empirical Nash equilibrium weights.

Note: the committed `results/league_campaign/` directory holds the earlier mechanics
check recorded in docs/08_results.md § 8.17. The ten-seed trained league is
under results/followup/league/ and described in docs/13_followup.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

import jax
import jax.numpy as jnp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from marl_arena.controllers.qmix_controller import QMixTeamController
from marl_arena.controllers.rl_controller import RLTeamController, resolve_device
from marl_arena.rl.league import LeagueManager, LeaguePolicy
from marl_arena.systems.match_variant import TEAM_NAMES
from marl_arena.systems.simulation import ArenaSimulation


def extract_policy_params(ctrl: Any) -> Dict[str, Any]:
    """Snapshot trainable parameters from a controller into a detached host dict."""
    if isinstance(ctrl, QMixTeamController):
        return {
            "kind": "qmix",
            "online_params": jax.tree_util.tree_map(lambda x: np.asarray(x).copy(), ctrl.trainer.online_params),
            "target_params": jax.tree_util.tree_map(lambda x: np.asarray(x).copy(), ctrl.trainer.target_params),
            "epsilon": float(ctrl.epsilon),
            "step_counter": int(ctrl.step_counter),
        }
    assert ctrl.actor is not None
    snapshot: Dict[str, Any] = {
        "kind": "ppo",
        "actor": {k: np.asarray(v).copy() for k, v in ctrl.actor.state_dict().items()},
    }
    if ctrl.critic is not None:
        snapshot["critic"] = {k: np.asarray(v).copy() for k, v in ctrl.critic.state_dict().items()}
    return snapshot


def load_policy_params(ctrl: Any, params: Dict[str, Any] | None) -> None:
    """Restore previously extracted parameters into a controller."""
    if params is None:
        return
    if isinstance(ctrl, QMixTeamController):
        ctrl.trainer.online_params = jax.tree_util.tree_map(jnp.asarray, params["online_params"])
        ctrl.trainer.target_params = jax.tree_util.tree_map(jnp.asarray, params["target_params"])
        ctrl.epsilon = float(params.get("epsilon", ctrl.epsilon))
        ctrl.step_counter = int(params.get("step_counter", ctrl.step_counter))
        return
    assert ctrl.actor is not None
    ctrl.actor.load_state_dict(params["actor"])
    if ctrl.critic is not None and params.get("critic") is not None:
        ctrl.critic.load_state_dict(params["critic"])


def instantiate_controller_for_policy(
    policy: LeaguePolicy,
    seed: int,
    device: Any,
    slot_team_name: str | None = None,
    frozen: bool | None = None,
) -> Any:
    """Instantiate a live controller bound to `slot_team_name`, restoring `policy.params` if present."""
    team_name = slot_team_name or policy.team_name
    is_frozen = (policy.role == "historical_anchor") if frozen is None else frozen
    paradigm = str(policy.metadata.get("paradigm", "")).upper()
    if not paradigm:
        if "qmix" in policy.policy_id.lower():
            paradigm = "QMIX"
        elif "vdn" in policy.policy_id.lower():
            paradigm = "VDN"
        else:
            paradigm = "CTDE"

    if paradigm == "QMIX":
        ctrl: Any = QMixTeamController(
            team_name=team_name,
            paradigm="QMIX",
            rng_seed=seed,
            mixer_type="qmix",
            hidden_dim=64,
            embed_dim=32,
            learning_rate=5e-4,
            load_checkpoints=False,
        )
    elif paradigm == "VDN":
        ctrl = QMixTeamController(
            team_name=team_name,
            paradigm="VDN",
            rng_seed=seed,
            mixer_type="vdn",
            hidden_dim=64,
            learning_rate=5e-4,
            load_checkpoints=False,
        )
    else:
        ctrl = RLTeamController(
            team_name=team_name,
            paradigm="CTDE",
            rng_seed=seed,
            device=device,
            load_checkpoints=False,
        )

    load_policy_params(ctrl, policy.params)
    ctrl.set_training(not is_frozen)
    ctrl.frozen = is_frozen
    return ctrl


def _compute_tied_ranks(scores: Dict[str, tuple[int, int]], ordered_teams: List[str]) -> List[int]:
    """Assign 1-based ordinal ranks where teams with identical (alive, kills) share the same rank."""
    unique_sorted = sorted(set(scores.values()), reverse=True)
    return [unique_sorted.index(scores[team]) + 1 for team in ordered_teams]


def run_league_campaign(
    generations: int,
    matches_per_gen: int,
    seed: int,
    out_dir: Path,
    steps_per_main: int = 0,
    eval_matches: int = 0,
) -> LeagueManager:
    if generations < 1 or matches_per_gen < 1 or steps_per_main < 0 or eval_matches < 0:
        raise ValueError("Invalid league budget")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device()
    league = LeagueManager(seed=seed)

    # Initialize founding Main Agents with concrete detached parameter snapshots
    founding_specs = [
        ("main_qmix", "Team 1", "QMIX", seed + 11),
        ("main_vdn", "Team 2", "VDN", seed + 23),
        ("main_ctde", "Team 3", "CTDE", seed + 37),
    ]
    for policy_id, team_name, paradigm, init_seed in founding_specs:
        pol = LeaguePolicy(
            policy_id=policy_id,
            role="main_agent",
            team_name=team_name,
            params=None,
            elo=1200.0,
            metadata={"paradigm": paradigm},
        )
        ctrl = instantiate_controller_for_policy(pol, init_seed, device, slot_team_name=team_name, frozen=False)
        pol.params = extract_policy_params(ctrl)
        league.add_policy(pol)

    founders = deepcopy(league.policies)
    blocks = []
    evaluations = []
    elo_history_rows: List[Dict[str, Any]] = []

    budget_label = f"{steps_per_main} steps per main" if steps_per_main else f"{matches_per_gen} matches per block"
    print(f"League campaign with {generations} generations, {budget_label}")
    start_time = time.time()

    for gen in range(1, generations + 1):
        gen_start = time.time()
        trainable = [p for p in league.policies.values() if p.role != "historical_anchor"]

        for focal_idx, focal in enumerate(trainable):
            opponents = league.sample_opponents(focal.policy_id, n_opponents=2)
            match_policies = [focal] + opponents

            # Rotate spawn-slot assignment across blocks so Elo is not confounded by slot bias (A-32).
            rotation = (gen + focal_idx) % len(TEAM_NAMES)
            slot_order = [TEAM_NAMES[(i + rotation) % len(TEAM_NAMES)] for i in range(len(TEAM_NAMES))]

            controllers: Dict[str, Any] = {}
            slot_to_policy: Dict[str, LeaguePolicy] = {}
            for idx, (slot, pol) in enumerate(zip(slot_order, match_policies, strict=True)):
                is_focal = idx == 0
                controllers[slot] = instantiate_controller_for_policy(
                    pol,
                    seed=seed + gen * 31 + focal_idx * 7 + idx,
                    device=device,
                    slot_team_name=slot,
                    frozen=not is_focal,
                )
                slot_to_policy[slot] = pol

            sim = ArenaSimulation(
                seed=seed + gen * 100 + focal_idx,
                domain_randomization=True,
                load_checkpoints=False,
                controllers=controllers,
            )

            budget = (gen * steps_per_main // generations - (gen - 1) * steps_per_main // generations)
            games = 0
            while (sim.total_env_steps < budget if steps_per_main else games < matches_per_gen):
                games += 1
                sim.reset_match()
                while not sim._is_match_finished():
                    sim.step(0.05)
                result = sim.finish_match()

                team_alive = sim.live_team_counts()
                kills = {
                    spawn.team_name: sum(a.kills for a in sim.agents if a.team_name == spawn.team_name)
                    for spawn in sim.match_variant.team_spawns
                }
                scores = {team: (team_alive[team], kills[team]) for team in TEAM_NAMES}
                ordered_teams = list(TEAM_NAMES)
                ranks = _compute_tied_ranks(scores, ordered_teams)
                if result.winner_team == "draw" and ranks.count(1) == 1:
                    ranks = [1] * len(ordered_teams)
                participant_ids = [slot_to_policy[team].policy_id for team in ordered_teams]
                league.record_match_result(participant_ids, ranks)

            # Persist updated weights of the focal learner back into the league
            learner = controllers[slot_order[0]]
            focal.params = extract_policy_params(learner)
            folder = out_dir / f"generation_{gen}" / focal.policy_id
            folder.mkdir(parents=True, exist_ok=True)
            learner.save(folder)
            blocks.append(dict(generation=gen, policy=focal.policy_id, slot=slot_order[0],
                               opponents=[p.policy_id for p in opponents], games=games,
                               steps=sim.total_env_steps, paradigm=learner.paradigm))
            (out_dir / "blocks.json").write_text(json.dumps(blocks, indent=2))

        # Frozen readout against identical, never-updated opponents at each generation.
        if eval_matches:
            for pid in founders:
                lineup = {p.team_name: instantiate_controller_for_policy(
                    league.policies[key] if key == pid else p, seed + i, device, frozen=True)
                    for i, (key, p) in enumerate(founders.items())}
                for policy in lineup.values():
                    # PPO's frozen-training mode samples, evaluation must be greedy.
                    policy.frozen = False
                arena = ArenaSimulation(seed=seed + 9000, controllers=lineup, domain_randomization=False,
                                        load_checkpoints=False)
                wins = 0
                for _ in range(eval_matches):
                    arena.reset_match()
                    while not arena.step(0.05):
                        pass
                    wins += arena.finish_match().winner_team == founders[pid].team_name
                evaluations.append(dict(generation=gen, policy=pid, wins=wins, matches=eval_matches))
            (out_dir / "evaluation.json").write_text(json.dumps(evaluations, indent=2))

        # Periodic branching: freeze a historical anchor and spawn a trainable exploiter from the leader
        if gen % 2 == 0 and gen < generations:
            main_board = [p for p in league.leaderboard() if p.role == "main_agent"]
            top_policy = main_board[0] if main_board else league.leaderboard()[0]

            anchor_id = f"anchor_{top_policy.policy_id}_g{gen}"
            league.checkpoint_policy(top_policy.policy_id, anchor_id, role="historical_anchor")

            exploiter_id = f"exploiter_{top_policy.policy_id}_g{gen}"
            exploiter = league.checkpoint_policy(top_policy.policy_id, exploiter_id, role="main_exploiter")
            exploiter.params = deepcopy(top_policy.params)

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

    all_pids = list(league.policies.keys())
    nash_weights = league.payoff_matrix.nash_equilibrium(all_pids, iterations=2000)

    pairs = [dict(a=a, b=b, score=score, matches=n)
             for (a, b), (score, n) in league.payoff_matrix._matches.items() if n]
    (out_dir / "pairs.json").write_text(json.dumps(pairs, indent=2))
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

    return league


def main() -> None:
    parser = argparse.ArgumentParser(description="Structured League Training with PFSP.")
    parser.add_argument("--generations", type=int, default=6, help="Number of league generations.")
    parser.add_argument("--matches-per-gen", type=int, default=10, help="Matches per generation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out-dir", type=str, default="data/runs_league", help="Output directory.")
    parser.add_argument("--steps-per-main", type=int, default=0, help="Split a step budget across generations, finishing each match")
    parser.add_argument("--eval-matches", type=int, default=0)
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / args.out_dir
    run_league_campaign(
        generations=args.generations,
        matches_per_gen=args.matches_per_gen,
        seed=args.seed,
        out_dir=out_dir,
        steps_per_main=args.steps_per_main,
        eval_matches=args.eval_matches,
    )


if __name__ == "__main__":
    main()
