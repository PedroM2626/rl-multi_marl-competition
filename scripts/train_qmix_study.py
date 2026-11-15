"""QMIX vs VDN vs CTDE (PPO) in the 3v3v3 arena: a smoke test of the value-factorisation stack.

At the budget the committed run used (3 seeds, 4,000 steps) this shows that the stack trains, checkpoints and
evaluates end to end; it is not a comparison of the methods. Slots are not rotated (QMIX, VDN and CTDE are always
Teams 1, 2 and 3), widths are not matched (64 against 128), and the QMIX loss does not mask dead agents where
VDN's does. docs/08_results.md § 8.16 lists what a benchmark would need.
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
from marl_arena.models import MatchResult
from marl_arena.systems.simulation import ArenaSimulation


def build_study_controllers(seed: int, device: Any) -> Dict[str, Any]:
    """Team 1 = QMIX, Team 2 = VDN, Team 3 = CTDE (PPO)."""
    return {
        "Team 1": QMixTeamController(
            team_name="Team 1",
            paradigm="QMIX",
            rng_seed=seed + 11,
            mixer_type="qmix",
            hidden_dim=64,
            embed_dim=32,
            buffer_capacity=20000,
            batch_size=32,
            learning_rate=5e-4,
            train_every=2,
        ),
        "Team 2": QMixTeamController(
            team_name="Team 2",
            paradigm="VDN",
            rng_seed=seed + 23,
            mixer_type="vdn",
            hidden_dim=64,
            buffer_capacity=20000,
            batch_size=32,
            learning_rate=5e-4,
            train_every=2,
        ),
        "Team 3": RLTeamController(
            team_name="Team 3",
            paradigm="CTDE",
            rng_seed=seed + 37,
            device=device,
            load_checkpoints=False,
        ),
    }


def evaluate_policies(controllers: Dict[str, Any], seed: int, n_matches: int = 30) -> Dict[str, Dict[str, float]]:
    """Evaluate policies under greedy action selection on fixed evaluation variant."""
    for ctrl in controllers.values():
        ctrl.set_training(False)

    eval_sim = ArenaSimulation(
        seed=seed + 9999,
        domain_randomization=False,
        load_checkpoints=False,
        controllers=controllers,
    )

    wins = {t: 0 for t in controllers}
    kills = {t: 0 for t in controllers}
    draws = 0

    for _ in range(n_matches):
        eval_sim.reset_match()
        while not eval_sim._is_match_finished():
            eval_sim.step(0.05)
        res = eval_sim.finish_match()
        if res.winner_team == "draw":
            draws += 1
        elif res.winner_team in wins:
            wins[res.winner_team] += 1
        for spawn in eval_sim.match_variant.team_spawns:
            kills[spawn.team_name] += sum(a.kills for a in eval_sim.agents if a.team_name == spawn.team_name)

    for ctrl in controllers.values():
        ctrl.set_training(True)

    metrics: Dict[str, Dict[str, float]] = {}
    for team, ctrl in controllers.items():
        metrics[team] = {
            "paradigm": ctrl.paradigm,
            "win_rate": float(wins[team] / n_matches),
            "eliminations_per_match": float(kills[team] / n_matches),
            "draw_rate": float(draws / n_matches),
        }
    return metrics


def train_single_seed(seed: int, steps: int, eval_matches: int, out_dir: Path) -> List[Dict[str, Any]]:
    device = resolve_device()
    controllers = build_study_controllers(seed, device)
    sim = ArenaSimulation(
        seed=seed,
        domain_randomization=True,
        load_checkpoints=False,
        controllers=controllers,
    )

    dt = 0.05
    start_time = time.time()
    matches_played = 0

    while sim.total_env_steps < steps:
        sim.reset_match()
        matches_played += 1
        while not sim._is_match_finished():
            sim.step(dt)
            if sim.total_env_steps >= steps:
                break
        sim.finish_match()
        for ctrl in controllers.values():
            if hasattr(ctrl, "finish_episode"):
                ctrl.finish_episode()

    train_duration = time.time() - start_time
    print(f"Seed {seed}: completed {sim.total_env_steps} steps ({matches_played} matches) in {train_duration:.1f}s")

    # Evaluate trained checkpoints
    eval_metrics = evaluate_policies(controllers, seed=seed, n_matches=eval_matches)

    # Save checkpoints
    ckpt_dir = out_dir / "checkpoints" / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for ctrl in controllers.values():
        ctrl.save(ckpt_dir)

    rows = []
    for team, m in eval_metrics.items():
        row = {
            "seed": seed,
            "team_name": team,
            "paradigm": m["paradigm"],
            "win_rate": m["win_rate"],
            "eliminations_per_match": m["eliminations_per_match"],
            "draw_rate": m["draw_rate"],
            "steps": sim.total_env_steps,
            "matches": matches_played,
            "train_seconds": train_duration,
        }
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Train comparative QMIX vs VDN vs CTDE study.")
    parser.add_argument("--steps", type=int, default=10000, help="Training step budget per seed.")
    parser.add_argument("--seeds", type=str, default="1,2,3", help="Comma-separated random seeds.")
    parser.add_argument("--eval-matches", type=int, default=30, help="Evaluation matches per replicate.")
    parser.add_argument("--out-dir", type=str, default="results/study_qmix", help="Output results directory.")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []
    for seed in seeds:
        rows = train_single_seed(seed, args.steps, args.eval_matches, out_dir)
        all_rows.extend(rows)

    csv_path = out_dir / "per_seed_metrics.csv"
    if all_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    # Compute summary aggregates per paradigm
    paradigms = sorted(set(r["paradigm"] for r in all_rows))
    summary: Dict[str, Any] = {}
    for p in paradigms:
        p_rows = [r for r in all_rows if r["paradigm"] == p]
        win_rates = [r["win_rate"] for r in p_rows]
        kills = [r["eliminations_per_match"] for r in p_rows]
        summary[p] = {
            "mean_win_rate": float(np.mean(win_rates)),
            "std_win_rate": float(np.std(win_rates)),
            "mean_eliminations": float(np.mean(kills)),
            "replicates": len(p_rows),
        }

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Comparative Study Summary ===")
    for p, stats in summary.items():
        print(f"{p:10s} : Win Rate = {stats['mean_win_rate']:.3f} +/- {stats['std_win_rate']:.3f} | Kills = {stats['mean_eliminations']:.2f}")


if __name__ == "__main__":
    main()
