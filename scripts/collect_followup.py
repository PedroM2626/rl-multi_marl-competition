"""Validate complete study groups before exporting aggregates, never raw checkpoints."""
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
from statistics import mean

from build_dashboard import BASE, RESULTS, series

SEEDS = range(1, 11)
MAINS = {"main_ctde", "main_qmix", "main_vdn"}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def require(condition, path):
    if not condition:
        raise ValueError(f"Unexpected or incomplete evidence in {path}")


def study(name):
    path = BASE / name
    if not (path / "results/coupled_tests.json").exists():
        return False
    protocol = read(path / "protocol.json")
    exp = "exp4" if name == "mappo" else "exp3"
    arms = {"MAPPO", "DTE", "CTDE"} if exp == "exp4" else {"QMIX", "VDN", "CTDE"}
    target = 74506 if name == "matched" else 0
    require(protocol["seeds"] == list(SEEDS) and protocol["experiment"] == exp, path)
    curves = {}
    for seed in SEEDS:
        folder = path / "runs" / f"{exp}_seed{seed}"
        summary = folder / "evaluation/run_summary.json"
        run = read(summary)
        require(run["seed"] == seed and run["completed_steps"] == 500000
                and run["paradigm_rotation"] == seed % 3 and set(run["paradigms"].values()) == arms
                and run["held_out_greedy"]["matches"] == 150 and run["runtime"]["rust_extension"]
                and run["remedies"]["spawn_cycle_per_match"] and run["remedies"]["rl_param_target"] == target,
                summary)
        log = folder.with_suffix(".log").read_text(encoding="utf8", errors="replace")
        require("[done]" in log and "No checkpoint at" not in log and "Ignoring incompatible" not in log, folder)
        curves[seed] = series(summary)
        require(all(set(values) == {"25", "50", "75", "100"} for values in curves[seed].values()), folder)
    with (path / "results/per_seed_metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 30 and {(int(r["seed"]), r["paradigm"]) for r in rows}
            == {(s, a) for s in SEEDS for a in arms}, path)
    for r in rows:
        require(abs(float(r["eval_win_rate"]) - curves[int(r["seed"])][r["paradigm"]]["100"]) < .0001, path)
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    for file in ("coupled_tests.json", "per_seed_metrics.csv"):
        shutil.copyfile(path / "results" / file, out / file)
    shutil.copyfile(path / "protocol.json", out / "protocol.json")
    (out / "curves.json").write_text(json.dumps(curves, indent=2))
    return True


def league():
    folders = [BASE / "league" / f"seed{s}" for s in SEEDS]
    if not all((folder / "leaderboard.json").exists() for folder in folders):
        return False
    scores = {}
    for folder in folders:
        blocks = read(folder / "blocks.json")
        require(len(blocks) == 24, folder)
        for arm in MAINS:
            played = [b for b in blocks if b["policy"] == arm]
            require(sum(b["steps"] for b in played) >= 500000 and len(played) == 6, folder)
        rows = read(folder / "evaluation.json")
        require(len(rows) == 18 and Counter(r["generation"] for r in rows) == {i: 3 for i in range(1, 7)}, folder)
        for r in rows:
            require(r["matches"] == 150 and 0 <= r["wins"] <= 150 and r["policy"] in MAINS, folder)
            scores.setdefault((r["generation"], r["policy"]), []).append(r["wins"] / 150)
        require(len(read(folder / "leaderboard.json")) == 7, folder)
    require(len(scores) == 18 and all(len(v) == 10 for v in scores.values()), folders[0].parent)
    for folder in folders:
        out = RESULTS / "league" / folder.name
        out.mkdir(parents=True, exist_ok=True)
        for file in ("evaluation.json", "blocks.json", "elo_history.csv", "leaderboard.json",
                     "nash_equilibrium.json", "pairs.json"):
            shutil.copyfile(folder / file, out / file)
    with (RESULTS / "league/founder_eval.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation", "policy", "mean_win_rate", "seeds"])
        for (generation, policy), values in sorted(scores.items()):
            writer.writerow([generation, policy, round(mean(values), 6), len(values)])
    return True


if __name__ == "__main__":
    for name in ("matched", "width128", "mappo"):
        print(name, "complete" if study(name) else "pending")
    print("league", "complete" if league() else "pending")
