"""Launch independent, spawn-cycled league replicates. Resume on seed boundaries."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def launch(seed):
    folder = ROOT / "data/runs_followup/league" / f"seed{seed}"
    if (folder / "leaderboard.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "train.log").open("w") as log:
        subprocess.run([sys.executable, "-u", "scripts/train_league.py", "--generations", "6",
                        "--steps-per-main", "500000", "--eval-matches", "150",
                        "--seed", str(seed), "--out-dir", str(folder)],
                       cwd=ROOT, env={**os.environ, "SPAWN_CYCLE_PER_MATCH": "true"},
                       stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    subprocess.run([sys.executable, "scripts/check_runtime.py"], cwd=ROOT, check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(launch, range(1, 11)))
