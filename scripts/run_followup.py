"""Run the post-A64 study in isolated directories. Resume at completed seed boundaries."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/runs_followup"


def study(name, exp, seeds, steps, matches, jobs, rate=0.0005, target=0):
    out = BASE / name
    runs, results = out / "runs", out / "results"
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(QMIX_LR=str(rate), VDN_LR=str(rate), RL_PARAM_TARGET=str(target),
                    RL_HIDDEN_DIM="128", SPAWN_CYCLE_PER_MATCH="true")
    manifest = dict(settings=settings, steps=steps, matches=matches, seeds=list(seeds), experiment=exp)
    config = out / "protocol.json"
    if config.exists() and json.loads(config.read_text()) != manifest:
        raise ValueError(f"Unexpected protocol in {out}")
    config.write_text(json.dumps(manifest, indent=2))
    pending = [str(s) for s in seeds if not (runs / f"{exp}_seed{s}/evaluation/run_summary.json").exists()]
    cmd = [sys.executable, "scripts/run_study.py", "--out", str(runs), "--results-dir", str(results),
           "--steps", str(steps), "--eval-matches", str(matches), "--curve-matches", "6" if steps < 500000 else "60",
           "--jobs", str(jobs), "--experiments", exp, "--seeds", ",".join(pending or ["1"])]
    if not pending:
        cmd.append("--collect-only")
    print(name, manifest, flush=True)
    subprocess.run(cmd, check=True, env={**os.environ, **settings}, cwd=ROOT)
    with (results / "per_seed_metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 3 * len(seeds) or {int(r["seed"]) for r in rows} != set(seeds):
        raise ValueError("Incomplete study")
    with (results / "report.md").open("w", encoding="utf8") as report:
        subprocess.run([sys.executable, "scripts/report_study.py", "--results-dir", str(results),
                        "--label", name, "--json-out", str(results / "coupled_tests.json")],
                       cwd=ROOT, stdout=report, check=True, env={**os.environ, "PYTHONUTF8": "1"})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    scores = {}
    for rate in (0.0005, 0.00025):
        rows = study(f"validation_{rate}", "exp3", range(101, 104), 20000, 30, args.jobs, rate)
        scores[rate] = statistics.mean(float(r["eval_win_rate"]) for r in rows if r["paradigm"] in ("QMIX", "VDN"))
    rate = max(scores, key=scores.get)
    (BASE / "selection.json").write_text(json.dumps(dict(validation=scores, selected=rate), indent=2))
    for name, exp, target in [("matched", "exp3", 74506), ("width128", "exp3", 0), ("mappo", "exp4", 0)]:
        study(name, exp, range(1, 11), 500000, 150, args.jobs, rate, target)


if __name__ == "__main__":
    main()
