"""Launch the replicated study across seeds and both experiment trees.

Runs `scripts/run_experiment.py` as one subprocess per (experiment, seed), so N runs occupy N
cores instead of contending. Collects every `run_summary.json`
into an aggregated CSV and JSON under `results/study/`.

Usage:
    python scripts/run_study.py --steps 1000000 --seeds 1,2,3,4,5 --jobs 10
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREES = {"exp1": ROOT, "exp2": ROOT / "ctde_arena", "exp3": ROOT, "exp4": ROOT}
# The arms each experiment names. A run whose summary names others was configured by the wrong file. `exp3` is
# the value-factorised comparison of docs/08 § 8.16: it runs in the root tree, and it is the launcher -- not
# that tree's .env, which belongs to experiment 1 -- that names its arms.
TREE_ARMS = {"exp1": {"CTE", "DTE", "CTDE"}, "exp2": {"CTDE-VD", "CTDE-CAC", "CTDE-Comm"},
             "exp3": {"QMIX", "VDN", "CTDE"}, "exp4": {"MAPPO", "DTE", "CTDE"}}
EXPERIMENT_ENV = {"exp3": {"PARADIGM_CYCLE": "QMIX,VDN,CTDE"},
                  "exp4": {"PARADIGM_CYCLE": "MAPPO,DTE,CTDE"}}
# The environment as the caller set it, taken before anything imports the engine. Importing
# `marl_arena.config` (the runtime check below does) loads this tree's .env into os.environ, and a child
# inheriting that cannot override it from its own .env: experiment 2 then trained experiment 1's arms
# under PARADIGM_CYCLE=CTE,DTE,CTDE. Each child gets this snapshot instead (A-53).
LAUNCH_ENV = dict(os.environ)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5")
    parser.add_argument("--experiments", type=str, default="exp1,exp2")
    parser.add_argument("--jobs", type=int, default=10, help="concurrent runs")
    parser.add_argument("--eval-matches", type=int, default=200)
    parser.add_argument("--curve-matches", type=int, default=60)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "runs")
    parser.add_argument(
        "--results-dir", type=Path, default=ROOT / "results" / "study",
        help="where the aggregated CSV and JSON land; keep it separate for a re-measurement under "
             "different arena settings so the committed study is never overwritten"
    )
    parser.add_argument("--collect-only", action="store_true",
                        help="skip launching and rebuild the aggregate from the run summaries already on disk")
    return parser.parse_args()


def launch(experiment: str, tree: Path, out_dir: Path, seed: int, args: argparse.Namespace) -> tuple[str, int, float, str]:
    label = f"{experiment}_seed{seed}"
    log_path = out_dir / f"{label}.log"
    command = [
        sys.executable, "scripts/run_experiment.py",
        "--seed", str(seed),
        "--steps", str(args.steps),
        "--out", str(out_dir / label),
        "--eval-matches", str(args.eval_matches),
        "--curve-matches", str(args.curve_matches),
    ]
    started = time.time()
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(command, cwd=tree, env={**LAUNCH_ENV, **EXPERIMENT_ENV.get(experiment, {})},
                              stdout=handle, stderr=subprocess.STDOUT, text=True)
    return label, proc.returncode, time.time() - started, str(out_dir / label / "evaluation" / "run_summary.json")


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion estimated from `n` Bernoulli trials."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def fisher_exact_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """Exact two-sided Fisher test for two binomials via the hypergeometric tail.

    Computed in log space with lgamma so it stays usable at the sample sizes the study produces -
    a direct comb() form overflows or underflows well before 1500 trials.
    """
    from math import exp, inf, lgamma

    def log_comb(a: int, b: int) -> float:
        if b < 0 or b > a:
            return -inf
        return lgamma(a + 1) - lgamma(b + 1) - lgamma(a - b + 1)

    total = k1 + k2
    n = n1 + n2
    if total == 0 or n == 0:
        return float("nan")
    lo, hi = max(0, total - n2), min(total, n1)
    log_denom = log_comb(n, total)
    log_pmf = {x: log_comb(n1, x) + log_comb(n2, total - x) - log_denom for x in range(lo, hi + 1)}
    observed = log_pmf[k1]
    p = sum(exp(l) for l in log_pmf.values() if l <= observed + 1e-9)
    return min(1.0, p)

def summary_paths(out_dir: Path) -> list[str]:
    """Every run_summary.json under the output directory, in both trees.

    Each child resolves a relative `--out` against its own tree, so experiment 2's runs land in
    `ctde_arena/data/...` while experiment 1's land in `data/...`. Reading only the launcher's root silently
    produced an aggregate with half the replicates and no failure to report.
    """
    found: list[str] = []
    for base in (ROOT, ROOT / "ctde_arena"):
        directory = out_dir if out_dir.is_absolute() else base / out_dir
        if not directory.is_dir():
            continue
        found.extend(str(path) for path in directory.glob("*/evaluation/run_summary.json"))
    return sorted(set(found))


def collect(summaries: list[str]) -> tuple[list[dict[str, object]], list[str]]:
    records: list[dict[str, object]] = []
    missing: list[str] = []
    for path in summaries:
        summary = Path(path)
        if not summary.is_file():
            missing.append(path)
            continue
        payload = json.loads(summary.read_text(encoding="utf-8"))
        experiment = summary.parents[1].name.split("_seed")[0]
        arms = set(payload["paradigms"].values())
        # An arm another experiment names and this one does not. `exp1` and `exp3` share CTDE, which is no leak.
        known = set().union(*TREE_ARMS.values())
        foreign = (arms - TREE_ARMS.get(experiment, arms)) & known
        if experiment in TREE_ARMS and foreign:
            raise SystemExit(f"{path} trained {sorted(foreign)}, which are not {experiment}'s arms: the run "
                             "read the other tree's configuration")
        for team, stats in payload["held_out_greedy"]["per_team"].items():
            records.append({
                "experiment": experiment,
                "seed": payload["seed"],
                "team": team,
                "paradigm": payload["paradigms"][team],
                "eval_win_rate": round(stats["win_rate"], 4),
                "eval_eliminations_per_match": round(stats["eliminations_per_match"], 4),
                "eval_mean_survival": round(stats["mean_survival_time"], 4),
                "eval_shots_per_match": round(stats["shots_per_match"], 4),
                "eval_shot_accuracy": round(stats["shot_accuracy"], 4),
                "train_win_rate": round(payload["training_cumulative"][team]["win_rate"], 4),
                "steps_per_second": payload["steps_per_second"],
                "train_seconds": payload["train_seconds"],
                "matches_played": payload["matches_played"],
                "eval_matches": payload["held_out_greedy"]["matches"],
            })
    return records, missing


def analyse(records: list[dict[str, object]]) -> dict[str, object]:
    analysis: dict[str, object] = {}
    experiments = sorted({str(r["experiment"]) for r in records})
    for experiment in experiments:
        rows = [r for r in records if r["experiment"] == experiment]
        paradigms = sorted({str(r["paradigm"]) for r in rows})
        per_paradigm: dict[str, object] = {}
        for paradigm in paradigms:
            subset = [r for r in rows if r["paradigm"] == paradigm]
            wins = sum(r["eval_win_rate"] * r["eval_matches"] for r in subset)
            trials = sum(r["eval_matches"] for r in subset)
            lo, hi = wilson(round(wins), int(trials))
            per_paradigm[paradigm] = {
                "seeds": len(subset),
                "pooled_win_rate": round(wins / trials, 4),
                "wilson_95_ci_pooled": [round(lo, 4), round(hi, 4)],
                "per_seed_win_rates": [r["eval_win_rate"] for r in sorted(subset, key=lambda x: x["seed"])],
                "mean_survival": round(sum(r["eval_mean_survival"] for r in subset) / len(subset), 3),
                "eliminations_per_match": round(sum(r["eval_eliminations_per_match"] for r in subset) / len(subset), 3),
                "shots_per_match": round(sum(r["eval_shots_per_match"] for r in subset) / len(subset), 3),
                "shot_accuracy": round(sum(r["eval_shot_accuracy"] for r in subset) / len(subset), 4),
            }
        pairs = {}
        for i, a in enumerate(paradigms):
            for b in paradigms[i + 1:]:
                sa = [r for r in rows if r["paradigm"] == a]
                sb = [r for r in rows if r["paradigm"] == b]
                ka = round(sum(r["eval_win_rate"] * r["eval_matches"] for r in sa))
                kb = round(sum(r["eval_win_rate"] * r["eval_matches"] for r in sb))
                na = int(sum(r["eval_matches"] for r in sa))
                nb = int(sum(r["eval_matches"] for r in sb))
                pairs[f"{a} vs {b}"] = {
                    "wins": [ka, na, kb, nb],
                    "fisher_two_sided_p": round(fisher_exact_two_sided(ka, na, kb, nb), 6),
                }
        analysis[experiment] = {"per_paradigm": per_paradigm, "pairwise": pairs}
    return analysis


def main() -> int:
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    experiments = args.experiments.split(",")
    out_dir = args.out

    # A campaign must not run on an interpreter that is not the measured runtime. Collection and
    # re-aggregation are pure reads of existing summaries, so they stay available on any interpreter.
    if not args.collect_only:
        sys.path.insert(0, str(ROOT / "src"))
        from marl_arena.runtime import require_measured_runtime

        try:
            info = require_measured_runtime(ROOT)
        except Exception as exc:
            print(f"[abort] runtime check failed: {exc}", file=sys.stderr, flush=True)
            return 2
        print(
            "runtime: python {python} | jax {jax} | numpy {numpy} | rust_extension {rust_extension}".format(**info),
            flush=True,
        )

    failures: list[str] = []
    if args.collect_only:
        # Re-aggregate a finished campaign without launching anything: the runs are the expensive part and
        # a collection bug should never oblige a re-run.
        summaries = summary_paths(out_dir)
        print(f"collecting {len(summaries)} run summaries from {out_dir} (both trees), no runs launched",
              flush=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

        jobs = [(exp, TREES[exp], out_dir, seed, args) for exp in experiments for seed in seeds]
        print(f"launching {len(jobs)} runs, {min(args.jobs, len(jobs))} concurrent, {args.steps:,} steps each",
              flush=True)

        started = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(launch, *job) for job in jobs]
            for future in concurrent.futures.as_completed(futures):
                label, code, seconds, path = future.result()
                status = "ok" if code == 0 else f"FAILED rc={code}"
                print(f"  [{status}] {label} in {seconds/60:.1f} min -> {path}", flush=True)
                if code != 0:
                    failures.append(label)
        summaries = summary_paths(out_dir)

    records, missing = collect(summaries)
    experiments_seen = sorted({str(r["experiment"]) for r in records})
    print(f"collected rows for {experiments_seen} from {len(summaries)} summaries", flush=True)
    if missing:
        print(f"[warn] {len(missing)} summaries listed but not readable: {missing[:3]}", flush=True)
    if not args.collect_only and len(summaries) != len(jobs):
        got = {Path(path).parents[1].name for path in summaries}
        wanted = {f"{exp}_seed{seed}" for exp in experiments for seed in seeds}
        print(f"[warn] launched {len(jobs)} runs, found {len(summaries)} summaries; missing: "
              f"{sorted(wanted - got)}", flush=True)
    results_dir = args.results_dir if args.results_dir.is_absolute() else ROOT / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    if records:
        with (results_dir / "per_seed_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        (results_dir / "analysis.json").write_text(json.dumps(analyse(records), indent=2), encoding="utf-8")

    elapsed = f"{(time.time() - started)/60:.1f} min" if not args.collect_only else "n/a (collect only)"
    print(f"\nwall clock {elapsed} | {len(records)} per-seed rows | failures: {failures or 'none'}")
    print(f"wrote {results_dir / 'per_seed_metrics.csv'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
