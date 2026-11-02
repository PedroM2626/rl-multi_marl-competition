"""Split a study's between-seed spread into the share 150 held-out matches would give anyway and the rest.

Each replicate's held-out win rate is a proportion over `eval_matches` matches, so even ten replicates of one
identical policy would spread by the binomial standard error sqrt(p (1 - p) / n). The between-seed variance
that exceeds the mean of those per-replicate binomial variances is what differs *between training runs*
(plus whatever the readout adds, which is why the readout matters: [§ 8.14](../docs/08_results.md#which-remedy)).

This is a method-of-moments decomposition, not a model: the binomial term treats the 150 matches as
independent draws, which the fixed match stream of the held-out protocol makes approximately but not exactly
true, and the training term is clipped at zero when the observed variance is smaller than the noise floor.

`--compare WIDER NARROWER` adds a one-sided permutation test of the spread itself (see `spread_test`).

    python scripts/analyse_spread.py results/study_jax results/readout_remedies/jax_on \\
        --compare results/study_jax results/readout_remedies/jax_on --json-out out.json
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ORDER = [("exp1", "CTDE"), ("exp1", "CTE"), ("exp1", "DTE"),
         ("exp2", "CTDE-CAC"), ("exp2", "CTDE-Comm"), ("exp2", "CTDE-VD")]


def decompose(results_dir: Path, matches: int) -> dict[str, object]:
    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    with (results_dir / "per_seed_metrics.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cells[(row["experiment"], row["paradigm"])].append(float(row["eval_win_rate"]))
    arms = {}
    for key in ORDER:
        rates = cells[key]
        observed = statistics.variance(rates)
        binomial = statistics.fmean(p * (1 - p) / matches for p in rates)
        training = max(observed - binomial, 0.0)
        arms[f"{key[0]} {key[1]}"] = {
            "replicates": len(rates),
            "sd_observed": round(observed ** 0.5, 4),
            "sd_binomial": round(binomial ** 0.5, 4),
            "sd_beyond_binomial": round(training ** 0.5, 4),
            "share_of_variance_beyond_binomial": round(training / observed, 3) if observed else 0.0,
        }
    shares = [arm["share_of_variance_beyond_binomial"] for arm in arms.values()]
    return {"results_dir": results_dir.as_posix(), "matches_per_replicate": matches, "arms": arms,
            "mean_sd_observed": round(statistics.fmean(a["sd_observed"] for a in arms.values()), 4),
            "mean_sd_beyond_binomial": round(statistics.fmean(a["sd_beyond_binomial"] for a in arms.values()), 4),
            "mean_share_beyond_binomial": round(statistics.fmean(shares), 3)}


def absolute_deviations(results_dir: Path) -> list[float]:
    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    with (results_dir / "per_seed_metrics.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cells[(row["experiment"], row["paradigm"])].append(float(row["eval_win_rate"]))
    out: list[float] = []
    for key in ORDER:
        centre = statistics.median(cells[key])
        out += [abs(rate - centre) for rate in cells[key]]
    return out


def spread_test(wider: Path, narrower: Path, permutations: int = 20000) -> dict[str, object]:
    """One-sided test that `narrower` spreads less than `wider`, pooled over the six arms.

    Brown-Forsythe's idea -- absolute deviation from each arm's own median -- with the 60 + 60 deviations
    compared by a permutation of the labels, so no normality is assumed. Unpaired by construction, which is
    conservative when the two directories hold the same checkpoints under two readouts.
    """
    import random

    a, b = absolute_deviations(wider), absolute_deviations(narrower)
    observed = statistics.fmean(a) - statistics.fmean(b)
    pool, rng, hits = a + b, random.Random(1), 0
    for _ in range(permutations):
        rng.shuffle(pool)
        if statistics.fmean(pool[:len(a)]) - statistics.fmean(pool[len(a):]) >= observed - 1e-12:
            hits += 1
    return {"wider": wider.as_posix(), "narrower": narrower.as_posix(),
            "mean_abs_deviation": [round(statistics.fmean(a), 4), round(statistics.fmean(b), 4)],
            "permutations": permutations, "one_sided_p": round(hits / permutations, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dirs", nargs="*", type=Path)
    parser.add_argument("--matches", type=int, default=150, help="held-out matches per replicate")
    parser.add_argument("--compare", nargs=2, type=Path, action="append", default=[], metavar=("WIDER", "NARROWER"),
                        help="test that NARROWER spreads less than WIDER; repeatable")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    reports = [decompose(path, args.matches) for path in args.results_dirs]
    print("| Results | mean SD observed | mean SD beyond binomial | mean share of variance beyond binomial |")
    print("|---|---:|---:|---:|")
    for report in reports:
        print(f"| `{report['results_dir']}` | {report['mean_sd_observed']:.3f} | "
              f"{report['mean_sd_beyond_binomial']:.3f} | {report['mean_share_beyond_binomial']:.2f} |")
    tests = [spread_test(wider, narrower) for wider, narrower in args.compare]
    if tests:
        print("\n| Wider | Narrower | mean abs. deviation | one-sided p |")
        print("|---|---|---:|---:|")
        for test in tests:
            print(f"| `{test['wider']}` | `{test['narrower']}` | {test['mean_abs_deviation'][0]:.4f} → "
                  f"{test['mean_abs_deviation'][1]:.4f} | {test['one_sided_p']:.4f} |")
    if args.json_out is not None:
        args.json_out.write_text(json.dumps({"decomposition": reports, "spread_tests": tests}, indent=2),
                                 encoding="utf-8")


if __name__ == "__main__":
    main()
