"""Paired two-sided t-test planning on the cycled readout (three contrasts per experiment)."""
import csv
from itertools import combinations
from pathlib import Path
from statistics import stdev
from scipy.stats import nct, t

ROOT = Path(__file__).resolve().parents[1]


def required(sd, effect):
    def power(n):
        threshold = t.isf(.05 / 6, n - 1)
        shift = effect * n ** .5 / sd
        return nct.sf(threshold, n - 1, shift) + nct.cdf(-threshold, n - 1, shift)

    lo, hi = 1, 2
    while power(hi) < .8:
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if power(mid) >= .8:
            hi = mid
        else:
            lo = mid
    return hi


if __name__ == "__main__":
    arms = {}
    with (ROOT / "results/readout_remedies/study_cycled/per_seed_metrics.csv").open() as f:
        for r in csv.DictReader(f):
            arms.setdefault(r["experiment"], {}).setdefault(r["paradigm"], {})[r["seed"]] = float(r["eval_win_rate"])
    print("| Experiment | Contrast | Paired SD | 5 pp | 10 pp |")
    print("|---|---|---:|---:|---:|")
    for exp, data in sorted(arms.items()):
        for a, b in combinations(sorted(data), 2):
            assert data[a].keys() == data[b].keys() and len(data[a]) == 10
            sd = stdev(data[a][seed] - data[b][seed] for seed in data[a])
            print(f"| {exp} | {a} vs {b} | {sd:.4f} | {required(sd, .05)} | {required(sd, .10)} |")
