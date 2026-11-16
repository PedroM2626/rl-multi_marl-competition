=== QMIX / VDN / CTDE, total parameters matched to 74506: study_qmix_matched ===

### exp3 — 10 seeds x 150 held-out greedy matches

| Paradigm | Win rate (mean over seeds) | Between-seed SD | Pooled wins | Pooled 95 % CI | Elim./match | Survival (s) | Shots/match | Shots per alive-second | Accuracy |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| CTDE | **0.498** | 0.270 | 747/1500 | [0.473, 0.523] | 3.11 | 31.60 | 98.92 | 1.044 | 0.1394 |
| QMIX | **0.233** | 0.166 | 350/1500 | [0.213, 0.255] | 0.89 | 38.72 | 38.82 | 0.334 | 0.0358 |
| VDN | **0.213** | 0.142 | 320/1500 | [0.193, 0.235] | 1.20 | 32.37 | 53.24 | 0.548 | 0.0291 |

Per-seed held-out win rate (each column is an independent replicate):

| Paradigm | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 | seed 6 | seed 7 | seed 8 | seed 9 | seed 10 | best seed? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CTDE | 0.360 | 0.100 | 0.520 | 0.693 | 0.667 | 0.640 | 0.713 | 0.807 | 0.000 | 0.480 | 7/10 |
| QMIX | 0.187 | 0.487 | 0.253 | 0.233 | 0.207 | 0.047 | 0.160 | 0.033 | 0.547 | 0.180 | 2/10 |
| VDN | 0.447 | 0.207 | 0.213 | 0.047 | 0.060 | 0.313 | 0.093 | 0.153 | 0.427 | 0.173 | 1/10 |

Pairwise tests at the **seed** level — n = 10 replicates, the independent unit:

| Comparison | Mean per-seed difference | SD | Paired t | p (df=9) | seeds favouring A |
|---|---:|---:|---:|---:|---|
| CTDE vs QMIX | +0.265 | 0.424 | +1.97 | 0.080 | 8/10 — not significant |
| CTDE vs VDN | +0.285 | 0.378 | +2.38 | 0.041 | 7/10 — nominal only |
| QMIX vs VDN | +0.020 | 0.184 | +0.34 | 0.739 | 7/10 — not significant |

Forward power at two-sided alpha = 0.0167 (Bonferroni over three comparisons) and 80 % power — replicates needed to detect the **observed** difference at its observed spread:

| Comparison | Observed difference | SD of difference | Cohen d | Replicates needed |
|---|---:|---:|---:|---:|
| CTDE vs QMIX | +0.265 | 0.424 | +0.624 | ~30 |
| CTDE vs VDN | +0.285 | 0.378 | +0.754 | ~22 |
| QMIX vs VDN | +0.020 | 0.184 | +0.109 | ~887 |

Friedman test over 10 replicates (the three arms are coupled inside a match, so the replicate's ranking is the observation): chi2 = 4.200, df = 2, p = 0.122. Mean rank (1 = best): CTDE 1.50, QMIX 2.10, VDN 2.40

| Comparison | Mean per-seed difference | Exact sign-flip p | Bonferroni (alpha=0.0167) |
|---|---:|---:|---|
| CTDE vs QMIX | +0.265 | 0.084 | not significant |
| CTDE vs VDN | +0.285 | 0.045 | nominal only |
| QMIX vs VDN | +0.020 | 0.732 | not significant |

Secondary metrics, mean over replicates with a 95 % bootstrap interval (10,000 resamples of the replicates):

| Paradigm | Elim./match | Survival (s) | Shots/match | Accuracy |
|---|---|---|---|---|
| CTDE | 3.11 [1.96, 4.11] | 31.6 [20.8, 44.6] | 98.9 [54.7, 144.6] | 0.1394 [0.0320, 0.3370] |
| QMIX | 0.89 [0.41, 1.45] | 38.7 [25.1, 53.4] | 38.8 [22.7, 57.8] | 0.0358 [0.0126, 0.0673] |
| VDN | 1.20 [0.95, 1.46] | 32.4 [21.0, 45.8] | 53.2 [34.4, 76.8] | 0.0291 [0.0213, 0.0368] |

Pairwise Fisher exact tests on pooled held-out wins (**match-level, anti-conservative**):

| Comparison | Wins / matches | Odds | p (two-sided) | Bonferroni (alpha=0.0167) |
|---|---|---:|---:|---|
| CTDE vs QMIX | 747/1500 vs 350/1500 | 3.26 | 0.0000 | **significant** |
| CTDE vs VDN | 747/1500 vs 320/1500 | 3.66 | 0.0000 | **significant** |
| QMIX vs VDN | 350/1500 vs 320/1500 | 1.12 | 0.2036 | not significant |

wrote D:\rl-multi_marl-competition\results\study_qmix_matched\coupled_tests.json
