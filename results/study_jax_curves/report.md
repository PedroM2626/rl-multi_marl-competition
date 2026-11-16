=== JAX replication, valid curve points: study_jax_curves ===

### exp1 — 10 seeds x 150 held-out greedy matches

| Paradigm | Win rate (mean over seeds) | Between-seed SD | Pooled wins | Pooled 95 % CI | Elim./match | Survival (s) | Shots/match | Shots per alive-second | Accuracy |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| CTDE | **0.403** | 0.177 | 605/1500 | [0.379, 0.428] | 2.43 | 21.21 | 99.10 | 1.557 | 0.0338 |
| CTE | **0.219** | 0.155 | 328/1500 | [0.198, 0.240] | 1.98 | 16.00 | 64.97 | 1.354 | 0.0349 |
| DTE | **0.357** | 0.167 | 536/1500 | [0.333, 0.382] | 2.01 | 19.08 | 90.73 | 1.585 | 0.0282 |

Per-seed held-out win rate (each column is an independent replicate):

| Paradigm | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 | seed 6 | seed 7 | seed 8 | seed 9 | seed 10 | best seed? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CTDE | 0.520 | 0.287 | 0.647 | 0.240 | 0.193 | 0.587 | 0.547 | 0.213 | 0.533 | 0.267 | 5/10 |
| CTE | 0.113 | 0.093 | 0.053 | 0.453 | 0.280 | 0.047 | 0.453 | 0.253 | 0.127 | 0.313 | 1/10 |
| DTE | 0.360 | 0.593 | 0.287 | 0.260 | 0.520 | 0.340 | 0.000 | 0.513 | 0.313 | 0.387 | 4/10 |

Pairwise tests at the **seed** level — n = 10 replicates, the independent unit:

| Comparison | Mean per-seed difference | SD | Paired t | p (df=9) | seeds favouring A |
|---|---:|---:|---:|---:|---|
| CTDE vs CTE | +0.185 | 0.286 | +2.04 | 0.072 | 6/10 — not significant |
| CTDE vs DTE | +0.046 | 0.307 | +0.47 | 0.647 | 5/10 — not significant |
| CTE vs DTE | -0.139 | 0.272 | -1.61 | 0.142 | 2/10 — not significant |

Forward power at two-sided alpha = 0.0167 (Bonferroni over three comparisons) and 80 % power — replicates needed to detect the **observed** difference at its observed spread:

| Comparison | Observed difference | SD of difference | Cohen d | Replicates needed |
|---|---:|---:|---:|---:|
| CTDE vs CTE | +0.185 | 0.286 | +0.646 | ~28 |
| CTDE vs DTE | +0.046 | 0.307 | +0.150 | ~469 |
| CTE vs DTE | -0.139 | 0.272 | -0.509 | ~44 |

Friedman test over 10 replicates (the three arms are coupled inside a match, so the replicate's ranking is the observation): chi2 = 2.600, df = 2, p = 0.273. Mean rank (1 = best): CTDE 1.90, CTE 2.40, DTE 1.70

| Comparison | Mean per-seed difference | Exact sign-flip p | Bonferroni (alpha=0.0167) |
|---|---:|---:|---|
| CTDE vs CTE | +0.185 | 0.078 | not significant |
| CTDE vs DTE | +0.046 | 0.645 | not significant |
| CTE vs DTE | -0.139 | 0.133 | not significant |

Secondary metrics, mean over replicates with a 95 % bootstrap interval (10,000 resamples of the replicates):

| Paradigm | Elim./match | Survival (s) | Shots/match | Accuracy |
|---|---|---|---|---|
| CTDE | 2.43 [1.64, 3.26] | 21.2 [17.0, 25.6] | 99.1 [70.2, 130.3] | 0.0338 [0.0185, 0.0533] |
| CTE | 1.98 [1.29, 2.70] | 16.0 [13.3, 18.9] | 65.0 [48.5, 81.6] | 0.0349 [0.0212, 0.0495] |
| DTE | 2.01 [1.18, 2.91] | 19.1 [13.4, 24.9] | 90.7 [59.7, 121.3] | 0.0282 [0.0116, 0.0504] |

Pairwise Fisher exact tests on pooled held-out wins (**match-level, anti-conservative**):

| Comparison | Wins / matches | Odds | p (two-sided) | Bonferroni (alpha=0.0167) |
|---|---|---:|---:|---|
| CTDE vs CTE | 605/1500 vs 328/1500 | 2.42 | 0.0000 | **significant** |
| CTDE vs DTE | 605/1500 vs 536/1500 | 1.22 | 0.0105 | **significant** |
| CTE vs DTE | 328/1500 vs 536/1500 | 0.50 | 0.0000 | **significant** |

### exp2 — 10 seeds x 150 held-out greedy matches

| Paradigm | Win rate (mean over seeds) | Between-seed SD | Pooled wins | Pooled 95 % CI | Elim./match | Survival (s) | Shots/match | Shots per alive-second | Accuracy |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| CTDE-CAC | **0.271** | 0.178 | 406/1500 | [0.249, 0.294] | 1.88 | 20.01 | 65.96 | 1.099 | 0.0290 |
| CTDE-Comm | **0.447** | 0.224 | 670/1500 | [0.422, 0.472] | 2.53 | 20.47 | 93.22 | 1.518 | 0.0335 |
| CTDE-VD | **0.255** | 0.186 | 383/1500 | [0.234, 0.278] | 1.85 | 17.80 | 61.35 | 1.149 | 0.0389 |

Per-seed held-out win rate (each column is an independent replicate):

| Paradigm | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 | seed 6 | seed 7 | seed 8 | seed 9 | seed 10 | best seed? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CTDE-CAC | 0.273 | 0.140 | 0.287 | 0.180 | 0.553 | 0.080 | 0.120 | 0.613 | 0.213 | 0.247 | 2/10 |
| CTDE-Comm | 0.520 | 0.700 | 0.507 | 0.300 | 0.213 | 0.853 | 0.307 | 0.193 | 0.600 | 0.273 | 5/10 |
| CTDE-VD | 0.180 | 0.013 | 0.193 | 0.507 | 0.220 | 0.060 | 0.567 | 0.193 | 0.180 | 0.440 | 3/10 |

Pairwise tests at the **seed** level — n = 10 replicates, the independent unit:

| Comparison | Mean per-seed difference | SD | Paired t | p (df=9) | seeds favouring A |
|---|---:|---:|---:|---:|---|
| CTDE-CAC vs CTDE-Comm | -0.176 | 0.366 | -1.52 | 0.162 | 2/10 — not significant |
| CTDE-CAC vs CTDE-VD | +0.015 | 0.272 | +0.18 | 0.862 | 7/10 — not significant |
| CTDE-Comm vs CTDE-VD | +0.191 | 0.375 | +1.61 | 0.141 | 5/10 — not significant |

Forward power at two-sided alpha = 0.0167 (Bonferroni over three comparisons) and 80 % power — replicates needed to detect the **observed** difference at its observed spread:

| Comparison | Observed difference | SD of difference | Cohen d | Replicates needed |
|---|---:|---:|---:|---:|
| CTDE-CAC vs CTDE-Comm | -0.176 | 0.366 | -0.481 | ~48 |
| CTDE-CAC vs CTDE-VD | +0.015 | 0.272 | +0.056 | ~3287 |
| CTDE-Comm vs CTDE-VD | +0.191 | 0.375 | +0.511 | ~43 |

Friedman test over 10 replicates (the three arms are coupled inside a match, so the replicate's ranking is the observation): chi2 = 2.000, df = 2, p = 0.368. Mean rank (1 = best): CTDE-CAC 2.10, CTDE-Comm 1.65, CTDE-VD 2.25

| Comparison | Mean per-seed difference | Exact sign-flip p | Bonferroni (alpha=0.0167) |
|---|---:|---:|---|
| CTDE-CAC vs CTDE-Comm | -0.176 | 0.162 | not significant |
| CTDE-CAC vs CTDE-VD | +0.015 | 0.850 | not significant |
| CTDE-Comm vs CTDE-VD | +0.191 | 0.148 | not significant |

Secondary metrics, mean over replicates with a 95 % bootstrap interval (10,000 resamples of the replicates):

| Paradigm | Elim./match | Survival (s) | Shots/match | Accuracy |
|---|---|---|---|---|
| CTDE-CAC | 1.88 [1.07, 2.69] | 20.0 [14.0, 29.2] | 66.0 [40.3, 89.6] | 0.0290 [0.0189, 0.0407] |
| CTDE-Comm | 2.53 [1.72, 3.43] | 20.5 [14.2, 29.9] | 93.2 [75.8, 110.3] | 0.0335 [0.0185, 0.0503] |
| CTDE-VD | 1.85 [1.03, 2.69] | 17.8 [14.4, 22.6] | 61.3 [38.8, 82.7] | 0.0389 [0.0206, 0.0642] |

Pairwise Fisher exact tests on pooled held-out wins (**match-level, anti-conservative**):

| Comparison | Wins / matches | Odds | p (two-sided) | Bonferroni (alpha=0.0167) |
|---|---|---:|---:|---|
| CTDE-CAC vs CTDE-Comm | 406/1500 vs 670/1500 | 0.46 | 0.0000 | **significant** |
| CTDE-CAC vs CTDE-VD | 406/1500 vs 383/1500 | 1.08 | 0.3616 | not significant |
| CTDE-Comm vs CTDE-VD | 670/1500 vs 383/1500 | 2.35 | 0.0000 | **significant** |

### study_jax_curves vs control, paired on seed (10 shared seeds per arm)

| experiment | paradigm | control | arm | paired diff | t | p | seeds below control | survival (control -> arm) | elim./match | shots/match | shots per alive-second |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| exp1 | CTDE | 0.397 | 0.403 | +0.007 | +0.40 | 0.699 | 2/10 | 19.1 -> 21.2s | 2.43 -> 2.43 | 88 -> 99 | 1.54 -> 1.56 |
| exp1 | CTE | 0.265 | 0.219 | -0.046 | -1.04 | 0.325 | 4/10 | 16.1 -> 16.0s | 2.15 -> 1.98 | 71 -> 65 | 1.47 -> 1.35 |
| exp1 | DTE | 0.321 | 0.357 | +0.037 | +1.19 | 0.266 | 1/10 | 17.0 -> 19.1s | 1.91 -> 2.01 | 70 -> 91 | 1.36 -> 1.59 |
| exp2 | CTDE-CAC | 0.234 | 0.271 | +0.037 | +1.53 | 0.160 | 0/10 | 19.1 -> 20.0s | 1.82 -> 1.88 | 61 -> 66 | 1.07 -> 1.10 |
| exp2 | CTDE-Comm | 0.474 | 0.447 | -0.027 | -1.65 | 0.133 | 3/10 | 20.9 -> 20.5s | 2.60 -> 2.53 | 89 -> 93 | 1.42 -> 1.52 |
| exp2 | CTDE-VD | 0.261 | 0.255 | -0.006 | -0.41 | 0.692 | 1/10 | 17.9 -> 17.8s | 1.85 -> 1.85 | 71 -> 61 | 1.33 -> 1.15 |

wrote D:\rl-multi_marl-competition\results\study_jax_curves\coupled_tests.json
