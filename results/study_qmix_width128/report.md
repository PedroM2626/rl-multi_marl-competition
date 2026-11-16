=== QMIX / VDN / CTDE, every arm at width 128: study_qmix_width128 ===

### exp3 — 10 seeds x 150 held-out greedy matches

| Paradigm | Win rate (mean over seeds) | Between-seed SD | Pooled wins | Pooled 95 % CI | Elim./match | Survival (s) | Shots/match | Shots per alive-second | Accuracy |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| CTDE | **0.609** | 0.212 | 914/1500 | [0.584, 0.634] | 3.85 | 26.93 | 104.37 | 1.292 | 0.0568 |
| QMIX | **0.172** | 0.126 | 258/1500 | [0.154, 0.192] | 0.92 | 25.55 | 56.10 | 0.732 | 0.0297 |
| VDN | **0.197** | 0.177 | 295/1500 | [0.177, 0.218] | 1.11 | 21.44 | 42.14 | 0.655 | 0.0303 |

Per-seed held-out win rate (each column is an independent replicate):

| Paradigm | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 | seed 6 | seed 7 | seed 8 | seed 9 | seed 10 | best seed? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CTDE | 0.587 | 0.853 | 0.560 | 0.693 | 0.280 | 0.613 | 0.353 | 0.427 | 0.873 | 0.853 | 8/10 |
| QMIX | 0.407 | 0.007 | 0.320 | 0.173 | 0.187 | 0.253 | 0.093 | 0.153 | 0.027 | 0.100 | 0/10 |
| VDN | 0.007 | 0.140 | 0.120 | 0.127 | 0.393 | 0.127 | 0.527 | 0.400 | 0.093 | 0.033 | 2/10 |

Pairwise tests at the **seed** level — n = 10 replicates, the independent unit:

| Comparison | Mean per-seed difference | SD | Paired t | p (df=9) | seeds favouring A |
|---|---:|---:|---:|---:|---|
| CTDE vs QMIX | +0.437 | 0.285 | +4.86 | 0.001 | 10/10 — **significant** |
| CTDE vs VDN | +0.413 | 0.368 | +3.55 | 0.006 | 8/10 — **significant** |
| QMIX vs VDN | -0.025 | 0.243 | -0.32 | 0.755 | 5/10 — not significant |

Forward power at two-sided alpha = 0.0167 (Bonferroni over three comparisons) and 80 % power — replicates needed to detect the **observed** difference at its observed spread:

| Comparison | Observed difference | SD of difference | Cohen d | Replicates needed |
|---|---:|---:|---:|---:|
| CTDE vs QMIX | +0.437 | 0.285 | +1.536 | ~7 |
| CTDE vs VDN | +0.413 | 0.368 | +1.122 | ~11 |
| QMIX vs VDN | -0.025 | 0.243 | -0.102 | ~1016 |

Friedman test over 10 replicates (the three arms are coupled inside a match, so the replicate's ranking is the observation): chi2 = 9.800, df = 2, p = 0.007. Mean rank (1 = best): CTDE 1.20, QMIX 2.50, VDN 2.30

| Comparison | Mean per-seed difference | Exact sign-flip p | Bonferroni (alpha=0.0167) |
|---|---:|---:|---|
| CTDE vs QMIX | +0.437 | 0.002 | **significant** |
| CTDE vs VDN | +0.413 | 0.014 | **significant** |
| QMIX vs VDN | -0.025 | 0.750 | not significant |

Secondary metrics, mean over replicates with a 95 % bootstrap interval (10,000 resamples of the replicates):

| Paradigm | Elim./match | Survival (s) | Shots/match | Accuracy |
|---|---|---|---|---|
| CTDE | 3.85 [3.16, 4.48] | 26.9 [17.1, 39.1] | 104.4 [67.4, 149.4] | 0.0568 [0.0354, 0.0799] |
| QMIX | 0.92 [0.60, 1.28] | 25.6 [14.9, 39.5] | 56.1 [25.9, 100.6] | 0.0297 [0.0169, 0.0448] |
| VDN | 1.11 [0.75, 1.46] | 21.4 [12.7, 31.4] | 42.1 [28.7, 57.5] | 0.0303 [0.0194, 0.0429] |

Pairwise Fisher exact tests on pooled held-out wins (**match-level, anti-conservative**):

| Comparison | Wins / matches | Odds | p (two-sided) | Bonferroni (alpha=0.0167) |
|---|---|---:|---:|---|
| CTDE vs QMIX | 914/1500 vs 258/1500 | 7.51 | 0.0000 | **significant** |
| CTDE vs VDN | 914/1500 vs 295/1500 | 6.37 | 0.0000 | **significant** |
| QMIX vs VDN | 258/1500 vs 295/1500 | 0.85 | 0.0900 | not significant |

### study_qmix_width128 vs control, paired on seed (10 shared seeds per arm)

| experiment | paradigm | control | arm | paired diff | t | p | seeds below control | survival (control -> arm) | elim./match | shots/match | shots per alive-second |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| exp3 | CTDE | 0.498 | 0.609 | +0.111 | +0.78 | 0.454 | 4/10 | 31.6 -> 26.9s | 3.11 -> 3.85 | 99 -> 104 | 1.04 -> 1.29 |
| exp3 | QMIX | 0.233 | 0.172 | -0.061 | -0.76 | 0.467 | 6/10 | 38.7 -> 25.6s | 0.89 -> 0.92 | 39 -> 56 | 0.33 -> 0.73 |
| exp3 | VDN | 0.213 | 0.197 | -0.017 | -0.18 | 0.858 | 6/10 | 32.4 -> 21.4s | 1.20 -> 1.11 | 53 -> 42 | 0.55 -> 0.66 |

wrote D:\rl-multi_marl-competition\results\study_qmix_width128\coupled_tests.json
