# mappo | 10 seeds, 500,000 steps per seed

Greedy evaluation with 150 matches per seed and rotating spawns.

| Policy | Mean win rate |
|---|---:|
| CTDE | 32.20% |
| DTE | 28.93% |
| MAPPO | 36.80% |

Paired contrasts use the training seed as the unit. Bonferroni threshold is 0.05 / 3.

| Contrast | Difference | Sign-flip p |
|---|---:|---:|
| CTDE vs DTE | +3.27% | 0.6953 |
| CTDE vs MAPPO | -4.60% | 0.5762 |
| DTE vs MAPPO | -7.87% | 0.1250 |

The comparison is conditional on these opponents. Ten seeds give limited power.
