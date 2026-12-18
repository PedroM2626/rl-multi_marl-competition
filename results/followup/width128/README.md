# width128 | 10 seeds, 500,000 steps per seed

Greedy evaluation with 150 matches per seed and rotating spawns.

| Policy | Mean win rate |
|---|---:|
| CTDE | 55.27% |
| QMIX | 19.73% |
| VDN | 20.00% |

Paired contrasts use the training seed as the unit. Bonferroni threshold is 0.05 / 3.

| Contrast | Difference | Sign-flip p |
|---|---:|---:|
| CTDE vs QMIX | +35.53% | 0.0039 |
| CTDE vs VDN | +35.27% | 0.0020 |
| QMIX vs VDN | -0.27% | 0.9707 |

The comparison is conditional on these opponents. Ten seeds give limited power.
