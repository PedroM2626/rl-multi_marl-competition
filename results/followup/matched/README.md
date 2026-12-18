# matched | 10 seeds, 500,000 steps per seed

Greedy evaluation with 150 matches per seed and rotating spawns.

| Policy | Mean win rate |
|---|---:|
| CTDE | 54.00% |
| QMIX | 21.53% |
| VDN | 22.20% |

Paired contrasts use the training seed as the unit. Bonferroni threshold is 0.05 / 3.

| Contrast | Difference | Sign-flip p |
|---|---:|---:|
| CTDE vs QMIX | +32.47% | 0.0059 |
| CTDE vs VDN | +31.80% | 0.0117 |
| QMIX vs VDN | -0.67% | 0.9160 |

The comparison is conditional on these opponents. Ten seeds give limited power.
