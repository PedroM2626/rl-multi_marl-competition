# 13. Corrected value factorisation, MAPPO and league training

## Abstract

We reanalysed two three-arm experiments using the same ten training seeds per experiment and 150 greedy matches per seed. Cycling spawn positions during evaluation reduced the mean between-seed standard deviation of win rates from 0.178 to 0.101 [in the published checkpoint population](08_results.md#which-remedy). Precision still varies substantially by contrast. With the paired differences observed under cycling, detecting a five-percentage-point difference at 80% power would require approximately 76 to 345 seeds. A six-run screen selected a shared learning rate for QMIX and VDN. CTDE led both methods at both capacity settings. MAPPO had the highest mean in a separate three-way comparison, with no significant pairwise differences. A six-generation league evaluated progress against frozen opponents.

## Methods and precision

The experimental unit is a training seed. Each difference pairs two policies evaluated in the same three-way match population. We used the sample standard deviation of the ten differences in [the cycled record](../results/readout_remedies/study_cycled/per_seed_metrics.csv). For each target effect we found the smallest integer sample size giving 80% power under a two-sided paired t test, using a noncentral t distribution with n − 1 degrees of freedom and noncentrality √n × effect / SD. Bonferroni allocates 0.05 / 3 within each experiment. Run `python scripts/power_cycled.py` to reproduce the table. Entries are total paired seeds including any existing seeds that qualify under the same protocol.

| Experiment | Contrast | Paired SD | 5 pp | 10 pp |
|---|---|---:|---:|---:|
| exp1 | CTDE vs CTE | 0.1886 | 152 | 41 |
| exp1 | CTDE vs DTE | 0.2854 | 345 | 89 |
| exp1 | CTE vs DTE | 0.1659 | 119 | 32 |
| exp2 | CTDE-CAC vs CTDE-Comm | 0.1449 | 91 | 25 |
| exp2 | CTDE-CAC vs CTDE-VD | 0.1320 | 76 | 22 |
| exp2 | CTDE-Comm vs CTDE-VD | 0.1398 | 85 | 24 |

These planning estimates assume independent seeds, approximate normality of paired differences and the same opponent population. Ten observations give uncertain SD estimates. The calculation does not guarantee the power of the exact sign-flip test in the study report. Additional matches reduce evaluation noise but cannot replace training seeds. The table cannot be transferred directly to the new algorithms.

## Corrected comparison and learning-rate selection

[The original comparison](08_results.md#qmix-benchmark) predates [A-61](11_code_audit.md#qmix-and-vdn-targets-used-the-current-mask-and-treated-timeouts-as-terminal) and [A-64](11_code_audit.md#timeout-bootstrap). In the follow-up, factorised teams use the next alive mask and post-action features to bootstrap surviving teams. We changed spawn cycling during training and evaluation as well. This design cannot isolate any single fix.

For each shared rate, seeds 101–103 trained for 20,000 steps at width 128. Each seed contributed 30 held-out matches. We maximised the mean of the six QMIX and VDN seed-level win rates, preferring the original rate on a tie.

| Rate | QMIX wins | VDN wins | Mean win rate |
|---|---:|---:|---:|
| [0.00050](../results/followup/validation_0.0005/per_seed_metrics.csv) | 13/90 | 23/90 | 20.0% |
| [0.00025](../results/followup/validation_0.00025/per_seed_metrics.csv) | 6/90 | 33/90 | 21.7% |

The selected rate of 0.00025 improved the combined criterion while QMIX alone won fewer games. This narrow screen provides no evidence that either rate is optimal. The full runs used independent seeds 1–10, 500,000 steps, and 150 final matches each. One arm targets 74,506 trainable parameters and the other sets all widths to 128. The exploratory MAPPO comparison uses the same budget against DTE and CTDE. This implementation shares a local actor, uses a global critic and team-summed rewards, and computes GAE separately for each agent with its own termination mask. It retains the arena's PPO optimiser and last-value estimate for surviving agents. A 1,500-step integration run verified that all three arms train, save and evaluate.

## Full-budget comparisons

Each row summarises ten seeds. We averaged the 150-match greedy win rates across seeds and tested paired seed differences with exact two-sided sign flips. Within each row the Bonferroni threshold is 0.05 / 3. The p-values follow the policy order A, B, C shown in that row.

| Setting | A | B | C | A vs B | A vs C | B vs C |
|---|---:|---:|---:|---:|---:|---:|
| [Parameter target 74,506](../results/followup/matched/README.md) | CTDE 54.00% | QMIX 21.53% | VDN 22.20% | 0.0059 | 0.0117 | 0.9160 |
| [Width 128](../results/followup/width128/README.md) | CTDE 55.27% | QMIX 19.73% | VDN 20.00% | 0.0039 | 0.0020 | 0.9707 |
| [MAPPO comparison](../results/followup/mappo/README.md) | CTDE 32.20% | DTE 28.93% | MAPPO 36.80% | 0.6953 | 0.5762 | 0.1250 |

CTDE led QMIX and VDN by 31.80–35.53 percentage points. All four contrasts passed the within-setting threshold. Neither setting distinguished QMIX from VDN. MAPPO led CTDE by 4.60 points and DTE by 7.87 points, but neither difference was significant. The opponent sets differ, so ranking all five methods by these percentages would confound policy and opponent strength. Draws account for win rates summing to less than 100% apart from rounding.

## League

The [pilot](../results/followup/pilot/blocks.json) trained three generations with one match per learner block, seed 42, and three frozen-opponent matches per main policy per generation. Its [readout](../results/followup/pilot/evaluation.json) validates the pipeline only. The [offline dashboard](dashboard.html) also shows the corrected historical JAX curves and win rates conditional on each co-participant in the 30,000-match pool.

The completed campaign used ten seeds and six generations, targeting 500,000 focal steps per main policy and finishing each match. Exploiters branch after generations two and four. Each block reloads weights and starts new optimiser and replay state. Every generation evaluates each main policy greedily against the other two initial policies for 150 matches with cycling. Ratings reflect changing opponents. The frozen evaluation measures progress against the founders only. Missing matchups and three-team interactions limit interpretation of the pairwise Nash approximation. The simulator occasionally ignores zero-length shots, including in the long runs. Their effect has not been isolated.

### Progress against frozen founders

Each cell is the mean over ten seeds, with 150 matches per policy and seed at each generation. The three columns use different opponents. For example, the CTDE learner faced the original QMIX and VDN policies. Each founder stayed fixed throughout evaluation. These rates do not sum to a shared total.

| Generation | CTDE | QMIX | VDN |
|---:|---:|---:|---:|
| 1 | 51.80% | 57.00% | 56.07% |
| 2 | 54.40% | 62.13% | 47.73% |
| 3 | 66.07% | 54.73% | 55.80% |
| 4 | 60.07% | 65.47% | 51.67% |
| 5 | 62.13% | 67.20% | 54.27% |
| 6 | 66.93% | 63.33% | 46.93% |

From generation 1 to 6, CTDE gained 15.13 percentage points, QMIX gained 6.33 and VDN lost 9.13. These descriptive changes do not establish a causal benefit of league training. That would require a matched training control. The [aggregate](../results/followup/league/founder_eval.csv) comes from the individual seed records, including [seed 1](../results/followup/league/seed1/evaluation.json). Across all seeds the league completed 240 learner blocks and 27,000 evaluation matches.

## Reproduction and availability

The host campaigns use Python 3.10.11, NumPy 1.26.4, JAX 0.4.38 and the native Rust extension. For a separate headless verification environment use Python 3.10, the pins in `ctde_arena/requirements.txt` excluding Ursina, and `requirements-pettingzoo.txt`. A host check with NumPy 2.2.6 passed the official parallel API and seed tests. The Docker image and the host both passed a 110-step PPO check with MLflow metrics at steps 51, 102 and 110. All three actors changed, and all restored actor and critic tensors matched the saved arrays.

```sh
python scripts/check_runtime.py
python scripts/run_followup.py --jobs 3
python scripts/run_league_study.py
python scripts/collect_followup.py --require-all
python scripts/build_dashboard.py
python scripts/check_pettingzoo.py
docker build -t ctde-arena -f ctde_arena/Dockerfile .
docker run --rm ctde-arena python scripts/smoke_training.py
```

The [published release](https://github.com/PedroM2626/rl-multi_marl-competition/commit/4190325) contains the aggregate comparisons, per-seed metrics, curves and league records. A fresh clone can rebuild the dashboard directly with `python scripts/build_dashboard.py`. The training and collection commands above are for regenerating the data.

The launchers use separate directories under `data/runs_followup/` and resume at completed seeds. Keep this local directory for generation weights and raw logs. The collector publishes only complete groups under `results/followup/`. The historical cohorts remain unchanged. Consult the [experimental protocol](07_experimental_protocol.md), [validity discussion](10_threats_to_validity.md) and [references](12_glossary_and_references.md) alongside these results.
