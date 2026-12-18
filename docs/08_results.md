# 8. Results

All numbers in this chapter are recomputed from artefacts in the repository, by scripts rather than by
hand. The mapping from section to command is in
[§ Reproducing the numbers](README.md#reproducing-the-numbers); the ones this chapter depends on are
`scripts/report_study.py` (every study table, the paired *t* and Fisher tests, and the forward-power
table), `scripts/plot_study.py` `scripts/random_baseline.py`
([§ 8.9](#random-baseline)), `scripts/run_cross_arena.py` + `scripts/report_cross_arena.py`
([§ 8.10](#cross-arena)), `scripts/run_absolute_eval.py` ([§ 8.11](#absolute-strength)),
`scripts/run_study.py` again for the arena-v2 and ablation campaigns ([§ 8.12](#arena-v2),
[§ 8.13](#ablations)) and `scripts/report_study.py --compare-to` for the paired arm tables. The
leave-one-out table in [§ 8.1](#leave-one-out) calls
`report_study.paired_t` on the same per-seed matrix with one replicate dropped, so it is not a second
statistics implementation.

The chapter has two halves, and they are **not** interchangeable:

* **[§ 8.1 Replicated study](#replicated-study)** — 10 independent replicates per experiment at 500,000
  steps, measured by held-out greedy evaluation of the final policy, produced under the corrected heading
  controller with the paradigm-to-slot assignment rotated across seeds. This is the primary evidence.
* **[§ 8.2 Historical single-seed runs](#historical-single-seed-runs)** — the two 100,000-step runs the
  repository originally shipped: one seed, measured during training, under the defective control law
  [A-1](11_code_audit.md#turn-control-defect) before it was fixed. Kept because those artefacts are what
  `data/` contains, and because the study **contradicts** their headline conclusion — which is the most
  important result in this document.

---

## 8.1 Replicated study <a name="replicated-study"></a>

### Design

| | |
|---|---|
| Replicates | 10 seeds × 2 experiments = 20 runs, all completed, no failures |
| Budget per replicate | 500,000 environment steps (5× the historical runs, half of the superseded 5-seed study) |
| Seeds | 1–10, controlling the `random`, NumPy and Torch streams |
| Slot rotation | `paradigm_rotation = seed % 3`, so each paradigm occupies each team slot 6 or 7 times across the 20 runs (observed: rotation 0 × 6, 1 × 8, 2 × 6) |
| Initialisation | fresh — `ARENA_DATA_DIR` isolates each run, so no checkpoint warm-start |
| Training-time metric records | every 100 matches; 87,863 training matches played in total |
| Held-out evaluation | 150 greedy matches on the final policy, plus 60 at each of 25/50/75/100 % |
| Evaluation conditions | `domain_randomization=False`, `set_rl_training(False)`, separate simulation instance |
| Trials per paradigm | 1,500 held-out matches (10 seeds × 150) |
| Wall clock | 117.5 min for all 20 replicates, run concurrently on 32 cores |
| Cost | 31.5 CPU-hours training + 4.7 h evaluation = **36.2 CPU-hours** |
| Throughput | 82.6–92.9 steps/s per process under 20-way load (368 steps/s alone) |

The budget was halved from the superseded 5-seed study in order to double the number of independent
replicates at a slightly lower total cost; with a between-seed SD near 0.2 and a per-seed standard error of
only ~0.04, replicate count is the binding constraint, not step count. That decision is revisited in
[§ 8.1 Power](#power-analysis) — at the effect sizes actually observed, neither lever is close to enough.

Held-out win rate is the response variable throughout. The training-time running average appears only in
[§ 8.2](#historical-single-seed-runs).

### Experiment 1 — CTE vs DTE vs CTDE

| Paradigm | Mean win rate over seeds | Between-seed SD | Pooled wins | Pooled 95 % CI | Elim./match | Survival (s) | Shots/match | Shots per alive-second | Accuracy |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **DTE** | **0.381** | 0.191 | 571/1500 | [0.356, 0.406] | 1.95 | 24.98 | 105.2 | 1.404 | 2.71 % |
| CTDE | 0.326 | 0.187 | 489/1500 | [0.303, 0.350] | 1.97 | 18.37 | 101.2 | 1.835 | 2.65 % |
| CTE | 0.252 | 0.122 | 378/1500 | [0.231, 0.275] | 2.22 | 22.69 | 121.7 | 1.788 | 3.59 % |

Per-seed held-out win rate — each column is one independent replicate:

| Paradigm | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | s10 | best in |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DTE | 0.153 | 0.527 | 0.280 | 0.187 | 0.533 | **0.760** | 0.180 | 0.400 | 0.407 | 0.380 | 6/10 |
| CTDE | **0.607** | 0.220 | **0.607** | 0.280 | 0.247 | **0.000** | 0.407 | 0.180 | 0.347 | 0.367 | 3/10 |
| CTE | 0.207 | 0.240 | 0.107 | **0.533** | 0.207 | 0.213 | 0.393 | 0.173 | 0.227 | 0.220 | 1/10 |

Seed-level paired tests (n = 10 replicates; the seed is the independent unit):

| Comparison | Mean per-seed difference | SD of difference | Paired *t* | *p* (df = 9) | Verdict |
|---|---:|---:|---:|---:|---|
| CTDE vs CTE | +0.074 | 0.236 | +0.99 | 0.348 | not significant |
| CTDE vs DTE | −0.055 | 0.357 | −0.48 | 0.640 | not significant |
| CTE vs DTE | −0.129 | 0.265 | −1.54 | 0.158 | not significant |

Match-level Fisher exact tests on the pooled 1,500 held-out matches per paradigm:

| Comparison | Wins / matches | Odds ratio | *p* (two-sided) |
|---|---|---:|---:|
| CTDE vs CTE | 489/1500 vs 378/1500 | 1.44 | 9 × 10⁻⁶ |
| CTDE vs DTE | 489/1500 vs 571/1500 | 0.79 | 0.0020 |
| CTE vs DTE | 378/1500 vs 571/1500 | 0.55 | < 10⁻⁴ |

> **The two test levels still disagree completely, and the seed-level one is the correct one.** Treating
> 1,500 matches as independent trials makes every exp-1 comparison significant; treating the 10 replicates
> as the independent unit makes none of them significant. Doubling the replicate count and adding slot
> rotation did not change that — it changed the *estimates*, not the *variance structure*. Matches within a
> replicate are not independent draws: they are played by one frozen policy against two others from the same
> run, sharing that run's initialisation, geometry stream and opponent dynamics. The match-level *p* values
> are anti-conservative and are shown only to make the size of that assumption visible.

### Experiment 2 — CTDE-VD vs CTDE-CAC vs CTDE-Comm

| Paradigm | Mean win rate over seeds | Between-seed SD | Pooled wins | Pooled 95 % CI | Elim./match | Survival (s) | Shots/match | Shots per alive-second | Accuracy |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **CTDE-VD** | **0.367** | 0.171 | 551/1500 | [0.343, 0.392] | 1.97 | 23.08 | 92.8 | 1.340 | 3.01 % |
| CTDE-Comm | 0.331 | 0.218 | 496/1500 | [0.307, 0.355] | 2.18 | 19.23 | 111.6 | 1.935 | 2.40 % |
| CTDE-CAC | 0.282 | 0.182 | 423/1500 | [0.260, 0.305] | 1.98 | 21.47 | 112.3 | 1.744 | 2.35 % |

Per-seed held-out win rate:

| Paradigm | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | s10 | best in |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CTDE-VD | 0.387 | 0.367 | 0.153 | **0.547** | 0.220 | 0.153 | 0.373 | 0.273 | **0.613** | **0.587** | 5/10 |
| CTDE-Comm | 0.253 | 0.253 | **0.553** | 0.173 | 0.153 | **0.767** | **0.580** | 0.193 | 0.187 | 0.193 | 3/10 |
| CTDE-CAC | 0.340 | 0.333 | 0.280 | 0.220 | **0.620** | 0.067 | 0.047 | **0.520** | 0.187 | 0.207 | 2/10 |

Seed-level paired tests:

| Comparison | Mean per-seed difference | SD | Paired *t* | *p* (df = 9) | Verdict |
|---|---:|---:|---:|---:|---|
| CTDE-CAC vs CTDE-Comm | −0.049 | 0.360 | −0.43 | 0.679 | not significant |
| CTDE-CAC vs CTDE-VD | −0.085 | 0.282 | −0.96 | 0.363 | not significant |
| CTDE-Comm vs CTDE-VD | −0.037 | 0.347 | −0.33 | 0.746 | not significant |

Match-level Fisher tests: CAC vs Comm *p* = 0.0043, CAC vs VD *p* < 10⁻⁴, Comm vs VD *p* = 0.0386 — two of
the three pass Bonferroni at the match level and none come close to it at the seed level.

### One replicate is enough to reverse the exp-1 ranking <a name="leave-one-out"></a>

The exp-1 per-seed matrix contains one extreme replicate: **seed 6's CTDE arm scores 0.000 under greedy
evaluation.** Over its 150 held-out matches it fired 3.8 shots per match against 325 and 372 for the other
two teams, recorded 0.01 eliminations per match, and won nothing — a zero on a 1/3 chance baseline. It is
the only such cell in 60 paradigm-seed evaluations (threshold: held-out eliminations below 0.25 per match),
and it is what drags CTDE's mean from 0.362 to 0.326.

**It is not a training collapse, and an earlier draft of this section said it was.** The same policy, read
through the stochastic action sampler it was actually trained with, was the *best* arm of that run:

| seed 6, CTDE | during training (4,929 matches, sampled actions) | held out (150 matches, greedy actions) |
|---|---:|---:|
| win rate | 0.315 | 0.000 |
| eliminations per match | **2.68** (highest of the three arms) | 0.01 |
| shot accuracy | **0.1041** (highest of the three arms) | 0.0018 |
| mean survival | 4.84 s | 9.3 s |

So the policy learned to fight — it led its own match in kills and accuracy — and the held-out protocol turns
it into something that never fires. **Which part of that protocol is responsible has now been measured, and it
is not the argmax.** Replayed on the same checkpoint, the same seed and the same 150 matches, this cell reads
0.000 with 3.8 shots per match under greedy, 0.020 with 7.3 shots at T = 0.5 and 0.020 with 8.0 shots at
T = 1 ([§ Readout re-measured](#readout-re-measured)) — an order of magnitude below the 325 and 372 its
opponents fire, under every action rule. What separates this row from the training column is therefore
*evaluation against fixed opponents in a randomisation-off arena*, not the choice between sampling and argmax.
The readout divergence is real and it moves levels and orderings — but it does not explain this collapse, and
an earlier version of this paragraph claimed it did.

Recomputing exp 1 with that one replicate removed, using the same shipped `paired_t`:

| Comparison | n = 10 | n = 9 (seed 6 removed) |
|---|---|---|
| CTDE mean win rate | 0.326 (2nd) | **0.362 (1st)** |
| DTE mean win rate | 0.381 (1st) | 0.339 (2nd) |
| CTDE vs CTE | +0.074, *t* = +0.99, *p* = 0.348 | +0.106, *t* = +1.40, *p* = 0.199 |
| CTDE vs DTE | −0.055, *t* = −0.48, *p* = 0.640 | +0.024, *t* = +0.26, *p* = 0.801 |
| CTE vs DTE | −0.129, *t* = −1.54, *p* = 0.158 | −0.082, *t* = −1.06, *p* = 0.322 |

**A single replicate out of thirty paradigm-slots flips which architecture is reported as the winner**, in
both the mean ordering and the sign of the paired difference, while nothing reaches significance either
way. The exp-1 ranking is therefore not a finding of this study; the divergence that produced the extreme
cell is, and it is a property of the measurement rather than of the optimiser.

### The readout diverges from the trained policy <a name="readout-divergence"></a>

The study's response variable is held-out **greedy** win rate, on the argument that a deployed policy should
be measured deterministically. That choice is defensible; treating the resulting numbers as a measurement of
*what training produced* is not. Across all 60 arm-replicate cells:

| | mean | SD | min | max |
|---|---:|---:|---:|---:|
| Win rate during training (sampled actions) | 0.331 | **0.072** | 0.176 | 0.464 |
| Held-out win rate (greedy actions) | 0.323 | **0.177** | 0.000 | 0.767 |

Two things follow. The greedy readout has **2.5× the spread** of the behaviour that was actually optimised,
so most of the variance this study had to fight is introduced at measurement time. And the orderings
disagree: across the 59 comparable within-replicate pairs, the greedy ranking matches the training ranking
in **21 — 35.6 %, worse than a coin flip.**

The largest single divergences are not marginal either:

| cell | training win rate | greedy win rate |
|---|---:|---:|
| exp-2 seed 7, CTDE-CAC | 0.390 | 0.047 |
| exp-2 seed 5, CTDE-CAC | 0.271 | 0.620 |
| exp-1 seed 4, CTE | 0.176 | 0.533 |
| exp-2 seed 6, CTDE-Comm | 0.271 | 0.767 |

This does not invalidate the study's null result — a measurement with more noise cannot detect an effect, and
the conclusion was that no effect is detectable. It does relocate part of the main finding: **the architecture
differences this repository spent two campaigns chasing are the same size as the shift produced by changing
how the same frozen network picks an action** — experiment 2's spread across its three arms is 0.085 under
argmax, and the readout moves individual arms by up to 0.044, enough to reorder them. The sentence this
section used to end with — "fix the readout before adding replicates" — has now been tested rather than
followed, and it needs both halves: dual-reporting the readout is necessary for interpretation and useless
for power ([§ below](#readout-re-measured)).

**The remedy is now an instrument, and the tables above stay the greedy arm; the sampled re-measurement is the
subsection that follows.** `EVAL_TEMPERATURE`
(§ 7.6, point 11) switches the held-out readout from argmax to a fixed-temperature sample of the same
network's logits, and `scripts/eval_readout.py` replays a trained replicate under both without touching its
weights — the protocol is copied from the study's own held-out evaluation and pinned by
`tests/test_readout_parity.py`, with the same run directory, the same `seed + 9000` stream, the same fixed
variant and the same 150 matches, so the two arms differ only in the action rule. `--temperature 0` is the
control: its difference from `results/study/` is what re-measurement noise alone amounts to, which is the
yardstick every temperature row should be read against. `--checkpoint-set versioned` reads the versioned
blocks instead of this machine's scratch, which is what makes the re-measurement runnable from a clone — and
each experiment must be evaluated by the tree that trained it, a boundary the harness enforces because a
same-shaped state dict loads into the wrong architecture without complaint.
`scripts/run_readout_campaign.sh` plays all twenty
replicates at T = 0, 0.5 and 1. That campaign has run — 27,000 matches, 4 h 43 min of wall clock, in
`results/readout/` — and the sampled win rates are below. The 2.5× spread and 35.6 % agreement above stay in
print because they are measured from a different source: the traces the training runs wrote themselves, not
a re-evaluation.

### What the same networks do when the readout is not argmax <a name="readout-re-measured"></a>

**The control is exact, which is what makes the rest readable.** Replaying all sixty cells at T = 0 — the
same checkpoints, the same `seed + 9000` stream, the same 150 matches, argmax as published — reproduced
`results/study/` on **every cell to the last decimal**: paired difference +0.000, *p* = 1.000, and every
behavioural column (survival, eliminations, shots, accuracy) identical. Re-measurement noise is therefore
zero on this instrument, and any difference in the two sampled arms is the action rule and nothing else.
That control predates the runtime swap — the scratch runs it replayed are `.pt` files only the
PyTorch-era code could read — and the current runtime does not inherit its exactness: replaying the same
protocol over the versioned checkpoints flips 5 of 9,000 near-tied argmax decisions (52 of 60 cells exact,
worst 2/150), the [A-45](11_code_audit.md#the-runtime-swap-orphaned-the-committed-checkpoint-archive)
drift at its predicted rate, as the two-regimes control in [§ 8.1](#two-regimes) measures.
The campaign read the study's own scratch runs (`checkpoint_set: scratch` in each arm's `summary.json`), and
all sixty of those checkpoints have a byte-identical twin under `data/training_replicates/`, so
`--checkpoint-set versioned` reproduces the same numbers from a clone rather than only from this machine.

| Experiment / architecture | argmax (published) | T = 0 (control) | T = 0.5 | T = 1 |
|---|---:|---:|---:|---:|
| exp1 DTE | 0.381 | 0.381 | 0.379 | 0.372 |
| exp1 CTDE | 0.326 | 0.326 | 0.337 | 0.353 |
| exp1 CTE | 0.252 | 0.252 | 0.255 | 0.255 |
| exp2 CTDE-VD | **0.367** | 0.367 | 0.323 | 0.331 |
| exp2 CTDE-Comm | 0.331 | 0.331 | 0.331 | **0.346** |
| exp2 CTDE-CAC | 0.282 | 0.282 | 0.325 | 0.314 |

Four things follow, and the first two are the ones that change what this repository is allowed to say.

1. **Experiment 1's ordering is readout-invariant; experiment 2's is not.** DTE > CTDE > CTE in all four
   columns, though the DTE–CTDE gap shrinks from 0.055 to 0.019 at T = 1 (*p* = 0.635 paired against the
   control). In experiment 2 the architecture that wins *depends on how it is asked*: CTDE-VD is first under
   argmax, **last** at T = 0.5 and second at T = 1, while CTDE-CAC moves from 0.282 to 0.325 (+0.043,
   *p* = 0.020) and CTDE-VD loses −0.044 (*p* = 0.051). Those are the only two cells in the whole study whose
   readout shift reaches an uncorrected 0.05 — and neither survives the study's own Bonferroni threshold of
   0.0167, so the honest statement is not "sampling makes CAC best" but "**VD's first place in experiment 2
   is a property of the argmax readout**".
2. **Sampling does not buy precision.** Between-seed SD over the six architectures is 0.129–0.220 at
   T = 0.5 and 0.128–0.199 at T = 1, against **0.122–0.218** under argmax — the same spread, if anything a
   hair wider: the replicate-to-replicate variance is the training variance, and it is untouched by how the
   actions are selected. In experiment 2 alone the bands are 0.171–0.218 greedy, 0.170–0.220 and 0.164–0.199
   sampled. The forward power at T = 0.5 for the observed experiment-2
   differences is ~18,000 to ~240,000 replicates. The 2.5× figure above was about the *within-replicate*
   distribution versus the training trace, and this section's remedy — fix or dual-report the readout — is
   now measured as necessary for interpretation and useless for power.
3. **Behaviour moves monotonically with temperature, and the win rate does not follow it.** Taking exp1 CTDE
   as the column: shots per match 101 → 82 → 63, shot accuracy 2.65 % → 3.90 % → 4.60 %, eliminations per
   match 1.97 → 2.01 → 2.12, mean survival 18.4 → 15.2 → 11.6 s. The sampled policy fires less, hits more,
   kills slightly more, dies noticeably sooner, and wins about the same amount. That is the mechanism behind
   the divergence: argmax commits every step to the modal action, which is a firing pattern the training
   distribution only sometimes visits.
4. **The null result is now supported by two readouts.** At both temperatures, every within-experiment paired
   comparison in both experiments is not significant (all *p* ≥ 0.197 in experiment 1, all ≥ 0.942 at
   T = 0.5 and ≥ 0.770 at T = 1 in experiment 2, seed-level). The study's conclusion that these architectures
   do not separate was drawn from the greedy arm; it does not become a different conclusion when the same
   networks are asked stochastically.


### The headline under both readouts <a name="dual-readout"></a>

The remedy for item 11 of [§ 10.4](10_threats_to_validity.md#104-statistical-validity) is to stop publishing
one readout. `report_study.py --sampled-readout results/readout/T0.5` prints the study's table under argmax
and under T = 0.5 side by side, each with a 95 % bootstrap interval over the ten replicates:

| Experiment | Paradigm | Greedy (T = 0) | Rank | Sampled (T = 0.5) | Rank |
|---|---|---|---:|---|---:|
| 1 | DTE | 0.381 [0.273, 0.498] | 1 | 0.379 [0.267, 0.499] | 1 |
| 1 | CTDE | 0.326 [0.219, 0.437] | 2 | 0.337 [0.231, 0.447] | 2 |
| 1 | CTE | 0.252 [0.189, 0.331] | 3 | 0.255 [0.189, 0.339] | 3 |
| 2 | CTDE-VD | 0.367 [0.268, 0.469] | 1 | 0.323 [0.225, 0.425] | 3 |
| 2 | CTDE-Comm | 0.331 [0.217, 0.469] | 2 | 0.331 [0.215, 0.468] | 1 |
| 2 | CTDE-CAC | 0.282 [0.181, 0.392] | 3 | 0.325 [0.213, 0.445] | 2 |

Experiment 1's order is readout-invariant; experiment 2's is not, and every interval in it overlaps every
other. The same script now also runs the tests the coupled arms call for -- Friedman over the replicate's
ranking, and an exact sign-flip test per pair -- and they agree with the paired *t* of the tables above:
Friedman p = 0.273 (experiment 1) and 0.232 (experiment 2), and no pair's
sign-flip p falls below 0.160
(`results/study/coupled_tests.json`, which also records the bootstrap intervals of every secondary metric).

### What the optimiser's own trace says about the readout <a name="traces-measured"></a>

The audit's open-work item 4 has asked since the first pass whether a replicate that collapses under the
held-out readout looks different from the inside — whether a KL or entropy trace would have flagged the
seed-6 arm two campaigns before anyone noticed it. The traces did not exist for the study's replicates, so
the twenty were re-trained with the capture in place, and the re-training first had to prove it was the same
training. It did: **all 60 produced checkpoints hash-match `data/training_replicates/`**, and the re-trained
held-out rates equal the published ones to at most 3.3e-05 (mean 2.3e-05, which is the CSV's rounding). 20
runs, 500 k steps, 134.8 min of wall clock at 20-way concurrency, nothing committed but the analysis.

Then the answer, and it is a negative one. Spearman correlations across the 60 arm-replicate cells:

| Feature | ρ vs held-out | *p* | ρ vs in-training | ρ vs the signed gap | *p* |
|---|---:|---:|---:|---:|---:|
| entropy, final | **−0.361** | 0.0043 | +0.069 | −0.270 | 0.0365 |
| entropy, mean over the run | −0.303 | 0.0181 | +0.136 | −0.247 | 0.0565 |
| `approx_kl`, mean | −0.271 | 0.0355 | −0.173 | −0.153 | 0.2431 |
| `approx_kl`, final | −0.271 | 0.0361 | −0.136 | −0.137 | 0.2963 |
| value loss, final | +0.113 | 0.3921 | +0.196 | −0.030 | 0.8214 |
| value loss, mean | −0.090 | 0.4942 | **+0.539** | −0.276 | 0.0324 |
| `approx_kl`, maximum | −0.037 | 0.7776 | −0.318 | +0.121 | 0.3587 |
| policy loss, final | +0.024 | 0.8585 | +0.250 | −0.129 | 0.3262 |

**Nothing here survives the 96 tests it comes from** (Bonferroni alpha = 0.00156; the smallest *p* is 0.0043),
and the strongest cell-level number disappears when the unit of analysis is corrected to the run: three arms
inside a run share its RNG stream, its opponents and its match history, so 60 cells are 20 independent draws
with three readings each. At run level, entropy_final is **+0.119** (*p* = 0.62), entropy_mean −0.088, and
`approx_kl` mean −0.332 (*p* = 0.155) — with the sign of the final-KL reading flipping between the two units,
which is what a within-run artefact looks like. The one number that does survive correction, value loss
against the *in-training* win rate (+0.539, *p* = 5e-06), is mechanical rather than predictive: a team that
wins more collects return variance for its critic to chase, in the same matches that produced both numbers,
and it does not carry over to the held-out read (−0.090).

The seed-6 case can now be answered directly instead of by inference. Its trace is unremarkable: final
entropy 0.509 against a field median of 0.459 (**rank 33 of 60**), mean KL 0.0027 (rank 24), mean value loss
0.587 (rank 31), and its maximum KL 0.0255 sits in the lowest octile (rank 8) — the runs with the largest KL
spikes are not the ones that collapsed. A KL guard watching this run would have seen an ordinary optimisation
and said nothing. That is the same conclusion the sampled-readout re-measurement reached from the other
direction ([§ Readout re-measured](#readout-re-measured)): the collapse is a property of evaluating a frozen
policy against fixed opponents with randomisation off, not of what happened during training, and no optimiser
instrument would have caught it.

One property of the estimator deserves a note before anyone graphs these columns: `approx_kl` here is
`mean(old_log_prob − new_log_prob)`, a signed log-ratio rather than a non-negative divergence estimate, so it
goes negative — the field minimum is −0.0042 — and that is the estimator behaving as written, not a defect
([A-14](11_code_audit.md#approx-kl-placeholder) is about the field being hard-coded to zero, which it no
longer is).

### Two regimes: wipeouts and timeouts <a name="two-regimes"></a>

Held-out matches are decided one of two ways, and which one a replicate plays is a property of the
replicate, not of the arm. Across the study's 3,000 held-out matches, **57.9 %** of experiment 1's and
**55.5 %** of experiment 2's end by elimination; **37.9 % / 42.4 %** run to the 90 s clock; **4.2 % / 2.1 %**
are draws. Five of the twenty replicates are clock-dominated — most of their matches answer "who is most
alive at the buzzer" rather than "who wins a fight":

| Replicate | Wipeout | Timeout | Draw |
|---|---:|---:|---:|
| exp1_seed6 | 29 | 117 | 4 |
| exp2_seed4 | 31 | 109 | 10 |
| exp2_seed2 | 51 | 92 | 7 |
| exp1_seed8 | 23 | 90 | 37 |
| exp2_seed9 | 58 | 90 | 2 |
| the other fifteen | 79–129 | 20–69 | 0–5 |

The per-match counts did not exist until audit item 8 was closed: the study's own runs recorded each
match's team rows but never its duration, so the split is measured by replaying the study's held-out
protocol — same checkpoints, same `seed + 9000` stream, same 150 matches, argmax as published — over the
versioned replicates (`scripts/run_regime_split.sh`, 14.9 min of evaluation,
[§ 9.5](09_reproducibility.md#95-cost-of-a-run)). The replay reproduces the published win rates on **52 of
60 cells**; the worst cell differs by **2 wins of 150** (three replicates, 1–2 near-tied matches each),
which is the [A-45](11_code_audit.md#the-runtime-swap-orphaned-the-committed-checkpoint-archive)
forward-pass drift (≤ 4e-07 on logits) flipping argmax decisions where two actions are nearly tied — the
mechanism § 9.6 said to expect, now observed at 5 flips per 9,000 matches. `run_experiment.py` records the
duration per match from now on, so no future study needs a replay to answer this.

**Win rate by how the match was decided** (a rate in the draw column counts a non-win — no team won those
matches; pooled is the headline number the rest of this chapter quotes):

| Exp. 1 | wipeout | timeout | draw | pooled | wipeout − timeout |
|---|---:|---:|---:|---:|---:|
| **CTDE** | **0.397** (869) | 0.250 (568) | 0.000 (63) | 0.325 | +0.147 |
| CTE | 0.281 (869) | 0.241 (568) | 0.000 (63) | 0.254 | +0.040 |
| **DTE** | 0.322 (869) | **0.509** (568) | 0.000 (63) | **0.379** | −0.187 |

| Exp. 2 | wipeout | timeout | draw | pooled | wipeout − timeout |
|---|---:|---:|---:|---:|---:|
| CTDE-CAC | 0.285 (833) | 0.296 (636) | 0.000 (31) | 0.283 | −0.011 |
| **CTDE-Comm** | **0.376** (833) | 0.285 (636) | 0.000 (31) | 0.329 | +0.091 |
| **CTDE-VD** | 0.340 (833) | **0.420** (636) | 0.000 (31) | **0.367** | −0.080 |

**The pooled order is the timeout order, in both experiments.** Experiment 1's headline winner DTE holds
the best regime rate in the whole study — 0.509 at the clock — and is second in the wipes; remove the
clock and **CTDE leads the fights** (0.397 against DTE's 0.322), the opposite of the published ordering.
Experiment 2 repeats the shape: VD's pooled lead is its 0.420 survival rate, while **Comm wins the wipes**
(0.376 against 0.340) — and Comm is also the arm the common-pool round-robin ranked first
([§ 8.10](#cross-arena)). But the round-robin's own pooled order followed its **wipeout** order, the
opposite of this one, with a clock share (38.2 % of its matches) no different from the study's — so which
order "pooled" follows is not a function of the regime mix alone, which is a further reason the
between-arm differences in this chapter cannot be read as architecture effects.

Draws occur in 62/1500 (4.1 %) of exp-1 held-out matches and 30/1500 (2.0 %) of exp-2 in the published
record — the replay counts 63 and 31, one more each, the drift again. Seed 6 is the same replicate that
produced the CTDE collapse: with one team not shooting, the other two spray (325 and 372 shots per match
at 0.5–0.8 % accuracy), nobody dies, and 117 of its 150 matches end on the clock rather than on a kill.
Win rates measured in that regime are answering "who is most alive after 90 s", which is a different
question from "who wins a fight" — a further reason not to read the exp-1 ordering as a result.

### The historical conclusions do not survive <a name="reversal"></a>

| | Historical (1 seed, training-time, broken control law) | Study (10 seeds, held-out, fixed control law, rotated slots) |
|---|---|---|
| **Exp. 1 order** | CTDE 47.2 % > CTE 27.4 % > DTE 25.4 % | **DTE 38.1 % > CTDE 32.6 % > CTE 25.2 %** |
| **Exp. 2 order** | CAC 42.9 % > VD 40.7 % ≫ **Comm 16.4 %** | **VD 36.7 % > Comm 33.1 % > CAC 28.2 %** |
| The one defended finding | "Comm loses to both others" | **does not reproduce** — Comm is now 2nd of 3 |
| The exp-2 winner | CAC, by 2 points over VD | **CAC, by 8 points, last** |

Both experiments reverse, and the exp-2 reversal is more complete than the one reported by the superseded
5-seed study: CTDE-CAC was the historical winner and is now the last-place arm, while CTDE-Comm went from
last by 26 points to middle. CTDE-VD's per-seed results span 0.153 to 0.613 and CAC's span 0.047 to 0.620 —
each architecture produced one of the two best *and* one of the two worst replicates in its own experiment.

Two readings are possible and this data cannot separate them:

1. **The original findings were artefacts of the broken turn controller.** Under
   [A-1](11_code_audit.md#turn-control-defect) agents spun toward a fixed absolute heading rather than
   toward their waypoint. A communication channel built from relative-position features would be
   especially damaged by an actuator that cannot steer toward what it computes.
2. **They were single-seed flukes**, for which the per-seed matrices above show ample room: a spread from
   0.047 to 0.767 within one architecture makes any one-seed ranking fragile.

Both readings imply the same operational conclusion: **the historical rankings were not properties of the
architectures.**

### Learning curves <a name="learning-curves"></a>

**Withdrawn: the study's intermediate learning-curve points measured untrained networks**
([A-60](11_code_audit.md#the-intermediate-learning-curve-points-measured-untrained-networks)). This section used to show a figure, a table of every arm's 25 / 50 / 75 / 100 % win rate, and
three conclusions drawn from them. None of the three survives.

*What went wrong.* `run_experiment.py` played each intermediate point at `replicate_seed + 5000`. The simulation
seats the paradigms by `seed % 3` and a checkpoint is named by slot and paradigm, so that stream seated them
differently from the run, found none of the run's checkpoints, and all three teams played freshly initialised
networks. The control that shows it: evaluating the *final* 500,000-step checkpoints of a committed JAX-study run
(`exp1_seed2`) the way the curve points were evaluated returns 0.05 / 0.917 / 0.0, the identical numbers that run's
25, 50 and 75 % points show. A point that does not depend on the weights is not a measurement of learning. The
final evaluation, at `seed + 9000`, keeps the run's rotation (9000 is a multiple of 3) and was never affected:
every headline table of this chapter is a final evaluation.

*What is withdrawn.* The figure `results/study/learning_curves.png` and its arena-v2 twin (both deleted), the
table, and three statements: that "no curve is monotone"; that "three of six arms are best at the earliest
checkpoint", read as "what a degenerate-basin process looks like"; and that CTDE-Comm's trajectory changed sign
between the 5-seed and the 10-seed study. The last turns out to have been right for a reason the study did not know:
a curve whose points are initialisations changes sign with the draw. The 100 % column was a mixture of the
mismatched 60-match point and the 150-match final evaluation, which is why it differed from the headline means.
The same defect voids the drift columns of [§ 8.13's 3 M arm](#budget-3m) and every statement that cited these
curves ([§ 8.7](#drift), docs/10 item 7, the `ctde_arena` README).

*What replaces it.* For the PyTorch study, nothing: its runtime is gone and each intermediate checkpoint was
overwritten by the next, so its curves cannot be re-derived. The instrument is fixed -- both evaluation offsets are
now multiples of 3, `main` refuses any that is not, and a summary records
`curve_evaluated_at_training_rotation` -- and `scripts/plot_study.py` and `scripts/analyse_budget.py` keep only the
final point of any run that does not.

For the **JAX study** the curves were re-measured. `bash scripts/run_item19_campaign.sh` retrained all twenty
replicates (ten seeds, both experiments, 500,000 steps, the study's settings) with the fixed instrument
(`results/study_jax_curves/`; the figure is `learning_curves.png` there, and the logs carry no "No checkpoint"
warning). Mean held-out greedy win rate over ten replicates, at a quarter, a half and three quarters of the budget
(60 matches each) and at the end (the 150-match final evaluation); the last columns test the change from 25 % to 100 %
across the ten seeds:

| Experiment | Arm | 25 % | 50 % | 75 % | 100 % | 100 % − 25 % | exact sign-flip p |
|---|---|---:|---:|---:|---:|---:|---:|
| Experiment 1 | CTDE | 0.390 | 0.325 | 0.357 | 0.403 | +0.013 | 0.82 |
| Experiment 1 | CTE | 0.247 | 0.282 | 0.285 | 0.219 | −0.028 | 0.54 |
| Experiment 1 | DTE | 0.338 | 0.375 | 0.340 | 0.357 | +0.019 | 0.72 |
| Experiment 2 | CTDE-CAC | 0.377 | 0.313 | 0.262 | 0.271 | −0.106 | 0.13 |
| Experiment 2 | CTDE-Comm | 0.273 | 0.340 | 0.347 | 0.447 | +0.173 | 0.068 |
| Experiment 2 | CTDE-VD | 0.335 | 0.307 | 0.370 | 0.255 | −0.080 | 0.13 |

* **No arm shows a trend that the data can separate from the seed-to-seed spread**: each point's between-seed SD is
  0.15 to 0.23, and no 25-to-100 % change has p below 0.05. The nearest to a signal is CTDE-Comm, +0.173 (p = 0.068, uncorrected for six arms), which is the
  direction the project's hypothesis predicts and does not pass any threshold.
* The three experiment-1 arms stay between 0.22 and 0.40 throughout: CTDE and DTE hover around the 1/3 an equal team
  would get, CTE sits below it from the first point. The three experiment-2 arms start within 0.27 and 0.38 and end
  between 0.25 and 0.45, so the ordering at the end of training (CTDE-Comm first) is not what they showed at 25 %.
* These curves give no information about whether a longer budget would separate the arms; the 3 M arm of
  [§ 8.13](#budget-3m) is the study's only budget comparison.
* **Reproduction is statistical, not exact.** The twenty replicates repeat the seeds of the committed JAX study
  (`results/study_jax/`) on today's code (what changed since is the curve evaluation of A-60, the QMIX/VDN
  paradigms and tooling) and 12 of the 20 came back bit-identical in training and final evaluation (same match count, same win rates); the other eight (exp1 seeds 1, 3,
  4, 9, 10 and exp2 seeds 3, 5, 8) diverged in training and finished with final win rates that differ by up to 0.30. Across all
  sixty cells the mean absolute difference in final win rate is 0.045 (largest 0.300) and no headline mean moved by more
  than 0.046 (CTE 0.265 → 0.219; CTDE 0.397 → 0.403; DTE 0.321 → 0.357; CTDE-CAC 0.234 → 0.271; CTDE-Comm 0.474 →
  0.447; CTDE-VD 0.261 → 0.255). The divergence is what
  [A-47](11_code_audit.md#the-jax-training-update-is-not-bit-deterministic-under-concurrent-load) predicts for
  four concurrent training processes; this study did not isolate the mechanism, and it does not know whether the curve
  evaluation (which now loads real checkpoints) is a second source. The tables of this chapter keep the committed
  `results/study_jax/` numbers; the re-run's own final tables are in `results/study_jax_curves/report.md`.

### Component metrics moved far more than the ranking <a name="component-metrics-moved-far-more-than-the-ranking"></a>

Comparing the study to the historical run is confounded by the control-law fix, and the scale of the confound
is directly visible:

| Quantity | Historical runs | Replicated study |
|---|---:|---:|
| Shots per match | 21 – 27 | 92.8 – 121.7 |
| Shot accuracy | 8.1 – 12.8 % | 2.35 – 3.59 % |
| Mean survival | 7.5 – 10.2 s | 18.4 – 25.0 s |
| Eliminations per match | 1.7 – 3.4 | 1.95 – 2.22 |

Fixing the heading controller made agents drive at their waypoints, which put them in weapon range far more
often: they fire roughly four times as much and convert far less per shot, while surviving twice as long.
**The arena these architectures competed in is not the same arena as before**, which is why the historical
numbers are labelled as such rather than compared directly.

The identity of [§ 8.4](#metric-rank-deficiency) — eliminations = shots × accuracy — still holds, but only
**within** a replicate. It does not hold for the *mean* of per-seed ratios, which is what the tables above
report, because per-seed shot counts vary by more than 80× (3.8 to 372.4 shots per match).

### Firing volume per unit of alive life <a name="firing-rate"></a>

Every table above reports shots per match, and a shot needs an agent that is standing: an arm eliminated in
the first seconds cannot accumulate volume, so the raw column answers "who shoots less" and "who dies sooner"
with the same number. The experiment-2 open-work list asked for the ratio that separates them; the ratio is
`shots per match / (3 x mean survival)`, where the factor 3 is the team's three agents and `survival` is
accrued only while an agent is alive (`simulation.py` adds `dt` to `agent.survival_time` inside the alive
branch, and reports the mean over the team). No new measurement was needed — both columns are already in
`results/study/per_seed_metrics.csv` — so this is arithmetic over the committed study, added to
`report_study.py`, `report_cross_arena.py` and `run_cross_arena.py`.

| Architecture | Shots / match | Mean survival (s) | Shots per alive-second |
|---|---:|---:|---:|
| exp1 CTDE | 101.2 | 18.37 | **1.835** |
| exp1 CTE | 121.7 | 22.69 | 1.788 |
| exp1 DTE | 105.2 | 24.98 | 1.404 |
| exp2 CTDE-Comm | 111.6 | 19.23 | **1.935** |
| exp2 CTDE-CAC | 112.3 | 21.47 | 1.744 |
| exp2 CTDE-VD | 92.8 | 23.08 | 1.340 |
| round-robin Comm | 115.8 | 20.0 | 1.93 |
| round-robin CTDE | 98.1 | 18.9 | 1.73 |
| round-robin CTE | 96.0 | 19.3 | 1.66 |
| round-robin VD | 97.6 | 22.0 | 1.48 |
| round-robin CAC | 93.6 | 21.7 | 1.44 |
| round-robin DTE | 97.1 | 22.8 | 1.42 |

Three things the unnormalised column could not say:

1. **CTDE-Comm's restraint is not a survival artefact — the opposite.** In the study, Comm and CAC fire
   statistically the same volume (111.6 against 112.3 shots) while Comm lives 2.2 s less per agent, so per unit
   of alive life Comm fires 11 % more. Comm is the most aggressive arm on this scale in both instruments
   (1.935 in the study, 1.93 on the common pool) and it is also the pooled round-robin's winner — the two
   readings agree on which arm shoots most *given the time it had*.
2. **The study's experiment-1 winner is the least trigger-happy arm, and the difference the raw column hides
   is a factor of 1.3.** DTE fires 105.2 shots like everyone else, but spread over the longest alive life
   (24.98 s) it is last at 1.404, against CTDE's 1.835 in the shortest (18.37 s). Read raw, CTE looks like the
   shooter (121.7 shots) and DTE like the patient one; normalised, most of CTE's extra volume is the extra
   4.3 s it spends standing, and its rate (1.788) lands beside CTDE's rather than above it.
3. **Volume and outcome are not on the same axis.** In experiment 1 the arm with the best win rate fires the
   least per alive second (DTE, 0.381 and 1.404) and the second-best fires the most (CTDE, 0.326 and 1.835);
   across the three arms the two orderings have Spearman −0.5. Combined with an accuracy of 2–4 %
   ([§ 8.4](#metric-rank-deficiency)), firing rate describes engagement style here, not the axis the ranking
   runs along — and no claim in this document depends on it.

**Aggregation convention.** The instrument computes the ratio of the two *means*, not the mean of the per-seed
ratios — the same distinction [§ 8.1](#component-metrics-moved-far-more-than-the-ranking) makes about the
elimination identity. The ordering is invariant between the two here (checked: mean-of-ratios gives
1.708 / 1.664 / 1.499 for experiment 1 and 1.913 / 1.801 / 1.493 for experiment 2, same ranks as the ratio of
means), so no conclusion rests on the choice; the numbers quoted above are the instrument's own.

### Power: how many replicates this would take <a name="power-analysis"></a>

Computed by `scripts/report_study.py` from the observed paired differences and their spread, for two-sided
α = 0.0167 (Bonferroni over three comparisons) at 80 % power, using the self-consistent
n = ((t<sub>crit</sub> + t<sub>β</sub>)·SD / mean)² solve. The solver was checked against a noncentral-*t*
power computation over the six observed pairs and agrees within one replicate everywhere.

| Comparison | Observed difference | SD of difference | Cohen *d* | Replicates needed |
|---|---:|---:|---:|---:|
| Exp. 1 CTDE vs CTE | +0.074 | 0.236 | +0.313 | ~110 |
| Exp. 1 CTDE vs DTE | −0.055 | 0.357 | −0.153 | ~450 |
| Exp. 1 CTE vs DTE | −0.129 | 0.265 | −0.486 | ~47 |
| Exp. 2 CAC vs Comm | −0.049 | 0.360 | −0.135 | ~576 |
| Exp. 2 CAC vs VD | −0.085 | 0.282 | −0.303 | ~117 |
| Exp. 2 Comm vs VD | −0.037 | 0.347 | −0.106 | ~939 |

These numbers are **five to sixty times larger** than those the 5-seed study reported (~13, ~49, ~91, ~272,
~421). That is not a mistake: doubling the replicates shrank the observed differences far faster than it
shrank their spread, so the effect sizes moved away from detectability as the estimates got better. This is
the characteristic signature of chasing a noise-dominated quantity.

At 1.8 CPU-hours per replicate, the cheapest comparison (CTE vs DTE, ~47 replicates) costs about **85
CPU-hours**, roughly 90 min of wall clock at 20-way concurrency — affordable. The exp-2 comparisons cost
100–1,700 CPU-hours. But the leave-one-out result above says a ranking that swings on a single degenerate
replicate is not a thing that more replicates would resolve: the next 100 replicates would add more collapses,
not less. The fix that would actually change this is to the *reward and termination design*, not to the
sample size.

---

## 8.2 Historical single-seed runs <a name="historical-single-seed-runs"></a>

Everything from here on describes the two original 100,000-step runs. It is retained because those
artefacts ship in `data/`, and because the analyses below are what justified re-running everything — but
their conclusions are superseded by [§ 8.1](#replicated-study).

### Experiment 1 — CTE vs DTE vs CTDE

Source: `data/metrics/summary.json` (463 matches played; snapshot taken at match 460).

| Team | Paradigm | Win rate | Elim./match | Mean survival (s) | Shot accuracy | Hits | Misses |
|---|---|---:|---:|---:|---:|---:|---:|
| Team 1 | CTE | 27.39 % | 1.72 | 9.63 | 8.10 % | 790 | 8,959 |
| Team 2 | DTE | 25.43 % | 1.84 | 8.59 | 8.13 % | 848 | 9,587 |
| Team 3 | **CTDE** | **47.17 %** | **3.42** | **9.93** | **12.84 %** | 1,571 | 10,663 |

### Experiment 2 — CTDE-VD vs CTDE-CAC vs CTDE-Comm

Source: [`ctde_arena/data/metrics/summary.json`](../ctde_arena/data/metrics/summary.json) (456 matches
played; snapshot at match 450).

| Team | Paradigm | Win rate | Elim./match | Mean survival (s) | Shot accuracy | Hits | Misses |
|---|---|---:|---:|---:|---:|---:|---:|
| Team 1 | CTDE-VD | 40.67 % | 2.50 | 10.20 | 11.29 % | 1,125 | 8,843 |
| Team 2 | **CTDE-CAC** | **42.89 %** | **2.63** | 9.83 | **12.33 %** | 1,184 | 8,417 |
| Team 3 | CTDE-Comm | 16.44 % | 1.96 | 7.47 | 12.14 % | 883 | 6,390 |

![Experiment 2 comparative dashboard](../ctde_arena/data/exports/comparative_dashboard.png)

*The four-panel dashboard regenerated from the versioned `team_match_metrics.csv`. The win-rate panel is a
**cumulative** ratio over recorded matches only, so the visible convergence near 0.41/0.43 is regression
to the mean of a 46-sample estimate, not a training effect.*

## 8.3 Analyses performed on the historical data <a name="historical-analyses"></a>

The following sections were the diagnostic work that motivated the study. Each is a correct analysis of the
historical artefacts, and each found something the study then overturned or recontextualised.

## 8.4 The metric set is rank-deficient <a name="metric-rank-deficiency"></a>

`eliminations_per_match` is not an independent measurement. Because every hit eliminates exactly one agent
and every elimination comes from a hit,

\[
\text{elim/match} \;=\; \text{shots/match} \times \text{shot accuracy}
\]

holds to the reported precision for all six historical teams (verified: CTE \(21.19 \times 0.0810 = 1.72\)
against a reported 1.72; CTDE-Comm \(16.16 \times 0.1214 = 1.96\) against 1.96). Four headline columns
therefore carry three degrees of freedom, and any interpretation treating "eliminations" and "accuracy" as
separate evidence double-counts. The identity also holds within each replicate of the study
([§ 8.1](#component-metrics-moved-far-more-than-the-ranking)).

## 8.5 Decomposing the elimination gap <a name="decomposing-the-elimination-gap"></a>

Expressing each historical team relative to a reference arm separates *how much a team shoots* from *how
well it converts*:

**Experiment 1**, relative to CTE:

| Team | Shot volume | Accuracy | Product |
|---|---:|---:|---:|
| DTE | ×1.070 | ×1.003 | ×1.073 |
| CTDE | ×1.255 | ×1.585 | **×1.989** |

CTDE's advantage was two-factor: it fired 26 % more often **and** converted 59 % better.

**Experiment 2**, relative to CTDE-VD:

| Team | Shot volume | Accuracy | Product |
|---|---:|---:|---:|
| CTDE-CAC | ×0.963 | ×1.093 | ×1.052 |
| CTDE-Comm | **×0.730** | **×1.076** | ×0.785 |

> CTDE-Comm was *not* a worse shot even in the historical run — its accuracy (12.14 %) was marginally
> higher than CTDE-VD's (11.29 %) and within 0.2 points of CTDE-CAC's. Its entire elimination deficit was a
> **firing-volume deficit**: it shot 27 % less often. At CTDE-VD's shot volume with its own accuracy it
> would have produced 2.69 eliminations per match, ahead of both other arms.

That analysis survives the replication in one respect: the mechanism it identified — a policy-level
decision to shoot rather than an aiming deficit — is architectural rather than seed-dependent. What did not
survive is the conclusion that this made Comm the weakest arm.

## 8.6 Statistical significance on 46 matches <a name="statistical-significance-historical"></a>

Computed on the 46 recorded matches per team, the most conservative estimate available from the historical
artefacts (Wilson score intervals, two-proportion *z*-tests).

**Experiment 1**

| Team | Wins / recorded | Win rate | 95 % CI |
|---|---:|---:|---|
| CTE | 14 / 46 | 0.304 | [0.191, 0.448] |
| DTE | 13 / 46 | 0.283 | [0.173, 0.425] |
| CTDE | 19 / 46 | 0.413 | [0.283, 0.557] |

| Comparison | *z* | *p* | Verdict |
|---|---:|---:|---|
| CTE vs DTE | +0.23 | 0.819 | not significant |
| CTE vs CTDE | −1.09 | 0.277 | not significant |
| DTE vs CTDE | −1.31 | 0.189 | not significant |

**Experiment 2**

| Team | Wins / recorded | Win rate | 95 % CI |
|---|---:|---:|---|
| VD | 19 / 46 | 0.413 | [0.283, 0.557] |
| CAC | 21 / 46 | 0.457 | [0.322, 0.598] |
| Comm | 6 / 46 | 0.130 | [0.061, 0.257] |

| Comparison | *z* | *p* | Verdict |
|---|---:|---:|---|
| VD vs CAC | −0.42 | 0.674 | not significant |
| VD vs Comm | +3.05 | 0.002 | significant |
| CAC vs Comm | +3.43 | 0.001 | significant |

### Sensitivity to the independence assumption <a name="independence-sensitivity"></a>

Treating the full cumulative denominators (460 / 450 matches) as independent Bernoulli trials instead makes
every Experiment 1 gap significant at *p* < 10⁻⁵ — a swing of ten orders of magnitude produced by an
assumption choice. That assumption is false: the matches are played by policies that change every match, and
exactly one of three teams wins each, so outcomes are negatively correlated within a match.

This was the clearest internal signal that the historical evidence could not support its conclusions, and it
is what the two-level reporting in [§ 8.1](#replicated-study) resolves properly.

## 8.7 Drift in the historical data: was the ranking a learning effect? <a name="drift"></a>

Splitting each team's 46 recorded matches at the midpoint separates "the architecture is better" from "the
architecture learned to be better".

**Experiment 1** — win rate by segment:

| Team | All 46 | First 23 | Last 23 | Last 10 | Change |
|---|---:|---:|---:|---:|---:|
| CTE | 0.304 | 0.304 | 0.304 | 0.200 | **+0.000** |
| DTE | 0.283 | 0.304 | 0.261 | 0.200 | −0.043 |
| CTDE | 0.413 | 0.391 | 0.435 | 0.600 | +0.043 |

> Experiment 1 showed essentially **no learning trend**: the ordering was already present in the first 23
> recorded matches, which begin at match 10. Either the policies converged within a few thousand steps, or
> the ordering was not a learning effect at all.

**Experiment 2** — win rate by segment:

| Team | All 46 | First 23 | Last 23 | Last 10 | Change |
|---|---:|---:|---:|---:|---:|
| VD | 0.413 | 0.478 | 0.348 | 0.200 | **−0.130** |
| CAC | 0.457 | 0.478 | 0.435 | 0.500 | −0.043 |
| Comm | 0.130 | 0.043 | 0.217 | 0.300 | **+0.174** |

The historical data appeared to support the project's hypothesis here: Comm started worst by a wide margin
and improved the most. The held-out curves of [§ 8.1](#learning-curves) were meant to settle it and cannot
(they measured untrained networks, [A-60](11_code_audit.md#the-intermediate-learning-curve-points-measured-untrained-networks)), so whether this improvement was real is not answered by
the study's intermediate points; the final evaluations place Comm in the middle (0.331).

## 8.8 What MLflow actually contains <a name="mlflow-content"></a>

The versioned export [`ctde_arena/data/mlflow_export/`](../ctde_arena/data/mlflow_export/) holds the 48
metric points that reached the tracker. The 100,000-step run contributed **one** point, at step 50,793:

| Team | Win rate @50,793 | Final cumulative | Δ |
|---|---:|---:|---:|
| CTDE-VD | 0.4039 | 0.4067 | +0.003 |
| CTDE-CAC | 0.4433 | 0.4289 | −0.014 |
| CTDE-Comm | 0.1527 | 0.1644 | +0.012 |

The mid-training snapshot reproduces the final historical ordering to within 1.4 points, corroborating
§ 8.7's finding that the ranking was established early. The 5,000-step smoke run (`457ce1e8`, logged every
1,000 steps) reaches 0.250 / 0.417 / 0.333 for VD / CAC / Comm by step 3,958 — under 4 % of the budget, a
configuration check rather than a result.

The replicated study does not use MLflow; it writes its own held-out curve to
`data/runs/*/evaluation/run_summary.json`.

## 8.9 Baseline behaviour from random initialisation <a name="random-baseline"></a>

The repository previously quoted a 60-match "random baseline" taken before the control-law fix. That has
been re-measured under the current code with `scripts/random_baseline.py`, 300 headless fixed-variant
matches, and it produced a methodological finding of its own: **there are two different things one can mean
by "untrained", and they disagree about almost everything.**

`set_rl_training(False)` makes `decide()` take `torch.argmax` of the actor's logits, which is the right
selection rule for a trained policy and a misleading one for an untrained network — the argmax of random
weights is close to a constant, so such an agent replays roughly one action instead of sampling across the
eight. The script therefore offers `--policy greedy` (what the harness actually runs) and `--policy uniform`
(actions drawn from the action space, weights ignored). 300 matches each.

**Experiment 1 — CTE / DTE / CTDE**

| | Uniform random | Greedy, untrained | Trained (study mean) |
|---|---:|---:|---:|
| Ended by wipeout | **97.0 %** | 35.7 % | 57.9 % — [§ 8.1](#two-regimes) |
| Hit the 90 s cap / drawn | 2.0 % / 1.0 % | 43.0 % / 21.3 % | 37.9 % / 4.2 % |
| Median match duration | 12.6 s | 90.1 s | 6.9 – 90.1 s |
| Survival CTE / DTE / CTDE | 9.4 / 8.1 / 10.3 s | 40.7 / 48.8 / 60.4 s | 22.7 / 25.0 / 18.4 s |
| Shots/match | 43.5 / 37.5 / 43.4 | **4.6 / 6.8 / 82.1** | 121.7 / 105.2 / 101.2 |
| Shot accuracy | 5.1 / 5.9 / 6.2 % | 1.5 / 3.4 / 3.8 % | 3.6 / 2.7 / 2.7 % |
| Win rate | 0.257 / 0.270 / 0.463 | **0.013 / 0.023 / 0.750** | 0.252 / 0.381 / 0.326 |

**Experiment 2 — CTDE-VD / CTDE-CAC / CTDE-Comm**

| | Greedy, untrained | Trained (study mean) |
|---|---:|---:|
| Ended by wipeout | **2.0 %** | 55.5 % — [§ 8.1](#two-regimes) |
| Hit the 90 s cap / drawn | 56.7 % / **41.3 %** | 42.4 % / 2.1 % |
| Median match duration | 90.1 s | 6.9 – 90.1 s |
| Survival VD / CAC / Comm | 83.3 / 63.6 / 84.9 s | 23.1 / 21.5 / 19.2 s |
| Shots/match | 358.2 / 88.2 / 397.9 | 92.8 / 112.3 / 111.6 |
| Shot accuracy | **0.10 / 0.10 / 0.20 %** | 3.0 / 2.4 / 2.4 % |
| Win rate | 0.167 / 0.037 / 0.383 | 0.367 / 0.282 / 0.331 |

The uniform column is tree-independent — it never queries a network, so experiment 2's uniform baseline is
the same 300 matches as experiment 1's relabelled, not a second measurement. The greedy column is not: it is
a function of each tree's random initialisations, and the two trees differ there in both degree and kind.

Four conclusions follow, and they are the most load-bearing in this chapter:

1. **Training does something.** Against true random play, trained exp-1 agents survive 2–3× longer (18–25 s
   against 8–10 s), fire 2.4–2.8× more often, and finish matches by elimination instead of running the
   clock. The earlier worry in this section — that trained survival of 16.5–25.6 s looked indistinguishable
   from untrained play — was an artefact of comparing against the *greedy* column, whose 40–85 s survival
   comes from agents that cannot aim, not from agents that fight well.
2. **Training massively improves conversion, but only against the greedy floor.** Exp-2's untrained policies
   shoot 88–398 times per match at 0.1–0.2 % accuracy; trained they shoot 93–112 times at 2.4–3.0 % — a
   15–30× gain in accuracy for a third of the volume. Against *uniform random aiming* (5–6 % accuracy) the
   picture inverts: trained policies convert **worse** while firing more. The learned behaviour is
   engagement and positioning, not marksmanship.
3. **Untrained greedy play already sits in the timeout regime.** 41 % of exp-2's baseline matches are
   three-way draws and 57 % hit the cap, against 2 % of the trained study's. So the timeout behaviour
   described in [§ 8.1](#two-regimes) is not something training created — training reduces it sharply — but
   training does not eliminate it.
4. **The paradigm label predicts firing rate before any learning happens.** Exp-1's untrained CTE fires 4.6
   times per match against CTDE's 82.1, and untrained CTDE wins 75 % of matches. That 18× spread comes only
   from which action each architecture's random argmax happens to favour. Any comparison of these arms'
   *engagement* is therefore partly a comparison of their initialisations, and win rate in this arena cannot
   be interpreted against a chance level of 1/3. Mechanism in
   [A-30](11_code_audit.md#greedy-evaluation-of-an-untrained-network-is-not-random-play).

Regenerate either table with:

```
python scripts/random_baseline.py --matches 300 --policy greedy
python scripts/random_baseline.py --matches 300 --policy uniform
```

### The symmetric layout's residue <a name="symmetric-baseline"></a>

`ARENA_LAYOUT=symmetric` ([§ 6.8](06_optimisation_procedure.md#68-the-docs10-remedies-as-switches)) replaces
the fixed arena with square pillars in three-fold rotational symmetry and spawns 120 degrees apart. The
uniform-random baseline is the right probe for what is left, because no policy is involved: whatever the
three random teams win unequally is the geometry. 900 matches
(`results/baseline_symmetric/random_baseline_uniform.json`):

| Arena | Team 1 | Team 2 | Team 3 | Spread (max - min) | Matches |
|---|---:|---:|---:|---:|---:|
| legacy (§ 8.9 above, A-32) | 0.257 | 0.270 | 0.463 | 0.207 | 300 |
| symmetric | 0.387 | 0.309 | 0.304 | 0.082 | 900 |

The layout cuts the slot spread by more than half and moves the advantage to a different position -- the
spawn on the +z axis, whose nearest wall is closer than the other two's -- but it does not remove it:
0.387 is about 3.4 standard errors above a third at this sample. That is the residue the module
docstring predicts, and it cannot be designed out with axis-aligned boxes in a square arena: a pillar rotated
by 120 degrees is not the same box, and the wall is not round. So the layout is half of the remedy and
`SPAWN_CYCLE_PER_MATCH` is the other: cycling every team through every position each three matches balances
whatever the geometry leaves, exactly, in any evaluation whose match count is a multiple of three. The v3
campaign uses both.

## 8.10 Cross-experiment round-robin: all six architectures on one scale <a name="cross-arena"></a>

Everything above compares the three arms of one experiment against each other. The two experiments never
meet: experiment 1's CTE/DTE/CTDE only ever fight each other, experiment 2's VD/CAC/Comm only ever fight
each other, so placing a number from one table next to a number from the other has been an assumption
rather than a measurement.

`scripts/run_cross_arena.py` drops it. The trained, already-versioned policies are loaded — six
architectures, ten independently trained checkpoints each — each driven by the controller class of the tree
that produced it, because re-implementing an actuator would silently invalidate the comparison — and every
three-architecture combination is played to completion: C(6,3) = 20 triples × 30 matches, with the slot
permutation cycled inside every triple and no training of any kind.

### Design: ten sets of checkpoints x five match streams <a name="cross-arena-design"></a>

The first version of this section used one checkpoint per architecture over five harness seeds (3,000
matches). The caveat it recorded — see [below](#cross-arena-limits) — was that a single checkpoint makes any
statement a claim about *two particular networks that were measured many times*, not about two
architectures. That caveat has now been closed three times over: the study's replicates have been versioned
under `data/training_replicates/` (60 checkpoints, every seed either experiment trained) and the whole
round-robin replayed over

* **ten training blocks** — each block pairs one experiment-1 replicate with one experiment-2 replicate, so
  every architecture is represented by ten independently trained networks, which is every replicate the
  study produced: `exp1_seed1+exp2_seed7`, `exp1_seed10+exp2_seed5`, `exp1_seed2+exp2_seed1`,
  `exp1_seed3+exp2_seed3`, `exp1_seed4+exp2_seed4`, `exp1_seed5+exp2_seed6`, `exp1_seed6+exp2_seed8`,
  `exp1_seed7+exp2_seed9`, `exp1_seed8+exp2_seed10`, `exp1_seed9+exp2_seed2`;
* **five harness seeds** — five independent match streams over the same checkpoints.

**30,000 matches / 90,000 team-matches, 15,000 per architecture, 6,000 head-to-head meetings per pair.**

No seed of either experiment appears twice, so the ten blocks use all twenty replicates and no pairing is
ever crossed — which is the sense in which a pairing effect remains distinguishable from a block effect, and
[§ 8.10's limits](#cross-arena-limits) keeps that caveat rather than resolving it. The six-block pool that
preceded this one is `results/cross_arena/blocks6.csv` and stays committed, because
[§ 8.11](#absolute-strength)'s agreement statistics and the arena-v2 and no-dr re-measurements of
[§ 8.12](#arena-v2-pool) and [§ 8.13](#no-dr-pool) are computed against it at their own replication counts.

The tenth block, `exp1_seed9+exp2_seed2`, is the promoted checkpoint set: its six `.pt` files are
byte-identical (SHA-256) to `data/checkpoints/` and `ctde_arena/data/checkpoints/`, which makes the re-run a
parity control rather than a fresh instrument — that block reproduces the table this section published when
it had one checkpoint per architecture, to four decimals, on all six arms.

`scripts/combine_cross_arena.py` stamps every row with its `training_block` and `harness_seed`;
`scripts/report_cross_arena.py` does the analysis. The pooled, pairwise and leave-one-block-out tables below
are transcribed from that analysis, and `tests/test_docs_quote_the_pool.py` re-derives them from
`blocks10.json` — rank, interval, discordant counts, p-values, robustness verdicts and the headline match
counts — so a documentation edit that drifts from the report fails the suite instead of shipping. The
stability and per-regime tables are not covered by that gate and are quoted from the same report's printed
output. **Both columns have to be part of the match key.** The
first pooled analysis omitted `harness_seed`, which merged the five match streams of a block onto the same 600
keys (20 triples x 30 matches): it
ran its paired tests on one fifth of the evidence and still printed a complete-looking table with plausible
p-values ([A-39](11_code_audit.md#the-pooled-round-robin-analysis-dropped-a-replication-column-from-its-match-key)
reproduces it from the archived `results/cross_arena/replicates.json`, which reports 3,000 matches and 600
meetings for every pair; that file and its five per-seed summaries are kept, labelled as superseded, in
[§ 9.7](09_reproducibility.md#97-artefact-inventory)). Adding the training block one level up reproduced the same trap, and
`tests/test_cross_arena_report.py` now pins the seam — three runs of two matches must count six, and a key
that drops either column reports four or two. The McNemar implementation was checked against
`scipy.stats.binomtest` over 200 random discordant tables and agrees to 4.9e-14. Its tail is summed in log
space, which is what lets it report the 2.92e-30 in the per-block column below rather than underflowing to
zero.

### Pooled result

| Rank | Architecture | Win rate | 95 % CI | vs 1/3 | Elim./match | Survival | Shots | Shots per alive-second | Accuracy |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **CTDE-Comm** | **0.359** | [0.352, 0.367] | +0.026 | 2.34 | 20.3 s | 118.0 | 1.93 | 1.99 % |
| 2 | CTDE-VD | 0.331 | [0.323, 0.338] | −0.003 | 2.05 | 21.7 s | 102.5 | 1.58 | 2.00 % |
| 3 | CTDE | 0.317 | [0.310, 0.325] | −0.016 | 2.08 | 19.2 s | 99.0 | 1.71 | 2.10 % |
| 4 | CTDE-CAC | 0.315 | [0.308, 0.323] | −0.018 | 1.97 | 20.6 s | 98.1 | 1.59 | 2.00 % |
| 5 | **DTE** | **0.310** | [0.303, 0.318] | −0.023 | 1.73 | 22.5 s | 91.3 | 1.35 | 1.89 % |
| 6 | **CTE** | **0.304** | [0.297, 0.312] | −0.029 | 2.18 | 19.6 s | 102.9 | 1.75 | 2.12 % |

Decided by wipeout 58.7 %, with the clock still running 38.2 %, drawn 3.1 %. The three rows of a match are
negatively coupled by construction, so overlapping intervals are the wrong test; the pairwise comparison is
McNemar's exact test on the discordant outcomes of the matches where the two architectures actually met —
**6,000 such matches per pair** — with Bonferroni correction over 15 pairs at alpha = 0.00333.

### Four of the fifteen pairs separate, and all four are CTDE-Comm

| Pair | Meetings | A won | B won | Discordant b/c | *p* | Verdict |
|---|---:|---:|---:|---|---:|---|
| CTDE vs CTDE-Comm | 6000 | 1780 | 2184 | 1780/2184 | 1.49e-10 | **Comm** |
| CTDE-Comm vs CTE | 6000 | 2150 | 1751 | 2150/1751 | 1.80e-10 | **Comm** |
| CTDE-Comm vs DTE | 6000 | 2177 | 1826 | 2177/1826 | 3.11e-08 | **Comm** |
| CTDE-CAC vs CTDE-Comm | 6000 | 1868 | 2199 | 1868/2199 | 2.25e-07 | **Comm** |
| CTDE-VD vs CTE | 6000 | 2060 | 1878 | 2060/1878 | 0.00392 | nominal only |
| CTE vs DTE | 6000 | 1781 | 1939 | 1781/1939 | 0.01004 | nominal only |
| CTDE-CAC vs CTDE-VD | 6000 | 1862 | 1993 | 1862/1993 | 0.03627 | nominal only |
| CTDE vs DTE | 6000 | 2007 | 1877 | 2007/1877 | 0.03845 | nominal only |
| CTDE-Comm vs CTDE-VD | 6000 | 2076 | 1951 | 2076/1951 | 0.05068 | not significant |
| CTDE-VD vs DTE | 6000 | 1978 | 1859 | 1978/1859 | 0.05677 | not significant |
| CTDE-CAC vs CTE | 6000 | 1959 | 1867 | 1959/1867 | 0.14123 | not significant |
| CTDE vs CTE | 6000 | 1907 | 1859 | 1907/1859 | 0.44376 | not significant |
| CTDE-CAC vs DTE | 6000 | 1841 | 1813 | 1841/1813 | 0.65512 | not significant |
| CTDE vs CTDE-CAC | 6000 | 1906 | 1932 | 1906/1932 | 0.68656 | not significant |
| CTDE vs CTDE-VD | 6000 | 1910 | 1936 | 1910/1936 | 0.68686 | not significant |

The separations have gone **2 → 8 → 5 → 4** as the checkpoint sets went 1 → 3 → 6 → 10 (and the robust core
2 → 4 → 3 → 3), and the fourth step did its usual work in both directions at once. Two of the five pairs the
six-block table called separated survive it — `CTDE vs CTDE-Comm` and `CTDE-Comm vs CTE` — and three did
not: `CTE vs DTE` went from 1.40e-12 to 0.01004, `CTDE-VD vs DTE` from 1.45e-05 to 0.05677, and
`CTDE-Comm vs CTDE-VD` from 0.00021 to 0.05068. Two new pairs entered, both of them CTDE-Comm above an arm
it had not been separated from: DTE (3.11e-08) and CTDE-CAC (2.25e-07).

What is left is narrower than anything this section has claimed, and it is one statement about one
architecture: **CTDE-Comm is above four of the other five arms, and no other pair separates after
correction.** The exception inside that claim is CTDE-VD, which Comm beats by 0.028 in the pooled table but
not at a distance Bonferroni will license (0.05068, where six blocks had put it at 0.00021).
The other ten pairs — the entire middle, and CTE against everything except Comm — are one cluster: every one
has *p* ≥ 0.00392 and only four reach an uncorrected 0.05. CTE is last on the mean but no longer separated
from the middle, and DTE, which at six blocks was in the top band with Comm, is now fifth and separated
*from* rather than *above*.

### Three of the four survive leaving a block out

| Pair | Pooled *p* | Worst leave-one-block-out *p* | Verdict |
|---|---:|---:|---:|
| CTDE vs CTDE-Comm | 1.49e-10 | 0.00112 | **robust** |
| CTDE-Comm vs CTE | 1.80e-10 | 4.99e-06 | **robust** |
| CTDE-CAC vs CTDE-Comm | 2.25e-07 | 0.00260 | **robust** |
| CTDE-Comm vs DTE | 3.11e-08 | 0.00559 | fragile |

Re-tested with each block removed in turn — the same discipline applied to the study's own replicates in
[§ 8.1](#leave-one-out). Three of the four edges hold with any one of the ten checkpoint sets deleted; the
fourth, Comm over DTE, is carried by the block where DTE collapsed hardest — `exp1_seed7+exp2_seed9`, where
DTE scored 0.141 and the pair's discordant count is 276/93 — because removing that one block leaves the pair
at 0.00559, above alpha.

`CTDE vs CTDE-Comm` is the instructive one, and it survived for the wrong reason until it was printed in
full. Its per-block discordant counts, in block order, are 210/215, 197/220, 189/184, 187/204, 145/234,
197/224, **70/277**, **262/189**, 181/208, 142/229: six of the ten blocks say nothing on their own, three
say Comm is better, and one — `exp1_seed7+exp2_seed9` — says the opposite at *p* = 0.00068. The pooled
1.49e-10 is what happens when the eight blocks that agree outvote the two that do not, and the
leave-one-out column shows the verdict does not depend on deleting either of them. That is not noise in the
comparison: it is ten checkpoints of plain CTDE that differ from each other more than the architecture
average does, which is the thing this section exists to measure.

### Replication across match streams, and across checkpoints

Two dimensions, two different amounts of noise.

Harness seeds (the same networks, five independent match streams):

| Architecture | 1 | 2 | 3 | 4 | 5 | Mean | SD | Ranks seen |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| CTDE-Comm | 0.370 | 0.338 | 0.351 | 0.367 | 0.370 | 0.360 | 0.013 | 1, 1, 1, 1, 1 |
| CTDE-VD | 0.331 | 0.336 | 0.344 | 0.310 | 0.332 | 0.331 | 0.011 | 2, 2, 2, 2, 5 |
| CTDE | 0.295 | 0.320 | 0.324 | 0.330 | 0.316 | 0.317 | 0.012 | 2, 4, 4, 4, 6 |
| CTDE-CAC | 0.314 | 0.309 | 0.335 | 0.301 | 0.318 | 0.315 | 0.011 | 3, 3, 4, 6, 6 |
| DTE | 0.325 | 0.321 | 0.298 | 0.312 | 0.297 | 0.310 | 0.011 | 3, 3, 4, 5, 6 |
| CTE | 0.297 | 0.311 | 0.293 | 0.316 | 0.305 | 0.305 | 0.009 | 3, 5, 5, 5, 6 |

Training blocks (ten independently trained networks per architecture, all five streams pooled inside each):

| Architecture | 1+7 | 10+5 | 2+1 | 3+3 | 4+4 | 5+6 | 6+8 | 7+9 | 8+10 | 9+2 (promoted) | Mean | SD | Ranks seen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CTDE-Comm | 0.399 | 0.359 | 0.317 | 0.343 | 0.348 | 0.391 | 0.371 | 0.381 | 0.325 | 0.362 | 0.360 | 0.026 | 1, 1, 2, 2, 2, 2, 3, 3, 3, 4 |
| CTDE-VD | 0.296 | 0.307 | 0.323 | 0.339 | 0.291 | 0.379 | 0.355 | 0.409 | 0.319 | 0.289 | 0.331 | 0.038 | 2, 2, 3, 3, 4, 4, 4, 5, 5, 5 |
| CTDE | 0.370 | 0.351 | 0.322 | 0.321 | 0.250 | 0.365 | 0.126 | 0.471 | 0.326 | 0.267 | 0.317 | 0.086 | 1, 2, 2, 3, 3, 4, 5, 6, 6, 6 |
| CTDE-CAC | 0.204 | 0.351 | 0.411 | 0.334 | 0.329 | 0.243 | 0.379 | 0.200 | 0.407 | 0.296 | 0.315 | 0.074 | 1, 1, 2, 3, 4, 4, 4, 5, 5, 6 |
| DTE | 0.364 | 0.369 | 0.293 | 0.353 | 0.344 | 0.215 | 0.425 | 0.141 | 0.229 | 0.370 | 0.310 | 0.084 | 1, 1, 1, 1, 3, 3, 5, 6, 6, 6 |
| CTE | 0.264 | 0.196 | 0.280 | 0.276 | 0.385 | 0.383 | 0.296 | 0.337 | 0.289 | 0.339 | 0.305 | 0.055 | 1, 2, 3, 4, 5, 5, 5, 6, 6, 6 |

Block labels are abbreviated: `10+5` is `exp1_seed10+exp2_seed5`, and so on.

The pattern is the one the study's variance analysis predicted, now with ten draws instead of six: **the
evaluation is reproducible and the training is not.** Across match streams the SD is 0.009–0.013 and only
CTDE-Comm keeps a single rank in every stream. Across checkpoint sets it is 0.026–0.086 — up to nine times
larger — and the ordering inside the top five is a property of the networks more than of the architectures:
plain CTDE swings from 0.126 to 0.471, DTE from 0.141 to 0.425, CTDE-CAC from 0.200 to 0.411. Between-block
variance is the dominant term in every estimate in this section, and it is the term a single promoted
checkpoint cannot see.

One arm does not swing: CTDE-Comm's block SD is 0.026, its range 0.317–0.399, and it is first or second in
six of the ten blocks. The four new blocks doubled plain CTDE's between-block SD (0.043 → 0.086) and more
than tripled DTE's (0.026 → 0.084) while leaving Comm where the six-block pool had it (0.025 → 0.026), which
is the strongest thing this section can say about any architecture and is still not a separation from
CTDE-VD.

### The pooled order is the fight order, not the buzzer order

38.2 % of these matches ran to the 90 s clock, so a pooled win rate mixes "won the fight" with "was most
alive at the buzzer" — the concern item 8 of the audit's open-work list raises. Splitting the same 30,000
matches by how they ended (a column `scripts/report_cross_arena.py` prints):

| Architecture | Wipeout | Timeout | Drawn | Pooled | Wipeout − timeout |
|---|---:|---:|---:|---:|---:|
| CTDE-Comm | 0.394 (8,840) | 0.334 (5,729) | 0.000 (431) | 0.359 | **+0.060** |
| CTDE-VD | 0.344 (8,614) | 0.336 (5,930) | 0.000 (456) | 0.331 | +0.008 |
| CTDE | 0.338 (8,839) | 0.310 (5,704) | 0.000 (457) | 0.317 | +0.029 |
| CTDE-CAC | 0.318 (8,944) | 0.339 (5,565) | 0.000 (491) | 0.315 | −0.020 |
| DTE | 0.300 (8,671) | 0.356 (5,770) | 0.000 (559) | 0.310 | **−0.055** |
| CTE | 0.305 (8,934) | 0.326 (5,649) | 0.000 (417) | 0.304 | −0.020 |

The wipeout column reproduces the pooled ranking to within one swap (CTDE above CTDE-CAC among decided
fights), so the result is not an artefact of survival: the arm that finishes fights best also wins the most.
What the split does show is a second axis, and at ten blocks it is sharper than at six — CTDE-Comm's advantage
is 0.060 larger among fights than among clock-outs, while DTE wins a 0.055 *higher* share of timeout matches
than of wipeouts, which is what a survive-and-wait strategy looks like. It also localises the fall DTE took
between the two pools: its rate among finished fights went 0.355 → 0.300 while its rate among clock-outs went
0.370 → 0.356, so the four new blocks did not find a DTE that survives less, they found one that finishes
less. It is descriptive: every corrected significance in this section is computed on all matches together.

### The slot effect, measured at scale

Pooled over 90,000 team-matches per slot, with every architecture spending exactly one third of its matches
in each:

| Slot | Pooled win rate |
|---|---:|
| Team 1 | 0.224 |
| Team 2 | 0.257 |
| **Team 3** | **0.488** |

All six architectures do best in Team 3 regardless of what they are; within an architecture the gap between
its best and worst slot is 0.20–0.30. The arena's three spawn centres are two far corners and the middle of
the near edge, and the obstacle layout is not three-fold symmetric, so the third position is objectively
worth about twice a corner. Documented as [A-32](11_code_audit.md#the-arena-spawn-geometry-is-not-symmetric).

It also explains a scare during development: the first version of this harness passed the paradigms in
alphabetical order rather than the recorded order, which moved CTDE-Comm from 0.253 to 0.700. That looked
like a broken instrument and was in fact a correct instrument measuring a biased arena.

The rotation makes the pooled comparison fair in expectation, but the slot effect inflates the variance of
every number here and of every number in [§ 8.1](#replicated-study), and is a plausible contributor to the
0.12–0.22 between-seed spread that makes the study's own ranking unresolvable.

### The hardest limit of this comparison <a name="cross-arena-limits"></a>

**Closed:** each architecture is represented by ten independently trained networks — every replicate either
experiment produced — the checkpoints are versioned, and a reader can rebuild
`results/cross_arena/blocks10.csv` from them with the fifty-run loop of
[§ 9.3](09_reproducibility.md#93-commands) run over ten blocks. Re-merging the fifty run directories
reproduces the versioned CSV, so the pooled table is derived data and not a transcription. The earlier pools
stay committed because they are the inputs of other statistics: `results/cross_arena/blocks.csv` and
`blocks6.csv` feed the one-set, three-set and six-set agreement figures of
[§ 8.11](#absolute-strength), and `blocks6.csv` is the peer pool the arena-v2 re-measurement of
[§ 8.12](#arena-v2-pool) is compared against. The lesson of the −0.04 in § 8.11 is that a mismatch between
the two replication counts, not either pool, produced that number — which is why every comparison below names
the count on both sides.

**Still open, in order of what it costs:**

* **n = 10 is the whole trained population and still not convergence.** Every doubling has moved the table:
  2 separations at one block, 8 at three, 5 at six, 4 at ten, with the robust core going 2 → 4 → 3 → 3. What
  has stopped moving is the top arm (CTDE-Comm first in every one of the five match streams and first or
  second in six of the ten blocks) and the fact that the bottom of the table is not separated from the
  middle. What has not stopped moving is everything between: DTE went from the top band to fifth, CTDE-VD
  from fifth to second, and the between-block SD is now 0.026–0.086 on ten draws. There is no eleventh block
  to play — the study trained ten seeds per experiment and all of them are in this pool — so the next move on
  this axis has to come from more matches per block, more seeds per training run, or a different
  configuration, which is what [§ 8.12](#arena-v2-pool) and [§ 8.13](#no-dr-pool) provide at their own counts.
* **Block pairings are not balanced across experiments.** A block is one experiment-1 seed times one
  experiment-2 seed, and the ten pairings used are ten different (S, M) combinations but not a full or
  orthogonal design. A cross-experiment comparison still cannot fully separate "this exp-1 replicate was
  strong" from "this exp-1 × exp-2 pairing interacted"; with ten of the hundred possible pairings, it cannot
  average the interaction away either.
* **It is one configuration — and three of its axes have now been varied, two of them at lower replication.**
  The numbers above inherit the spawn bias, the 90 s clock, hidden width 128 and domain randomisation on. Two
  have been re-measured at the same replication: the arena-v2 replay covers all ten blocks and the same sixty
  networks, so § 8.12 is matched on both sides and finds the top of this ordering intact and its bottom
  swapped; the `no_dr` replay now does too, after the arm was re-trained to ten seeds, and it also reorders —
  plain CTDE rises from third to first and CTDE-Comm falls from first to fourth
  ([§ 8.13](#no-dr-pool)). The capacity arms cannot be matched: checkpoints trained at width 64 and 256 exist
  for three blocks each, because those arms trained three seeds, and they reorder the table as well —
  CTDE-Comm falls from first to fifth at half width ([§ 8.13](#capacity-pool)) while at double width CTDE-CAC
  drops from fourth to last. Three blocks is a weaker instrument than ten, so those are demonstrations that the
  ordering is configuration-conditional, not measurements of by how much. The `no_dr` arm is the counterexample
  to that sentence: its three-block reading put CTE second, and seven more blocks moved it back to sixth.

### What this adds to the conclusions

The cross-experiment design removes the co-adaptation confound, balances slots, uses a deterministic
instrument and a paired test that respects the dependence between arms. Over 30,000 matches and ten
independently trained networks per architecture — every replicate the study produced: **CTDE-Comm is above
four of the other five arms, and no other pair separates after Bonferroni correction.** Four of fifteen pairs
clear the corrected threshold and three of those four survive removing any one checkpoint set.

That is a narrower claim than the six-block version of this section made, and it came at a price the section
now documents rather than hides: three of the five pairs that table reported as separated were not separated
once four more trained networks were added, and the two-band picture ("Comm and DTE above, CTE below")
collapsed into one band with a top arm in it. The defensible cross-experiment statement is therefore about
learned communication and not about a ranking of the other five, with the leave-one-block-out column printed
beside every pooled p so the next configuration can be compared against this one line by line.

---

## 8.11 Absolute strength against a fixed random pool <a name="absolute-strength"></a>

Every win rate above is **relative**: an arm beating two other arms that trained against it. That is why
nothing in [§ 8.1](#replicated-study) or [§ 8.10](#cross-arena) can be placed next to a number from the
literature. `scripts/run_absolute_eval.py` measures the other thing: one trained team, two teams whose
controllers draw uniformly from the action space, and a floor that does not depend on who else was in the run.

Three design points before the numbers.

* **The opponents are drawn, not argmax'd.** The greedy action of an untrained network is a near-constant
  policy ([A-30](11_code_audit.md#greedy-evaluation-of-an-untrained-network-is-not-random-play)), so a
  "random" opponent read off untrained weights would be a stationary target rather than a random one. The
  controller here is the real class with its action selection replaced by a uniform draw.
* **The null is 0.330, not 1/3.** Each arm spends nearly a third of its matches in each spawn slot, and the
  slots are not equal: [§ 8.9](#random-baseline) measured three *mutually random* teams splitting
  0.257 / 0.270 / 0.463 by slot. Averaged over the rotation that gives **0.3300**, which is close to 1/3 by
  construction rather than by symmetry — and it is the matched comparison, because a random focal team in
  that baseline run also faced two random opponents.
* **Ten checkpoint sets, 750 matches per architecture.** `results/absolute_ten/` plays each arm's ten
  independently trained replicates — the same blocks as [§ 8.10](#cross-arena), which is every replicate the
  study produced — over three harness seeds at 25 matches per architecture per block per seed. The rotation
  is not exactly balanced, because 25 is not a multiple of 3: the pooled slot counts are 270 / 240 / 240 per
  arm. Re-computing each arm's pooled rate with the three slots weighted equally moves it by at most 0.0034
  (DTE, 0.6067 to 0.6100) — worth less than a fortieth of the between-architecture spread it could distort.
  Three earlier artefacts are kept — `results/absolute_six/` (six blocks, the headline until the pool grew),
  `results/absolute_blocks/` (three blocks) and `results/absolute/` (the promoted set alone) — because their
  history is the lesson of this section.

### Every arm clears the floor

Pooled over the ten checkpoint sets:

| Rank | Architecture | Win rate vs random | 95 % CI | Excess over the matched null | Losses | Draws | SD across blocks |
|---|---|---:|---|---:|---:|---:|---:|
| 1 | **CTDE-Comm** | **0.760** | [0.728, 0.789] | +0.430 | 0.240 | 0.000 | **0.026** |
| 2 | CTDE | 0.725 | [0.692, 0.756] | +0.395 | 0.275 | 0.000 | 0.150 |
| 3 | CTDE-VD | 0.696 | [0.662, 0.728] | +0.366 | 0.304 | 0.000 | 0.090 |
| 4 | CTDE-CAC | 0.679 | [0.644, 0.711] | +0.349 | 0.321 | 0.000 | 0.117 |
| 5 | CTE | 0.649 | [0.615, 0.683] | +0.319 | 0.347 | 0.004 | 0.101 |
| 6 | **DTE** | 0.607 | [0.571, 0.641] | +0.277 | 0.388 | 0.005 | 0.200 |

Every interval excludes the matched null, so training helps under every information-flow paradigm — but the
spread is the story, and at ten sets it is larger than the six-set pool showed: five of the six arms move by
0.09–0.20 across checkpoint sets, while **CTDE-Comm moves by 0.026**. It is the only architecture here whose
absolute strength looks like a property of the design rather than of the run that produced it, and that is the
same stability it shows against trained peers (block SD 0.026 in [§ 8.10](#cross-arena)) — the two instruments
agree on which arm is reproducible even where they disagree on the order of the other five.

Matches are short and decided by elimination: median 9.4–11.6 s of the 90 s cap, 7 draws in 4,500 matches.
Against random opponents the buzzer regime barely exists, which is part of why this scale is cleaner than the
peer-relative one.

### The two opponent pools order the architectures the same way

Ranking the same six architectures — and now the same **ten** checkpoint sets on both sides, which is the
matched comparison this section's own history says it requires:

| Architecture | Rank vs random | Win rate vs random | Rank vs trained peers | Pooled win rate vs peers |
|---|---:|---:|---:|---:|
| CTDE-Comm | 1 | 0.760 | 1 | 0.359 |
| CTDE | 2 | 0.725 | 3 | 0.317 |
| CTDE-VD | 3 | 0.696 | 2 | 0.331 |
| CTDE-CAC | 4 | 0.679 | 4 | 0.315 |
| CTE | 5 | 0.649 | 6 | 0.304 |
| DTE | 6 | 0.607 | 5 | 0.310 |

Spearman **+0.886**, Pearson **+0.787** (`run_absolute_eval.py --compare-pool results/cross_arena/blocks10.json`,
both recorded in the artefact). Two of the six positions differ between the scales — CTDE and CTDE-VD exchange
second and third, CTE and DTE exchange fifth and sixth — and the head of one scale is the head of the other.
That is corroboration the peer-relative ordering never had: the two measurements share an engine and nothing
else, no opponent, no reward logic, no tie in the comparison.

Agreement is high at every **matched** replication count and does not increase monotonically:

| Checkpoint sets measured | Absolute win rates vs peer win rates, same sets |
|---:|---|
| 1 (promoted set only) | +0.41 |
| 3 | +0.94 |
| 6 | +0.77 |
| 10 (every replicate the study produced) | **+0.886** |

The mismatched case is the one this table deliberately excludes, and it is worth keeping on the record
because it is the error this section already made once: the six-set absolute rates recomputed against the
**ten-block** peer pool — six sets against ten, so the two sides no longer measure the same populations — give
Spearman **+0.66**, Pearson +0.74, where the matched ten-vs-ten comparison of the same peer pool gives
+0.886. Reading a peer pool across replication counts cost 0.23 of rank correlation without changing a single
match.

### The correction that produced this result

The first version of this section, run on one checkpoint set, reported the opposite: that the two scales were
**uncorrelated** (Spearman −0.04), with CTE last against trained peers and second against random play. That
number was wrong in a specific, instructive way — it compared one checkpoint set's absolute ranks against
three sets' pooled peer ranks. A scope mismatch, not a property of the arena: the same promoted set,
compared against the peer results for that same set, gives +0.41.

It was also the atypical block. On `exp1_seed9+exp2_seed2` — the block whose checkpoints are byte-identical to
the promoted set — plain CTDE reads 0.493 against random play and CTE 0.773, the two arms exactly reversed
relative to the six-set picture; the promoted-set artefact itself gives 0.476 and 0.747 for the same networks
at 450 matches per arm instead of 75, which is the same lesson one level down. Those are the same two
architectures whose *peer* positions moved when blocks were added
([§ 8.10](#cross-arena-limits)).

The general point is the one this repository keeps having to learn: **a single replicate destroys the
relationship between two independent measurements of the same six networks**, and 450 matches inside that
replicate is not what limits it. Both earlier artefacts stay in the repository, and the numbers they produced
are quoted here rather than removed.

### Slot sensitivity, and one cell that is not an architecture effect

Pooled over the six sets, the trained team wins 0.666 / 0.625 / 0.804 from Team 1 / 2 / 3 — the same direction
as the round-robin's 0.217 / 0.259 / 0.492, compressed because half the field is random noise. Per
architecture, the best-to-worst slot gap is 0.06–0.31.

The sharpest cell in the whole instrument is plain CTDE from the Team 2 corner in the promoted block:
**0.118**, against 0.765 and 0.745 for two other blocks' CTDE in the same slot, and 0.270 for a purely random
team there. A checkpoint of the CTDE architecture therefore lost to uniform noise from one corner more often
than noise loses to noise, while two other checkpoints of the same architecture won three quarters of such
matches. The six-set value for that cell is 0.653, unremarkable. It is a property of one network, not of
centralised training with decentralised execution.

### Against a scripted opponent <a name="scripted-opponents"></a>

Uniform noise is a floor, not a reference: every arm clears it by a wide margin, so it cannot say whether
the trained teams are *good*. `ScriptedTeamController` (`src/marl_arena/controllers/scripted.py`) is the
smallest opponent that plays the game on purpose — each agent turns to the nearest living enemy, closes to
firing range and fires — with no learning, no randomness of its own and no run in common with any arm.
`run_absolute_eval.py --opponent scripted` plays the same ten blocks, three harness seeds and 25 matches per
cell as the random pool, with two scripted teams in place of the two random ones (`results/scripted_ten/`,
4,500 matches):

| Rank | Architecture | Win rate vs scripted | 95 % CI | Losses | Draws | Median match (s) | SD across blocks |
|---|---|---:|---|---:|---:|---:|---:|
| 1 | DTE | 0.347 | [0.314, 0.381] | 0.625 | 0.028 | 9.6 | 0.094 |
| 2 | CTDE-Comm | 0.321 | [0.289, 0.356] | 0.677 | 0.001 | 9.0 | **0.020** |
| 3 | CTDE-VD | 0.312 | [0.280, 0.346] | 0.653 | 0.035 | 10.1 | 0.044 |
| 4 | CTE | 0.300 | [0.268, 0.334] | 0.689 | 0.011 | 8.2 | 0.073 |
| 5 | CTDE-CAC | 0.283 | [0.252, 0.316] | 0.693 | 0.024 | 9.4 | 0.085 |
| 6 | **CTDE** | **0.248** | [0.218, 0.280] | 0.727 | 0.025 | 13.4 | 0.052 |

**The trained arms are roughly as strong as a hand-written heuristic.** Averaged over the six arms the trained
team wins 0.302 against two scripted teams, below the 0.330 that a team of equal strength would take from the
same slot rotation, and its win rate by spawn slot — 0.204 / 0.257 / 0.457 — is almost exactly the
0.257 / 0.270 / 0.463 that three *mutually random* teams split ([§ 8.9](#random-baseline)). Against this
opponent a trained policy is, to a first approximation, one more team of the same strength: whatever the six
architectures learned beyond "find the nearest enemy and shoot it" is not enough to beat the rule that does
only that.

**The order is a third order.** Against scripted opponents DTE is first and plain CTDE last, which is neither
the random pool's order (Spearman −0.26) nor the trained-peer pool's (+0.09). One pair separates on the
block-paired test the coupled design calls for — CTDE-Comm above CTDE in all ten blocks, exact sign-flip
p = 0.002 against a Bonferroni bar of 0.0033 over fifteen pairs — and no other pair does (the next, CTDE-VD
above CTDE, p = 0.020). CTDE-Comm is again the arm whose result moves least across training blocks (SD 0.020,
against 0.044–0.094), which makes three instruments — trained peers, uniform noise and a scripted rule — that
agree on Comm's *reproducibility* while disagreeing on where every arm ranks.

Plain CTDE is the instructive case: first against noise in the `no_dr` pool and second in the committed one,
last here, with the longest matches of the six (13.4 s median against 8.2–10.1 s). It survives longer and
wins less — the signature of a policy that avoids fights a target-seeking opponent is happy to finish.

### What this section can and cannot support

**Can:** that all ten trained replicates of every architecture beat uniform-random play by an interval that
excludes the matched null (+0.277 to +0.430); that the two opponent pools rank the six architectures the same
way at every matched replication count (+0.41, +0.94, +0.77, +0.886); and that CTDE-Comm's strength is the
only one that does not depend on which run produced it (block SD 0.026 against 0.090–0.200 for the other
five).

**Cannot:** place any number here against a published result — uniform-random play in this arena is not any
paper's baseline, and the [scripted opponent](#scripted-opponents) is this repository's own rule, not a
shared benchmark — there is still no second game; say that CTE's 0.649 makes it weak, since it is +0.319 over
its own matched null; or read the agreement as
significance — [§ 8.10](#cross-arena) still cannot separate the middle three from each other, and two of the
six positions differ between the scales.

---

## 8.12 Arena v2: what happens when surviving the clock is not a win <a name="arena-v2"></a>

Two of the four remedies chapter 10 names as the reason the study cannot resolve an architecture ranking
were about the objective rather than the statistics: the alive bonus dominates the discounted return
([§ 4.4.1](04_mdp_formalisation.md#441-reward-scale-versus-horizon)), and a third of matches are decided by
the 90 s clock, where winning means "most alive at the buzzer"
([§ 8.1](#two-regimes)). Both are now configuration, not source
([A-34](11_code_audit.md#the-termination-and-reward-knobs-are-configurable)), so both were tested.

`scripts/run_arena_v2_campaign.sh` re-runs the whole replicated study — 10 seeds x 2 experiments, 500,000
steps, slot rotation, 150 held-out greedy matches per replicate — changing exactly three keys:

| Key | Committed arena | Arena v2 |
|---|---:|---:|
| `REWARD_ALIVE_BONUS` | 0.015 | 0.0015 |
| `REWARD_ALIVE_DECAY_HALF_LIFE_S` | 0 (off) | 30 |
| `TERMINATION_CAP_AWARDS_WIN` | true | false |

Survival is worth a tenth as much and halves every 30 s of the match, and a match that runs to the clock is
a **draw** instead of a win for whichever team has more agents standing. Everything else is the same code,
the same seeds and the same budget; wall clock was 104.3 min for the 20 runs at 20-way concurrency (the
committed study took 117.5 min), and `results/study_v2/` holds the aggregates.

### The draw regime is larger than the timeout count suggested

Under the committed rule, held-out matches ended in a draw 4.1 % of the time in experiment 1 and 2.0 % in
experiment 2 — because a clock-out already had a winner. With the rule off, the same replicates fail to
produce a winner in **44.3 %** (experiment 1, range 20.0–87.3 % across seeds) and **39.0 %** (experiment 2,
22.0–70.7 %) of held-out matches.

That is the direct measurement of the confound the two-regimes analysis inferred from median match durations:
roughly four matches in ten of the study's headline response variable were awarded by the buzzer, not won by
elimination. One replicate (`exp1_seed2`) is an extreme case: 87 % of its held-out matches are draws under
v2, and its three teams read 0.073 / 0.040 / 0.013 wins (CTDE / CTE / DTE), against 0.220 / 0.240 / 0.527
for the same seed in the committed arena, where a clock-out still had a winner.

### Win rates fall by about the draw share, and nothing separates

| Experiment | Paradigm | Committed win rate (SD) | Arena v2 win rate (SD) | SD of the change |
|---|---|---:|---:|---:|
| 1 | CTDE | 0.326 (0.187) | **0.212** (0.155) | −0.114 |
| 1 | DTE | 0.381 (0.191) | **0.176** (0.148) | −0.205 |
| 1 | CTE | 0.252 (0.122) | **0.169** (0.134) | −0.083 |
| 2 | CTDE-VD | 0.367 (0.171) | **0.255** (0.208) | −0.112 |
| 2 | CTDE-Comm | 0.331 (0.218) | **0.166** (0.185) | −0.165 |
| 2 | CTDE-CAC | 0.282 (0.182) | **0.189** (0.099) | −0.093 |

No seed-level paired comparison reaches significance in either experiment under v2 — experiment 1 gives
*p* = 0.528 and 0.646 for CTDE against CTE and DTE, experiment 2 gives *p* = 0.750 and 0.439 — and the
forward-power column is as prohibitive as ever (~246 to ~10,662 replicates). The match-level Fisher test,
which [§ 8.1](#statistical-significance-historical) already shows to be anti-conservative on
these data, calls CTDE above both CTE (*p* = 0.0034) and DTE (*p* = 0.0144) in experiment 1; that is
reported as the instrument's opinion, not as a result.

**The ranking of experiment 1 flips** — DTE first under the committed rule, CTDE first under v2 — but the
difference is 0.036 with an SD of 0.240, so the flip is well inside the noise the study has been reporting
all along. It is the same lesson as [§ 8.1](08_results.md#leave-one-out), arrived at from the other side: an
ordering that survives neither a different replicate nor a different rule is not a measurement of the
architectures.

### What the change did *not* do

Three expectations from the diagnosis, and what the data says:

* **Variance was expected to shrink; it barely did.** Mean between-seed SD goes from 0.167 to 0.146 in
  experiment 1 and 0.190 to 0.164 in experiment 2 — a 10–13 % reduction against a spread that is still
  smaller than the differences between arms in the committed arena. The instability is not in the buzzer —
  and, as [§ Which remedy](#which-remedy) later measured, a large share of it is the spawn the readout assigns
  each arm rather than training.
* **Engagement was expected to rise once survival paid less; it is mixed.** CTDE fires 140.3 shots per
  match under v2 against 101.2 under the committed rule and eliminates more (2.27 vs 1.97), but CTE fires
  *less* (107.4 vs 121.7) and DTE eliminates *fewer* agents (1.72 vs 1.95). Making survival cheap does not
  reliably buy aggression at this reward scale, which weakens the "no cost for not engaging" reading that
  motivated the knob.
* **The two experiments did not converge on one story.** In experiment 2 the order of CTDE-Comm and CTDE-CAC
  swaps relative to the committed arena while VD stays first, so the v2 ranking is not a cleaned-up version
  of the v1 ranking in either experiment.

### The same 60 networks, played under the v2 rule <a name="arena-v2-pool"></a>

Retraining the study under v2 changes the rule *and* what converges under it, so its null result cannot be
attributed to either. The rule alone is separable now, because A-34 made it configuration and the round-robin
checkpoints are versioned: `bash scripts/run_pool_v2_campaign.sh` exports
`REWARD_ALIVE_BONUS=0.0015 REWARD_ALIVE_DECAY_HALF_LIFE_S=30 TERMINATION_CAP_AWARDS_WIN=false` and replays
the blocks over the same five harness seeds, and `bash scripts/run_pool_v2_ten_block.sh` extended it to all
ten. **30,000 matches, `results/cross_arena/v2_blocks.csv` — the same population of trained networks as
[§ 8.10](#cross-arena), so this is a matched comparison on both sides.**

The control is exact, and it is worth stating because it validates the whole instrument: **17,614 matches
ended in a wipeout in both pools — the same number — and every arm's wipeout-only win rate is identical to
four decimals** (0.3937 CTDE-Comm, 0.3442 CTDE-VD, 0.3382 CTDE, 0.3183 CTDE-CAC, 0.3054 CTE, 0.3004 DTE).
Same networks, same streams, same fights: a frozen policy's trajectory does not depend on how a
clock-out is scored, so the two pools contain the same 6,000 matches with the same mean duration of 81.3 s.
The only thing that moved is what the other 12,386 are called: `timeout` 11,449 → 0 and `draw` 937 → 12,386.

| Architecture | Committed rule, ten blocks | v2-rule pool, ten blocks | change |
|---|---:|---:|---:|
| CTDE-Comm | 0.359 | 0.232 | −0.127 |
| CTDE-VD | 0.331 | 0.198 | −0.133 |
| CTDE | 0.317 | 0.199 | −0.118 |
| CTDE-CAC | 0.315 | 0.190 | −0.125 |
| DTE | 0.310 | 0.174 | −0.136 |
| CTE | 0.304 | 0.182 | −0.122 |

Four things follow, and the first is a correction this section published at six blocks.

1. **The top of the ordering does not depend on the buzzer rule; the bottom does.** CTDE-Comm is first under
   both (0.359 and 0.232), and under v2 it is separated from *all five* other arms — including CTDE-VD,
   against which the committed rule cannot make the call (0.051). At six blocks this section could say
   "Comm first and CTE last under both rules"; with ten blocks the last place swaps — CTE is sixth under the
   committed rule, DTE sixth under v2 — and the pair that swaps is exactly the one neither pool separates
   (`CTE vs DTE` at *p* = 0.0100 committed, 0.384 under v2). The
   endpoints that survive are therefore "one arm above the field" and "two arms at the bottom that no rule
   can rank", not a preserved order.
2. **Levels fall by almost exactly the share of matches that stops having a winner** (every arm −0.118 to
   −0.136, against a draw share that rises from 3.1 % to 41.3 %), so the pooled win rate is not comparable
   across the two instruments — which is why nothing here quotes a cross-pool difference as an effect size.
3. **More pairs separate under v2, not fewer: 8 of 15 against 4**, and all four of the committed ones
   survive. The four that appear are CTDE above DTE (3.01e-06), CTDE-VD above DTE (1.58e-04), CTDE-Comm
   above CTDE-VD (1.21e-03) and CTDE-VD above CTE (2.49e-03). DTE is in two of the four and falls to last;
   nothing here explains *why* — the pools differ in one rule and nothing else — so the honest statement is
   that the number of separations, and which arm sits at the bottom, is a property of the rule as much as of
   the architectures.
4. **The leave-one-block-out core is nested, not shifted.** Three pairs are robust under the committed rule
   (Comm > CTDE, Comm > CTDE-CAC, Comm > CTE) and all three are robust under v2 as well, which adds
   Comm > DTE to make four. Between-block SD is 0.036–0.063 under v2 against 0.026–0.086 under the committed
   rule: the rule that ends every undecided match as a draw *tightens* the checkpoint-to-checkpoint spread,
   which is what it should do if part of the committed pool's variance is the clock awarding wins to
   whichever arm happens to be alive rather than to whichever fought better.

So the accounting of [§ 8.12's standing](#standing-of-this-section) sharpens rather than changes: about four
matches in ten of the headline readout were decided by the clock, and the *top* of the ranking was not one of
the things the clock decided — but the bottom of it was. What the v2 retraining did change — everything
falling into noise — is therefore attributable to the policies a de-weighted survival bonus converges to,
not to the draw rule applied to the same policies.

### Standing of this section

Arena v2 is **not** the committed configuration: every other number in this document, including
[§ 8.10](#cross-arena) and [§ 8.11](#absolute-strength), is the default arena, and the defaults are the old
constants ([A-34](11_code_audit.md#the-termination-and-reward-knobs-are-configurable) is about the knobs
existing, not about them being on). The v2 replicates were trained before `run_summary.json` recorded
`domain_randomization`; domain randomisation was on in both campaigns, so the comparison holds, and the
three ablations queued behind this one (`scripts/run_ablation_campaign.sh`) do record it.

What v2 does settle is the accounting: the repository can now state what fraction of its headline response
variable was decided by the clock rather than by fighting (about four matches in ten), and that removing
that route does not resolve the ranking — it lowers every win rate, leaves the spread almost as large, and
moves the top of experiment 1 inside noise.


## 8.13 Configuration ablations: one key at a time <a name="ablations"></a>

The study fixes every knob by convention and varies only the paradigm, which the protocol calls a control.
A control that is never varied cannot say whether the ranking came from the paradigm or from the
configuration. Three arms re-train experiment 1 **and** experiment 2 at 500,000 steps — `no_dr` on seeds 1
through 10, the two capacity arms on seeds 1, 2 and 3 — using the same seed numbers as the committed study, so
the paradigm-to-slot rotation matches the control seed by seed and every comparison is paired. `no_dr` is at
the control's full replication because [item 13 of the open-work list](11_code_audit.md#open-work-suggested-measurements)
was closed by re-training it; the capacity arms are three seeds short in the tables below, which are the PyTorch ones, and have since
been re-trained to ten seeds on the JAX runtime ([below](#capacity-ten)).

| Arm | Key | Control → arm |
|---|---|---|
| `no_dr` | `DOMAIN_RANDOMIZATION` | true → false |
| `narrow_64` | `RL_HIDDEN_DIM` | 128 → 64 |
| `wide_256` | `RL_HIDDEN_DIM` | 128 → 256 |

**The knobs were checked before their results were believed.** Actor parameter counts read back from the
saved checkpoints are 9,545 / 35,465 / 136,457 for the three widths, and every `no_dr` run records
`"domain_randomization": false` in its own `run_summary.json`. The second is only possible because of
[A-33](11_code_audit.md#the-study-runner-overrode-the-domain-randomisation-knob): before that fix the arm
would have re-trained the control and the difference would have been reported as an effect.

Reproduce with `python scripts/report_study.py --results-dir results/ablation_no_dr --compare-to results/study`
(same for the other two arms).

### A configuration key moves the outcome more than a paradigm does

Held-out greedy win rate, paired against the control on the same seed number. `no_dr` is paired on ten seeds
— every seed the control has — and the two capacity arms on the three they trained, so the control column is
not the same number in the two tables: it is the control's mean **over the seeds that arm shares with it**.

**`no_dr`, paired on seeds 1–10:**

| Paradigm | Control | `no_dr` | Δ | *t* | *p* | seeds below control |
|---|---:|---:|---:|---:|---:|---:|
| **exp1** CTDE | 0.326 | 0.400 | +0.074 | +0.82 | 0.432 | 3/10 |
| **exp1** CTE | 0.252 | 0.262 | +0.010 | +0.09 | 0.927 | 6/10 |
| **exp1** DTE | 0.381 | 0.220 | **−0.161** | −2.39 | 0.041 | 7/10 |
| **exp2** CAC | 0.282 | 0.254 | −0.028 | −0.30 | 0.768 | 5/10 |
| **exp2** Comm | 0.331 | 0.216 | −0.115 | −1.60 | 0.144 | **8/10** |
| **exp2** VD | 0.367 | 0.385 | +0.018 | +0.17 | 0.868 | 6/10 |

**`narrow_64` and `wide_256`, paired on seeds 1–3:**

| Paradigm | Control | `narrow_64` | Δ | *p* | `wide_256` | Δ | *p* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **exp1** CTDE | 0.478 | 0.438 | −0.040 | 0.750 | 0.491 | +0.013 | 0.774 |
| **exp1** CTE | 0.184 | 0.120 | −0.064 | 0.255 | 0.124 | −0.060 | **0.016** |
| **exp1** DTE | 0.320 | 0.351 | +0.031 | 0.894 | 0.373 | +0.053 | 0.340 |
| **exp2** CAC | 0.318 | 0.302 | −0.016 | 0.916 | 0.320 | +0.002 | 0.965 |
| **exp2** Comm | 0.353 | 0.333 | −0.020 | 0.737 | 0.280 | −0.073 | 0.076 |
| **exp2** VD | 0.302 | 0.331 | +0.029 | 0.703 | 0.382 | +0.080 | 0.276 |

"below" counts the arm's seeds that landed under the control's value on the same seed. With 18 comparisons the
corrected threshold is alpha = 0.0028 and **no cell in either table is significant** — one, DTE at *p* = 0.041,
reaches nominal p < 0.05. What carries the finding is the size of the columns, not their p-values:

* **The largest single-key move is 0.161** (DTE, `no_dr`) and the second is 0.115 (CTDE-Comm, `no_dr`). For
  scale, the entire between-paradigm spread in the ten-seed study is 0.129 in experiment 1 (DTE 0.381 over CTE
  0.252) and 0.085 in experiment 2 (VD 0.367 over CAC 0.282). **One configuration key still moves these
  outcomes further than the thing the study was built to measure** — but by 0.032, not by the 0.124 the
  three-seed reading appeared to show.
* **The three-seed version of this table had the sign of its biggest effect wrong.** It reported CTDE at
  −0.193 (control 0.478 → arm 0.284): turning domain randomisation off looked catastrophic for plain CTDE.
  Paired on the full ten seeds, the same arm reads **+0.074**, the control's mean is 0.326 rather than 0.478,
  and CTDE is the one architecture `no_dr` leaves *above* the field. Three seeds did not understate the effect,
  they inverted it. The largest move at three seeds, Comm at −0.253, is −0.115 at ten: the same direction, less
  than half the size, and the least consistent one in the table — Comm is below the control on 8 of 10 seeds.
  Plain CTDE, which the three-seed reading had placed second in experiment 1 — level with CTE and 0.193 under
  its own control — is that experiment's best arm under `no_dr`, at 0.400.
* **The rankings still reorder, less completely than before.** In experiment 1 the control reads DTE > CTDE >
  CTE and `no_dr` reads CTDE > CTE > DTE: two of the three pairwise orderings flip, and the control's best arm
  finishes last. In experiment 2 the control reads VD > Comm > CAC and `no_dr` reads VD > CAC > Comm — the top
  stays put and the bottom two exchange. The three-seed version said both experiments inverted; at ten seeds
  one reorders and one swaps a pair.
* **Capacity is nearly free, which is the opposite of what the parameter counts suggest.** Halving the
  network costs at most 0.064 and changes no ranking. Doubling it is similarly mild, and in both
  directions the arms stay within the seed-to-seed noise the study already reports (between-seed SD
  0.122–0.218 in the ten-seed run). A reader who inferred "CTDE-Comm loses because its critic is too
  small" from the parameter table would be wrong in the direction of that inference. These two arms are the
  ones still measured on three seeds, and the sign flips above are the reason that is treated as a limit
  rather than as enough.

### The capacity arms at ten seeds, on the JAX runtime <a name="capacity-ten"></a>

The three-seed tables above cannot carry a capacity claim, and their seeds were trained on the PyTorch
runtime that no longer exists. `scripts/run_v3_campaign.sh` (phase E) re-trains both arms at seeds 1-10 on the
current JAX runtime (`results/ablation_jax_narrow_64/`, `results/ablation_jax_wide_256/`), and pairs them with
the JAX replication of the study ([§ 8.14](#v3)) as the control, so arm and control share the runtime, the
seeds and every other key:

| Paradigm | `narrow_64` | Δ vs 128 | *p* | width 128 (JAX) | `wide_256` | Δ vs 128 | *p* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **exp1** CTDE | 0.403 | +0.006 | 0.866 | 0.397 | 0.359 | −0.038 | 0.588 |
| **exp1** CTE | 0.245 | −0.020 | 0.721 | 0.265 | 0.262 | −0.003 | 0.974 |
| **exp1** DTE | 0.338 | +0.017 | 0.765 | 0.321 | 0.345 | +0.024 | 0.695 |
| **exp2** CAC | 0.292 | +0.058 | 0.276 | 0.234 | 0.378 | +0.144 | 0.160 |
| **exp2** Comm | 0.354 | −0.120 | 0.060 | **0.474** | 0.258 | **−0.216** | **0.003** |
| **exp2** VD | 0.305 | +0.043 | 0.380 | 0.261 | 0.351 | +0.090 | 0.330 |

**Width does nothing measurable to experiment 1** — every move is under 0.04 and every *p* above 0.58 — and
**one thing to experiment 2: CTDE-Comm is lower at both other widths**, on 9 of 10 seeds each way, and the
256 drop clears the corrected bar for 12 comparisons (alpha = 0.0042). Neither arm separates any pair inside
its own run (Friedman *p* = 0.72 and 0.67 in experiment 1, 0.79 and 1.00 in experiment 2).

Read that against the four measurements of CTDE-Comm at 500,000 steps that now exist — 0.331 (width 128,
PyTorch), 0.354 (64, JAX), **0.474** (128, JAX) and 0.258 (256, JAX) — and the honest reading is that the
outlier is the control, not the arms: the JAX width-128 replication drew a Comm that leads its experiment,
and two neighbouring widths and the other runtime did not. A capacity effect that is non-monotone in width and
peaks exactly at the default is possible, but ten seeds per cell cannot tell it from one favourable draw of the
control. What the ten-seed arms do settle is the three-seed reading's direction: the largest three-seed move,
CTE −0.060 at width 256 (*p* = 0.016), is −0.003 at ten.

### The arms play a different game, not only a different score

The behavioural columns show the configuration changes *what the policies do*, which matters for how much
weight their win rates can carry:

* Turning domain randomisation off roughly **doubles mean survival** (18.4–25.0 s in the control to
  36.5–56.0 s) while eliminations fall (1.95–2.22 → 1.26–1.78 per match) and firing falls further still
  (93–122 → 27–96 shots per match). Normalised by the life the agents actually get, the collapse is the
  headline: **shots per second of alive time go from 1.34–1.94 to 0.21–0.78**, a drop of 1.8× to 8.2× per
  architecture and of at least a half in every one of them. With a fixed arena the agents do not finish each
  other; they stall. Those win rates
  are therefore more contaminated by the buzzer than the control's — 46.4 % of this arm's pool matches end on
  the clock against 38.2 % for the committed checkpoints ([below](#no-dr-pool)) — which
  [§ 8.12](#arena-v2) showed to be a large effect on its own. The two knobs interact through the termination
  rule, and neither arm's number can be read as pure fighting skill. At three seeds this bullet read "roughly
  triples, 13.9–21.8 s to 40.0–46.1 s"; the direction is the same and the magnitude was a third of a sample.
* `narrow_64` **doubles CTDE's firing rate** (95 → 203 shots per match) at lower accuracy (3.40 % → 1.82 %):
  a smaller network shoots more and hits less. The same pattern appears for CTE (60 → 154 shots).
* `wide_256` raises CTDE's accuracy to 4.64 % while cutting its volume to 59 shots — the opposite policy,
  same nominal win rate (0.491 against the control's 0.478). Two configurations reaching the same score by
  different means is exactly what makes the pooled win rate a weak summary.

### The arms' checkpoints are versioned, and their capacity is read out of the weights

Until now this section's evidence was its aggregates: `results/ablation_*/per_seed_metrics.csv` is
versioned, the policies behind it were not, so reproducing an arm meant retraining it — and replaying even
one of its matches meant having trained it. `scripts/version_campaign_checkpoints.py` copies the 96
checkpoints into `data/campaign_replicates/<arm>/<experiment>_seedN/` (35 MB added to Git, against roughly
70 min of wall clock per arm if a reader would rather re-derive them) and writes `MANIFEST.json` beside them.

The manifest matters more than the copies. A `.pt` in this repository stores
`{"paradigm", "actor"}` and nothing else, so **the width a network was trained at is not in the file** — and
two of these three arms are precisely about width. The manifest records, per set, the single override it was
trained under, the seed, steps, train seconds, held-out match count, and the hidden width read back out of
the first layer of each actor:

| Arm | Override | Sets | Width the weights show |
|---|---|---:|---|
| `no_dr` | `DOMAIN_RANDOMIZATION=false` | 20 | 128 |
| `narrow_64` | `RL_HIDDEN_DIM=64` | 6 | 64 |
| `wide_256` | `RL_HIDDEN_DIM=256` | 6 | 256 |

That is the first statement about the arms that does not depend on the campaign script's `env` line: the
capacity claimed in the table above is what the stored tensors say about themselves, and a test
(`tests/test_cross_arena_report.py::test_the_campaign_manifest_matches_the_weights`) re-derives it, the byte
counts and the SHA-256 of every one of the 96 files. It also re-derives the *coverage* — 20 sets for `no_dr`
(seeds 1–10 of both experiments) against 6 for each capacity arm — from the manifest's own seed lists rather
than from a constant in the test, because the constant was the defect: `version_campaign_checkpoints.py` used
to iterate a hard-coded `SEEDS = (1, 2, 3)`, so when the `no_dr` arm grew to ten seeds the versioning step
copied none of the new weights and reported success. [A-43](11_code_audit.md#an-arm-was-extended-and-the-versioning-step-silently-versioned-none-of-it)
is that story, and `run_cross_arena.py --campaign` now refuses any set that is not versioned instead of
quietly reading the git-ignored scratch.

Both pool instruments can now play an arm — `run_cross_arena.py --campaign no_dr --exp1-replicate 1
--exp2-replicate 1` and `run_absolute_eval.py --campaign wide_256 --blocks 1:1` — behind a guard that
refuses a set the running `RL_HIDDEN_DIM` cannot load, naming the export instead of leaving the shape error.
A campaign run's block label carries the arm (`no_dr:exp1_seed1+exp2_seed1`) because an ablation block and a
study block trained from the same two seeds are different policies, and pooling them under one label would
read as six match streams over three checkpoints rather than two over two.

### The no_dr checkpoints against the common pool <a name="no-dr-pool"></a>

The other half of the question, now that the arm's weights are versioned: play networks that were trained
without domain randomisation against the same six-way opponent pool, under the committed rule.
`bash scripts/run_no_dr_extension.sh` does it for all ten no_dr blocks (`no_dr:exp1_seed1+exp2_seed1` …
`no_dr:exp1_seed10+exp2_seed10`) over the five harness seeds — 30,000 matches, 90,000 team-matches,
`results/cross_arena/no_dr_blocks.csv`. That is the same replication count as
[§ 8.10](#cross-arena), which is what lets the reference column below be the headline table itself; the
three-block version of this subsection had to compare against a six-block subset instead, and said so.

| Architecture | Committed pool, ten blocks | no_dr pool, ten blocks | positions |
|---|---:|---:|---|
| CTDE | 0.317 | **0.354** | 3rd → **1st** |
| CTDE-CAC | 0.315 | 0.322 | 4th → 2nd |
| CTDE-VD | 0.331 | 0.302 | 2nd → 3rd |
| CTDE-Comm | 0.359 | 0.299 | **1st → 4th** |
| DTE | 0.310 | 0.279 | 5th → 5th |
| CTE | 0.304 | 0.269 | 6th → 6th |

Ten of fifteen pairs clear the Bonferroni bar (alpha = 0.00333) in this pool against **four of fifteen** in the
committed one, and four are robust to leaving a block out — CTDE > CTDE-VD, CTDE > CTE, CTDE > DTE and
CTDE-CAC > CTE — against three in the committed pool, all three of which involve CTDE-Comm. The committed
pool's entire ordering rests on one arm sitting above four others; the no_dr pool's rests on a different arm,
and it separates two and a half times as many pairs while doing so.

What makes the pool interesting is not the count of separations but the spread behind them:

| Architecture | Between-block SD, committed pool | Between-block SD, no_dr pool | ratio | the ten no_dr blocks, min – max |
|---|---:|---:|---:|---|
| CTDE-Comm | 0.026 | 0.115 | **4.5×** | 0.123 – 0.414 |
| CTE | 0.055 | 0.137 | 2.5× | 0.065 – 0.510 |
| CTDE-VD | 0.038 | 0.097 | 2.6× | 0.160 – 0.493 |
| CTDE-CAC | 0.074 | 0.129 | 1.7× | 0.129 – 0.615 |
| DTE | 0.084 | 0.111 | 1.3× | 0.112 – 0.453 |
| CTDE | 0.086 | 0.086 | 1.0× | 0.213 – 0.469 |

**Domain randomisation is doing something that looks like stability, not just level.** Five of the six arms
carry a larger between-block SD without it, by 1.3× to 4.5×; the sixth, plain CTDE, is the same on both scales
(0.086 to three decimals, 0.0859 against 0.0862 unrounded). One architecture's ten block levels span a factor of nearly five — CTDE-CAC wins 61.5 % of its
pool matches in one block and 12.9 % in another — on nothing but a different training seed. An architecture
comparison made of one training run per arm is therefore a much weaker statement when the arena was fixed
during training than when it was varied.

**This subsection replaced a three-block version, and the replacement is the finding.** The first version, 9,000
matches over blocks 1–3 — kept as `results/cross_arena/no_dr_blocks3.csv` and `.json`, and every number in this
paragraph is recomputed from it by `tests/test_docs_quote_the_ablations.py` — read: CTDE 0.386 first, CTE 0.316
**second** (from sixth), CTDE-VD and CTDE-CAC tied at 0.300, CTDE-Comm 0.243 fifth, DTE 0.203 last;
between-block SD up to 0.223 and "two to eight times" the committed pool's; nine of fifteen pairs separating and
two surviving leave-one-block-out. Seven more blocks changed most of that. CTE is sixth again — its 0.316 came from two of three
blocks landing above 0.400 — DTE is fifth rather than last, CTDE-Comm's fall is to fourth rather than fifth, and
CTDE-CAC rises rather than falls. DTE's SD, the smallest in the three-block table at 0.018, is 0.111 over ten
blocks: three draws did not merely misplace that arm, they made it look stable. What survives is the direction
of the spread claim at a lower magnitude, 4.5× rather than "up to eight times", and the top and bottom of the
order — CTDE first, CTE last — which is the pair the seven extra blocks agree on.

Three caveats are load-bearing. Every policy in a no_dr match is a no_dr policy: the arm replaces the whole
six-way field rather than one architecture inside it, so a win rate here is relative to opponents trained in a
fixed arena, and the positions column is a statement about that field, not about the committed one. The two
pools share no network, so this is a comparison of training environments and not a paired test of anything —
the block labels carry the arm (`no_dr:exp1_seed1+exp2_seed1`) precisely so they cannot be pooled with the
study's. And each no_dr block is one training run per architecture: ten blocks is ten draws, which is the same
sample the headline pool has and no larger. A signature of the difference is visible in how the matches end:
44.8 % of the no_dr pool's matches ended in a wipeout against 58.7 % of the committed pool's, 46.4 % were
decided with the clock running out against 38.2 %, and 8.8 % were draws against 3.1 % — networks trained in a
fixed arena finish fewer fights against this opponent mix, whatever their win rate.

**What this does not do** — or did not, until the subsection below: it did not re-measure the
*absolute-strength* instrument, which `no_dr` now has ([below](#no-dr-absolute)). The two arms whose capacity
was ablated are now played on the common pool — [below](#capacity-pool) — which
needed `RL_HIDDEN_DIM` 64 and 256 exported per arm, and the capacity guard in `run_cross_arena.py` is what
makes that safe: it reads each set's width out of `MANIFEST.json` and refuses to play a checkpoint at a width
it was not trained at.

### The no_dr checkpoints against the random pool <a name="no-dr-absolute"></a>

The pool above measures no_dr networks against other no_dr networks, so its levels average 1/3 by construction
and it can only reorder the field. The [§ 8.11](#absolute-strength) instrument can do what it cannot — say
whether training without domain randomisation produced *weaker* networks. `run_absolute_eval.py --campaign
no_dr` plays the same ten no_dr blocks against two uniform-random teams, three harness seeds and 25 matches per
cell, exactly the design of the committed `results/absolute_ten/` (`results/absolute_no_dr/`, 4,500 matches):

| Architecture | Committed, vs random | no_dr, vs random | change | Block SD, committed | Block SD, no_dr |
|---|---:|---:|---:|---:|---:|
| CTDE | 0.725 | **0.603** · 1st | −0.123 | 0.150 | 0.163 |
| CTDE-Comm | **0.760** · 1st | 0.532 · 2nd | −0.228 | **0.026** | **0.269** |
| CTDE-CAC | 0.679 | 0.523 · 3rd | −0.156 | 0.117 | 0.155 |
| CTE | 0.649 | 0.508 · 4th | −0.141 | 0.101 | 0.273 |
| DTE | 0.607 | 0.492 · 5th | −0.115 | 0.200 | 0.247 |
| CTDE-VD | 0.696 | 0.460 · 6th | −0.236 | 0.090 | 0.212 |

**Domain randomisation raises absolute strength for every arm, by 0.115 to 0.236.** Every no_dr arm still
clears the matched null of 0.330 (+0.130 to +0.273), but none reaches the weakest committed arm's 0.607.
This is the half of the domain-randomisation effect the peer pool structurally could not show: a level, not
an order.

**And it is the stability claim of the pool, measured a second way.** Without randomisation the
between-block SD rises for all six arms, and CTDE-Comm's goes from 0.026 to 0.269 — tenfold, the largest
change in the table, from the most reproducible arm on every committed instrument to one of the two least
reproducible here. Its ten no_dr blocks span 0.093 to 0.827 against uniform noise. Plain CTDE again moves
least (0.150 to 0.163), the same arm that kept its SD unchanged in the peer pool. The two instruments agree on
the no_dr field's order more loosely than on the committed one (Spearman +0.49, Pearson +0.73, against +0.886
and +0.787), and on the same head: CTDE first on both.

### The capacity arms against the common pool <a name="capacity-pool"></a>

[§ 8.13's within-run tables](#ablations) can say that halving or doubling the network changes an arm's own
held-out win rate; they cannot say what it does to the *comparison*, because in each run the three arms share
the configuration and fight each other. The common pool answers that, and it is evaluation time on
checkpoints that were versioned months ago: `bash scripts/run_capacity_pool_campaign.sh` plays `narrow_64`
and `wide_256` over their three blocks and five harness seeds each — 9,000 matches per arm-pool, the most
those arms can give, since each trained three seeds.

| Architecture | `narrow_64` (3 blocks) | committed width 128 (10 blocks) | `wide_256` (3 blocks) |
|---|---:|---:|---:|
| CTDE-Comm | 0.318 · 5th | **0.359 · 1st** | 0.366 · 2nd |
| CTDE-VD | 0.335 · 3rd | 0.331 · 2nd | **0.367 · 1st** |
| CTDE | 0.355 · 1st | 0.317 · 3rd | 0.318 · 3rd |
| CTDE-CAC | 0.319 · 4th | 0.315 · 4th | 0.271 · 6th |
| DTE | 0.354 · 2nd | 0.310 · 5th | 0.316 · 4th |
| CTE | 0.243 · 6th | 0.304 · 6th | 0.281 · 5th |

**Capacity reorders this pool, and not monotonically with size.** Halving the width moves CTDE-Comm from
first to fifth (−0.041) and lifts plain CTDE and DTE to the top two places; doubling it leaves Comm at the top
— statistically tied with CTDE-VD, 0.366 against 0.367 and no separation between them — but drops CTDE-CAC
from fourth to last (−0.044). The largest single move is 0.044 and the largest rank move is four positions; on
the same instrument, turning domain randomisation off moves an arm by at most 0.060
([above](#no-dr-pool)), so the two configuration keys are of a size once they are measured against common
opponents — and both are small next to what the held-out readout shows for `no_dr` (0.161). An earlier version
of this sentence compared capacity's 0.044 with `no_dr`'s 0.253, but that figure is a held-out number from a
different instrument: the two instruments do not agree on how large this effect is, which is why every claim
here names the one it was measured on. Because the six arms of any such pool average 1/3 by construction, capacity
cannot shift the level of these numbers at all — it can only choose who beats whom.

The separations multiply rather than resolve: **6 of 15 pairs clear Bonferroni at `narrow_64` and 7 at
`wide_256`, against 4 at the committed width** — but each of those pools has three checkpoint sets and 9,000
matches where the headline has ten and 30,000, and the leave-one-block-out core collapses accordingly: **none
of the six is robust at `narrow_64`** (removing one of three blocks always leaves two, and every pair's
worst subset exceeds alpha), while `wide_256` keeps three (CTDE-CAC below CTDE-Comm at 5.7e-08 and below DTE
at 2.4e-04, CTDE-Comm above CTE at 6.9e-10). Five of the six `narrow_64` separations are some arm above CTE,
which reads  0.243 there and is last or fifth in all three pools — the one arm the instrument keeps putting at
the bottom whatever the width.

Three limits, stated because the table invites a comparison it cannot support. **n = 3, not 10:** these
pools' between-block SD is estimated on three draws (and CTE's at `narrow_64` is 0.123, four times the
headline pool's widest arm), so a rank in this table is a weaker statement than the same rank in § 8.10.
**Different networks:** the blocks are seeds 1–3 of the ablation runs, and no block label overlaps the
committed pool, so no individual trained network appears in both columns — this is a comparison of training
configurations, not a paired test. **Width is not parameter count:** the arms enter each pool with their own
parameter totals (35,465 to 79,369 at width 128, [§ 10.1](10_threats_to_validity.md#unmatched-model-capacity)),
so what these two columns vary is the width of every arm at once, which is the experiment the "match total
trainable parameters" remedy would *not* reproduce. What the section can now say instead is that the
cross-architecture ordering is conditional on hidden width 128 in a measured way: two of the six arms change
rank by four positions when the width is halved, and the arm that leads the field at 128 leads it at 256 and
sits fifth at 64.


### Status of this section

`scripts/run_ablation_campaign.sh` runs the three arms in series behind the arena-v2 campaign. Its header
comment said experiment 1 only, while `run_study.py` defaults to both experiments, so what actually ran is
**both** — 6 runs per arm and 18 in total. The campaign was left as launched rather than restarted, so the
results are the wider ones, and the script's comment has since been corrected to describe the command.

Two collection notes. `no_dr`'s first aggregate came out with 9 rows instead of 18 because of
[A-35](11_code_audit.md#the-study-collector-read-only-one-of-the-two-trees); `--collect-only` rebuilt it
from the run summaries already on disk, with no re-training. And on this mostly-idle machine six concurrent
replicates run at 243–350 steps/s in 24–34 minutes, against the 85–92 steps/s and 90–101 minutes the
committed study measured under its 20-way load ([§ 9.5](09_reproducibility.md#95-cost-of-a-run)).

**What this does not do:** it does not re-run the *random-pool* instrument for the capacity arms, so it
cannot say whether the [§ 8.11](#absolute-strength) agreement survives a different `RL_HIDDEN_DIM`. For no
domain randomisation it now can, and the answer is "more loosely" ([§ no_dr vs random](#no-dr-absolute)):
Spearman +0.49 against +0.886, with every arm 0.115–0.236 weaker in absolute terms. The common-opponent pool has now been re-run for `no_dr` ([above](#no-dr-pool)), which
is the arm whose key the study's own analysis singled out, and for both capacity arms
([above](#capacity-pool)); each arm still measures teams that co-adapted inside their own run, so the pool
result is about the trained networks, not about the ablation's within-run comparison. It also does not close
the power gap for the two arms above: at three blocks each they remain the sample the study's own forward-power
table puts an order of magnitude short of what would resolve the differences it reports. `no_dr` no longer
shares that limitation — it was re-trained to ten seeds for exactly that reason, and
[A-43](11_code_audit.md#an-arm-was-extended-and-the-versioning-step-silently-versioned-none-of-it) is what the
extension caught on the way.

**What it establishes:** the repository's architecture comparisons are conditional on one configuration, and
that configuration is not a neutral backdrop — moving one key reorders both experiments. Any statement of
the form "paradigm X beats paradigm Y" in this document should be read as "under hidden width 128 and
domain randomisation on".


### The fourth key is the training budget itself <a name="budget-3m"></a>

Everything else in this section holds `RL_TRAIN_TOTAL_STEPS` at 500,000 and varies a reward, a width or an
observation. The fourth arm varies that constant: the same twenty replicates — same seeds, same 150 held-out
greedy matches per arm, same slot rotation, same configuration — trained to **3,000,000 steps**, which is the
value `main.py` ships with. `bash scripts/run_three_million_campaign.sh` runs it and `scripts/analyse_budget.py`
writes `results/study_3m/budget_analysis.json`, whose controls are what makes the comparison mean something:
`target_steps` exactly `[3000000]` on the long side and `[500000]` on the other, twenty runs each, 150
held-out matches behind every cell, and the 500 k side's parity against the committed study at **3.3e-05** —
the rounding floor of `results/study/per_seed_metrics.csv`, which is the difference between comparing the
published study with a re-run and measuring the same runs twice. Both sides were trained by the PyTorch
runtime: the campaign finished at 21:20 on 2026-10-18, before [A-44](11_code_audit.md#per-agent-policy-dispatch-was-the-training-bottleneck)
merged, so these numbers sit on the same side of the runtime line as every other table in this chapter.

Held-out greedy win rate, paired on seed number, ten seeds per row:

| Experiment | Arm | 500 k | 3 M | paired Δ | *t* | *p* | seeds below 500 k |
|---|---|---:|---:|---:|---:|---:|---|
| exp1 | CTDE | 0.326 | **0.429** | +0.103 | +1.62 | 0.140 | 4/10 |
| exp1 | CTE | 0.252 | 0.159 | −0.093 | −2.58 | 0.030 | 8/10 |
| exp1 | DTE | 0.381 | 0.365 | −0.016 | −0.27 | 0.790 | 5/10 |
| exp2 | CTDE-CAC | 0.282 | 0.290 | +0.008 | +0.12 | 0.904 | 5/10 |
| exp2 | CTDE-Comm | 0.331 | **0.395** | +0.065 | +0.77 | 0.462 | 5/10 |
| exp2 | CTDE-VD | 0.367 | 0.277 | −0.090 | −1.49 | 0.170 | 8/10 |

Six comparisons, so the corrected bar is alpha = 0.00833 and **not one of them clears it** — the closest is
CTE at *p* = 0.030. What moved is the order, and it moved in both experiments:

| Experiment | Order at 500 k | Order at 3 M |
|---|---|---|
| exp1 | DTE 0.381 > CTDE 0.326 > CTE 0.252 | **CTDE 0.429 > DTE 0.365 > CTE 0.159** |
| exp2 | VD 0.367 > Comm 0.331 > CAC 0.282 | **Comm 0.395 > CAC 0.290 > VD 0.277** |

In each experiment the arm that led at 500 k is not the arm that leads at 3 M, and experiment 2 is close to a
complete inversion — its leader falls to last while its second rises to first. That is the answer to item 7 of
the open-work list, and it is also a statement about the 500 k ordering itself: an estimate at one budget, not
a property of the architectures.

**Does CTDE-Comm's late improvement continue? Only the endpoint can be read.** Its endpoint moves from 0.331 at
500 k to 0.395 at 3 M (paired *p* = 0.462; the 3 M value is below the 500 k one on 5 of 10 seeds). The shape of
the approach cannot be read at all: each run held out at 25 / 50 / 75 / 100 % of *its own* budget, and the
intermediate points of every run in this arm and in the 500 k study it is paired against played untrained networks
([A-60](11_code_audit.md#the-intermediate-learning-curve-points-measured-untrained-networks)), so `budget_analysis.json` now carries only the final point and no drift. An earlier version of
this section compared within-budget drifts (+0.141 at 500 k against +0.120 at 3 M) and a 75 % point of 0.113;
those were differences between random initialisations. Whether communication needs time to bootstrap is therefore
neither confirmed nor refuted here: it survives as one arm ending first in one of two experiments, on ten seeds,
with a paired *p* of 0.462, which is precisely the weakness the rest of this chapter documents about single-budget
readings, now demonstrated on the budget itself. The intermediate 3 M checkpoints were not kept, so the curve
cannot be re-derived.

**Cost, measured rather than scaled.** The campaign took **1251.1 min** of wall clock at twenty concurrent —
10.6× the 117.5 min the 500 k × 20 study needed, for 6× the steps. Per run, 49.1 steps/s against the
85–92 steps/s recorded for the short study under the same load: the same step costs more once the policies
have learned to stay alive, which is § 8.1's two-regimes finding showing up in the machine's own numbers
rather than in a win rate.

**What this arm cannot do.** Its checkpoints live in git-ignored `data/runs_3m/`, exactly like the arena-v2
replicates, so a reader can recompute every number above from the committed CSV and JSON but cannot replay a
single 3 M match without retraining. And the common-opponent and random-opponent instruments were not replayed
at this budget: § 8.10 and § 8.11 stay single-budget statements, which is the same limit § 8.13 names for the
configuration arms, one level up.


------

## 8.14 The JAX replication and the v3 study <a name="v3"></a>

Two campaigns, both 10 seeds x 2 experiments at 500,000 steps with 150 held-out greedy matches per replicate,
both on the JAX runtime that replaced PyTorch ([A-45](11_code_audit.md#the-runtime-swap-orphaned-the-committed-checkpoint-archive)), both launched by
`bash scripts/run_v3_campaign.sh` and paired seed by seed with the study:

* **The JAX replication** (`results/study_jax/`) changes nothing but the runtime. Every number in § 8.1 was
  trained on PyTorch; until this campaign no study number had been produced by the code that ships.
* **v3** (`results/study_v3/`) turns on, at once, every remedy of
  [§ 6.8](06_optimisation_procedure.md#68-the-docs10-remedies-as-switches): per-agent GAE, a fixed 16
  minibatches per update, a KL guard at 0.02, parameter-matched arms (every arm within 1 % of CTDE-Comm's
  107,793 parameters, which gives widths 136-225 and leaves Comm at 128), two masked message rounds, the local
  VDN critic, eight obstacle rays, the three-fold symmetric arena, spawn slots cycled every match, and a
  past-self opponent in 20 % of matches (19 % of the matches played, 683 of 3,546 in exp1 seed 1). It is a
  bundle on purpose — it asks whether a corrected instrument ranks the arms, not which remedy does what — so
  nothing in it can be attributed to one key.

The experiment-2 half of all four JAX studies was trained twice: the first time the launcher leaked
experiment 1's `.env` into experiment 2's children, which trained the wrong arms under exp2 labels
([A-53](11_code_audit.md#the-study-launcher-leaked-one-trees-configuration-into-the-other)). Collection now
refuses such a run; the numbers below are the re-trained ones.

| Paradigm | Study (PyTorch) mean · SD | JAX replication mean · SD | v3 mean · SD | v3 vs JAX, paired *p* |
|---|---:|---:|---:|---:|
| **exp1** CTDE | 0.326 · 0.187 | **0.397** · 0.166 | 0.374 · 0.105 | 0.759 |
| **exp1** CTE | 0.252 · 0.122 | 0.265 · 0.165 | 0.201 · **0.074** | 0.207 |
| **exp1** DTE | **0.381** · 0.191 | 0.321 · 0.187 | **0.405** · 0.153 | 0.275 |
| **exp2** CAC | 0.282 · 0.182 | 0.234 · 0.111 | 0.295 · 0.084 | 0.219 |
| **exp2** Comm | 0.331 · 0.218 | **0.474** · 0.205 | 0.299 · **0.054** | **0.013** |
| **exp2** VD | **0.367** · 0.171 | 0.261 · 0.189 | **0.380** · 0.088 | 0.081 |

### The runtime reproduces the null, not the order

No arm moves significantly between PyTorch and JAX (paired *p* 0.058-0.840 across the six), and neither
experiment ranks its arms under either runtime (Friedman *p* = 0.273 in experiment 1 under both, 0.273 in
experiment 2 under JAX against 0.232). But **the leader changes in both experiments**: DTE to CTDE in
experiment 1, CTDE-VD to CTDE-Comm in experiment 2, where Comm's 0.474 against CAC's 0.234 is nominal at the
seed level (sign-flip *p* = 0.020) and short of the corrected 0.0167. The seed numbers are shared, but the
random streams behind them are not — a JAX seed is not a PyTorch seed — so this is two independent draws of
the same study, and it is what [§ Leave one out](#leave-one-out) predicted: an order that one replicate can
reverse is an order that a second campaign reverses.

### The remedies halve the between-seed spread

**Every one of the six arms has a smaller between-seed SD under v3**, and the mean over the six falls from
0.171 (JAX) and 0.179 (PyTorch) to **0.093**. CTDE-Comm's falls fourfold, 0.205 to 0.054. RQ3 called variance
the headline result of the study; this is the first configuration in the repository that moves it — and
[§ Which remedy](#which-remedy) below shows that what moves it is how a replicate is *read out*, not how it
trains.

The precision buys the first within-experiment separation at the seed level anywhere in this document:
**experiment 1 under v3, CTDE above CTE on all ten seeds**, mean +0.173, exact sign-flip *p* = 0.002, under the
per-experiment Bonferroni bar of 0.0167 and under 0.0083 if the six v3 pairs are corrected together; Friedman
*p* = 0.025. CTE is also below DTE on 7 of 10 seeds (*p* = 0.020, nominal only), and CTE is never the best arm
of a v3 replicate. Experiment 2 still ranks nothing (Friedman *p* = 0.332; VD's lead over Comm is *p* = 0.061).

The matches change as well: shorter (mean survival 13-18.5 s against 16-21 s), with roughly 40 % fewer shots
in experiment 1 and higher accuracy (0.052-0.061 against 0.031-0.036) — teams that fire less and hit more.

### What v3 can and cannot support

**Can:** that the remedies of docs/10, together, make the same ten replicates a much more precise instrument;
that under them one experiment-1 pair separates at the replicate level; and that CTDE-Comm's lead in the JAX
replication does not survive them (−0.175, 8 of 10 seeds below, *p* = 0.013 against six comparisons'
corrected 0.0083 — nominal).

**Cannot,** on the bundle alone: say which remedy did it, or whether it did it through training. The two
suspects — cycling spawn slots every match, and the symmetric layout, which shrinks the slot advantage itself
(0.387 / 0.309 / 0.304 for uniform-random teams, against 0.257 / 0.270 / 0.463 in the committed arena,
[§ 8.9](#symmetric-baseline)) — both act in the held-out matches as well as in training. The next two
subsections answer both questions. Nor can v3 say that CTE is the weakest architecture in general:
parameter matching widened every arm except Comm, so the v3 CTE is a different network from § 8.1's, and the
symmetric arena is a different game.

### Which remedy: the single-key arms, and the readout they also change <a name="which-remedy"></a>

`bash scripts/run_item16_campaign.sh` (phases J and K) trains the two suspects one key at a time on the JAX
runtime, seeds 1-10 of both experiments at 500,000 steps with 150 held-out greedy matches per replicate,
paired against the JAX replication as the control: `SPAWN_CYCLE_PER_MATCH=true` alone
(`results/ablation_jax_spawn_cycle/`, 83.7 min of wall clock at four concurrent replicates) and
`ARENA_LAYOUT=symmetric` alone (`results/ablation_jax_symmetric/`, 151.2 min). Each, alone, shrinks the
spread as much as the whole bundle does or more: mean between-seed SD **0.062** and **0.089** against the
control's 0.171 and v3's 0.093, every one of the six arms lower in both.

Both keys, however, act in the held-out matches too: under cycling a replicate's 150 evaluation matches put
each team on all three spawns in turn instead of the one its seed's rotation assigned, and under the symmetric
layout the evaluation is played in the other arena. So `bash scripts/run_remedy_readout.sh` re-reads the
**same checkpoints** at T = 0 with the key flipped in the evaluation only — nothing is trained — into
`results/readout_remedies/`. The two controls (each arm re-read under its own key) reproduce the published
per-seed numbers **exactly**, every one of the 120 cells, so every other row differs from its source in the
readout and nothing else.

| Checkpoints, readout | CTDE | CTE | DTE | CAC | Comm | VD | mean SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch study, committed readout (control) | 0.166 | 0.170 | 0.187 | 0.111 | 0.203 | 0.189 | **0.178** |
| PyTorch study, cycled readout (`study_cycled`) | 0.150 | 0.075 | 0.143 | 0.083 | 0.081 | 0.077 | **0.101** |
| JAX control, committed readout (published) | 0.166 | 0.165 | 0.187 | 0.111 | 0.205 | 0.189 | **0.171** |
| JAX control, cycled readout | 0.084 | 0.097 | 0.109 | 0.115 | 0.075 | 0.100 | **0.097** |
| JAX control, symmetric-arena readout | 0.115 | 0.089 | 0.094 | 0.143 | 0.152 | 0.078 | **0.112** |
| trained with cycling, committed readout | 0.166 | 0.243 | 0.179 | 0.120 | 0.138 | 0.202 | **0.175** |
| trained with cycling, cycled readout (published) | 0.030 | 0.063 | 0.086 | 0.045 | 0.066 | 0.084 | **0.062** |
| trained symmetric, committed-arena readout | 0.187 | 0.230 | 0.180 | 0.126 | 0.152 | 0.151 | **0.171** |
| trained symmetric, symmetric readout (published) | 0.099 | 0.084 | 0.074 | 0.064 | 0.110 | 0.103 | **0.089** |
| v3, cycling off in the readout | 0.178 | 0.081 | 0.195 | 0.112 | 0.071 | 0.152 | **0.131** |
| v3, as published | 0.105 | 0.074 | 0.153 | 0.084 | 0.054 | 0.088 | **0.093** |

*Between-seed SD of the held-out greedy win rate, ten seeds per cell; CAC, Comm and VD are experiment 2's
CTDE-CAC, CTDE-Comm and CTDE-VD.*

**Neither remedy makes training more consistent; both make the measurement more precise.** Policies trained
under either key, read out the committed way, spread exactly as much as the control (0.175 and 0.171 against
0.171), while the control's own checkpoints, read out under either key, lose most of their spread (0.097 and
0.112) without a single weight changing. The mechanism is the slot bias of A-32: in the committed readout an
arm is evaluated from the one spawn its seed's rotation gave it, and the three spawns are worth 0.257 / 0.270 /
0.463 to a uniform-random team, so that assignment is a large share of what looked like run-to-run training
variance. Rotation by `seed % 3` removes the slot from the *mean*; it puts it into the *spread*. Spreading a
replicate's evaluation over all three spawns, or playing it where the spawns are worth nearly the same,
takes it back out. v3 tells the same story: with cycling off in its readout its spread rises to 0.131, no
lower than the plain JAX checkpoints read in the same symmetric arena (0.112), so the rest of the bundle adds
nothing measurable on top.

The ranking result moves with it. **CTDE above CTE**, v3's one replicate-level separation (10 of 10 seeds,
*p* = 0.002), is not a property of the remedies' training: the control's own checkpoints under the cycled
readout give it on 9 of 10 seeds (+0.167, sign-flip *p* = 0.006, under the per-experiment 0.0167; Friedman
*p* = 0.018), while under the committed readout the same checkpoints give *p* = 0.154. In the symmetric-arena
readout they give *p* = 0.008 by Friedman in experiment 1. Experiment 2 separates under none of the readouts
(Friedman *p* ≥ 0.061). What the separation needs is a readout that does not hand each arm one spawn.

### Decomposing the spread: binomial noise versus training variance

Each replicate's held-out win rate is evaluated over 150 matches, which imposes an unavoidable finite-sample binomial standard error of $\sqrt{\bar{p}(1-\bar{p})/150} \approx 0.035 - 0.039$. `scripts/analyse_spread.py` partitions the between-seed variance $\text{Var}_{\text{observed}}$ into the expected binomial sampling variance $\text{Var}_{\text{binomial}} = \frac{1}{R}\sum_{r} p_r(1-p_r)/N$ and the variance beyond it, $\text{Var}_{\text{training}} = \max(0, \text{Var}_{\text{observed}} - \text{Var}_{\text{binomial}})$.

| Results directory / condition | mean SD observed | binomial noise floor | training SD beyond binomial | share of variance beyond binomial |
|---|---:|---:|---:|---:|
| `results/study` (published PyTorch study) | 0.178 | 0.037 | 0.175 | 0.96 |
| `results/readout_remedies/study_committed` (re-read control) | 0.178 | 0.037 | 0.175 | 0.96 |
| `results/readout_remedies/study_cycled` (cycled readout) | 0.101 | 0.037 | 0.094 | 0.83 |
| `results/study_jax` (JAX replication control) | 0.171 | 0.037 | 0.167 | 0.95 |
| `results/readout_remedies/jax_on` (cycled readout) | 0.097 | 0.037 | 0.089 | 0.84 |
| `results/readout_remedies/jax_symmetric` (symmetric readout) | 0.112 | 0.037 | 0.105 | 0.87 |
| `results/ablation_jax_spawn_cycle` (trained with cycling) | 0.062 | 0.039 | 0.047 | 0.54 |
| `results/readout_remedies/spawn_cycle_off` (read without cycling) | 0.174 | 0.037 | 0.171 | 0.95 |
| `results/ablation_jax_symmetric` (trained symmetric) | 0.089 | 0.037 | 0.081 | 0.80 |
| `results/readout_remedies/symmetric_off` (read without symmetric) | 0.171 | 0.037 | 0.167 | 0.95 |
| `results/study_v3` (v3 bundle) | 0.093 | 0.038 | 0.084 | 0.79 |
| `results/readout_remedies/v3_off` (v3 read without cycling) | 0.131 | 0.038 | 0.125 | 0.89 |

Permutation tests on absolute deviations from each arm's median (`spread_test`, 20,000 permutations) confirm that:
- The published PyTorch study's spread is significantly reduced by spawn cycling alone: mean absolute deviation drops from 0.1296 to 0.0744 ($p = 0.0014$, one-sided).
- The JAX replication shows the identical reduction: 0.1366 to 0.0684 ($p < 0.0001$).
- Training with cycling shrinks the spread beyond what the cycled readout achieves on control checkpoints (0.0684 to 0.0483, $p = 0.0224$), reducing training variance to 0.047 (approaching the 0.039 binomial floor). But evaluating those same checkpoints without cycling brings the spread straight back to 0.174 ($p = 0.414$ vs control).

**What this settles and what it does not.** It settles docs/11's items 16 and 17:
1. Re-reading the published PyTorch study's versioned sets (`data/training_replicates/`) under both readouts confirms that the phenomenon is identical across runtimes: under the committed readout control (`study_committed`), the JAX evaluation runtime replicates the published per-seed numbers almost bit-for-bit (52 of 60 identical cells, mean diff 0.0013, max diff 0.0133, identical mean SD 0.178). Under the cycled readout (`study_cycled`), the published study's mean SD drops from 0.178 to 0.101 (*p* = 0.0014).
2. Of the two suspects, neither does it primarily through training: both do it through the readout. The symmetric arena does slightly less than cycling, consistent with the residual slot bias it keeps (0.387 for Team 1, [§ 8.9](#symmetric-baseline)).
3. Of the original ~0.178 between-seed SD in the published study, ~0.147 of standard deviation (explaining ~70% of total variance) was purely spawn-assignment artifact of the committed readout. Under a cycled readout, the remaining 0.101 SD decomposes into 0.037 of finite-sample binomial match noise and 0.094 of true run-to-run training variance. In the JAX replication, training variance is 0.089. Training under spawn cycling suppresses training variance further to 0.047, but evaluating any policy under the committed readout instantly re-imposes the ~0.174 SD.

### The v3 checkpoints on the three opponent scales <a name="v3-pools"></a>

v3 was the only study whose policies had met nothing but each other. Phases G-I of
`run_item16_campaign.sh` play its versioned checkpoints (`data/campaign_replicates/v3/`) on every scale the
study's own policies have been through, in the symmetric arena they were trained in, with the network-shaping
v3 keys exported and spawn cycling off — the harness assigns spawns itself and refuses to run with cycling on
([A-56](11_code_audit.md#a-campaign-replay-checked-only-the-width)). The block pairings are the headline
pool's.

| Scale | Matches | Order (win rate) | Separated pairs |
|---|---:|---|---|
| Round-robin, `results/cross_arena/v3_blocks.json` (66 min) | 30,000 | VD 0.379 · CTDE 0.367 · DTE 0.347 · CAC 0.322 · Comm 0.303 · CTE 0.240 | **12 of 15** (Bonferroni-McNemar), 9 surviving leave-one-block-out |
| Random opponents, `results/absolute_v3/` (9 min) | 4,500 | VD 0.671 · CAC 0.668 · CTDE 0.609 · DTE 0.555 · Comm 0.527 · CTE 0.472 | every arm above the symmetric arena's slot-matched null (0.333), by +0.139 to +0.337 |
| Scripted opponents, `results/scripted_v3/` (13 min) | 4,500 | DTE 0.405 · CTDE 0.364 · VD 0.304 · Comm 0.292 · CAC 0.261 · CTE 0.203 | — |

Three readings, each against the study's own pools:

* **The round-robin now orders the field.** Twelve of fifteen pairs clear the corrected McNemar bar against
  four in the study's pool ([§ 8.10](#cross-arena)), nine of them with any one block removed against three.
  CTE is last against every arm. The arm the study's pool lifted out of the field, CTDE-Comm, is **fifth**,
  separated *below* VD, CTDE, DTE and CAC — above CTE only. Some of this is the arena rather than the policies — the pool is played
  in the symmetric layout, whose spawns are closer in value — and none of it is a statement about the
  study's networks: v3's are different networks trained under a different objective.
* **The two opponent scales agree again.** Ranking the six by peers and by random opponents gives Spearman
  +0.829 (Pearson +0.770), as the study's matched pools did (+0.886); against the scripted rule +0.714, where
  the study's checkpoints gave +0.086 ([§ 8.11](#scripted-opponents)).
* **Absolute strength is lower, not higher.** Against random teams the v3 arms win 0.472-0.671 where the
  study's won 0.607-0.760, against a null that is the same one third; against the scripted rule they win
  0.203-0.405 against 0.248-0.347. The remedies make the instrument more precise; they do not make the
  policies better at the game.

What none of this does is separate the six architectures under the committed configuration, or say which v3
key reorders the round-robin: the pools measure the bundle's policies in the bundle's arena.

## 8.15 Summary of answers <a name="summary-of-answers"></a>

| Question | Answer from the replicated study (10 replicates per arm) |
|---|---|
| **RQ1** — does CTDE beat CTE and DTE? | **No, and the ordering is not ours to report.** CTDE finishes **second** at 0.326 behind DTE at 0.381 and ahead of CTE at 0.252. The paired per-seed differences are +0.074 vs CTE (*p* = 0.348) and −0.055 vs DTE (*p* = 0.640); detecting them would need ~110 and ~450 replicates. Removing the single degenerate replicate (seed 6) puts CTDE first at 0.362 and flips the sign of the CTDE–DTE difference — so the honest answer is that **this study measures no exp-1 ordering at all.** |
| **RQ2** — which CTDE variant wins? | **No detectable difference.** VD 0.367, Comm 0.331, CAC 0.282; every paired per-seed comparison has *p* ≥ 0.363, and the smallest gap costs ~117 replicates to confirm. The historical claim that Comm loses decisively **does not reproduce**, and the historical winner CAC is now last of three. |
| **RQ3** — is it stable? | **No — and that is the headline result.** Between-seed SD is 0.122–0.218 against a 1/3 chance baseline; single replicates range from **0.000 to 0.767** within one architecture; 1 of 30 paradigm-slots reads out as a never-fires policy while the same network led its own match on kills during training — and it stays at 0.020 under a sampled readout, so the anomaly is held-out evaluation rather than argmax ([§ Readout](#readout-divergence)); 5 of 20 replicates play a different game entirely, matches decided by the 90 s clock rather than by kills. The dominant finding is variance, not ranking — and re-measuring the same networks under a sampled readout locates it: the between-replicate spread does **not** shrink when the action rule changes (0.128–0.220 at T = 0.5 and T = 1 against 0.122–0.218 under argmax), so the action rule is not where the instability lives. It is not all training either: reading the JAX
replication's checkpoints with spawns cycled through the evaluation removes about 43 % of the between-seed SD
(mean 0.171 → 0.097) without changing a weight, because the committed readout evaluates each arm from the one
spawn its seed assigned ([§ Which remedy](#which-remedy)). What the readout does control is the level and, in experiment 2, which architecture appears first ([§ Readout re-measured](#readout-re-measured)). |
| **RQ4** — do the two experiments' numbers belong on one scale? | **Yes — and on that one scale the finding is one arm wide, not a ranking.** The cross-experiment round-robin ([§ 8.10](#cross-arena)) puts all six arms on common opponents over **30,000 matches and ten independently trained networks per architecture, which is every replicate the study produced**: Comm 0.359, VD 0.331, CTDE 0.317, CAC 0.315, DTE 0.310, CTE 0.304. Four of fifteen pairs clear Bonferroni-corrected McNemar, all four put CTDE-Comm above another arm, and three of the four survive deleting any one checkpoint set. The count of separations went 2 → 8 → 5 → 4 as the checkpoint sets went 1 → 3 → 6 → 10, and three of the five pairs the six-block pool separated lost correction when four more trained networks were added — DTE fell from the top band to fifth. What the ten-block pool does *not* support is any ordering among the five architectures without learned communication. |

**What this repository can defensibly claim.**

1. Six MARL information-flow architectures have been run against each other in one engine with matched
   hyperparameters, replicated ten times each with slot rotation, and measured held out — and the ranking a
   single seed produced turned out to be wrong in *both* experiments.
2. On a common opponent pool, over 30,000 matches and ten trained networks per architecture — every replicate
   the study produced — **four cross-experiment differences clear multiplicity correction and all four are
   CTDE-Comm above another arm**: over CTDE (1.49e-10), over CTE (1.80e-10), over DTE (3.11e-08) and over
   CTDE-CAC (2.25e-07). Three of the four survive leaving any one set of checkpoints out; Comm over DTE does
   not, because one block carries it ([§ 8.10](#cross-arena)). Comm over CTDE-VD is the one arm the top
   architecture does *not* separate from (0.051). The result is a partial order with one arm lifted out of an
   otherwise unordered field — not a ranking of the paradigms. It is also the only family of claims in the
   repository that clears a corrected significance threshold, and the count of separations has moved at every
   replication step (2 → 8 → 5 → 4), which is stated rather than smoothed over.
3. A measurement finding that is probably the most consequential thing here: the greedy readout used as the
   headline response variable has 2.5× the spread of the sampled policy it summarises, and agrees with its
   rankings only 35.6 % of the time ([§ Readout](#readout-divergence)). Re-measuring all sixty cells under a
   fixed-temperature sample — with a control that reproduces the published study bit-for-bit — shows what
   that does and does not mean: experiment 2's first place is an artefact of argmax (CTDE-VD 0.367 → 0.323
   and last at T = 0.5), the between-replicate spread is untouched by the action rule, and the one
   never-fires replicate stays at 0.020 under every rule, so it is an evaluation anomaly rather than a
   readout one ([§ Readout re-measured](#readout-re-measured)).
4. The arena itself is biased: one of the three spawn positions wins 49 % of matches against 22 % and 26 %
   for the other two, for every architecture, measured over 90,000 team-matches
   ([A-32](11_code_audit.md#the-arena-spawn-geometry-is-not-symmetric)).
5. Every architecture — all ten trained replicates of each, on **both** scales — beats uniform-random play
   by an interval that excludes the slot-matched null (+0.277 to +0.430), and the two opponent pools rank the
   six architectures **the same way**: Spearman +0.886 and Pearson +0.787 between "beats trained peers" and
   "beats random play", over ten checkpoint sets on both sides, with the same arm first and only two rank
   swaps between the scales ([§ 8.11](#absolute-strength)). The same statistic is +0.41, +0.94 and +0.77 at
   one, three and six **matched** sets, +0.66 when the six-set absolute rates are read against the ten-block
   peer pool, and −0.04 when a one-set measurement is compared against a three-set peer table — a scope error,
   and the sharpest available demonstration that in this arena a single replicate, or a mismatched count,
   destroys the relationship between two independent measurements of the same six networks.
6. Re-measuring the study under an arena that removes both objective-side confounds — an alive bonus an
   order of magnitude smaller and decaying with a 30 s half-life, and no win for surviving the clock — shows
   that **44 % and 39 % of held-out matches have no winner at all**, that no arm separates (paired *p* ≥
   0.439), and that experiment 1's top place moves from DTE to CTDE inside noise. The study's inability to
   rank the paradigms is not an artefact of the buzzer rule, and removing that route is not a path to a
   resolution ([§ 8.12](#arena-v2)). Played a second way — the **same** 60 round-robin networks under the v2
   rule over the same ten blocks, so the rule varies and nothing else does, and the 17,614 wipeout matches
   come through identical — the top of the ordering survives (Comm first, separated from all five arms), the
   **bottom does not** (CTE last under the committed rule, DTE last under v2, and the pair that swaps is the
   one neither pool separates), and **more** pairs separate (8 of 15 against 4), so the retrained v2 study's
   null is a result about the policies the new objective converges to, not about the rule
   ([§ 8.12](#arena-v2-pool)).
7. The comparison is **conditional on one configuration**, and that configuration is not a neutral
   backdrop: changing one key — domain randomisation off — moves a paradigm's held-out win rate by up to
   **0.161**, paired on the study's full ten seeds, reorders experiment 1 completely and swaps the bottom pair
   in experiment 2, while the whole between-paradigm spread of the ten-seed study is 0.085–0.129. Every "X
   beats Y" statement here should be read as "under hidden width 128 and domain randomisation on"
   ([§ 8.13](#ablations)). At three seeds the same arm read 0.253, inverted both experiments and put plain
   CTDE 0.193 below its control; on ten seeds CTDE is 0.074 above it, so the direction of the largest effect
   in this document was set by three draws. On the common-opponent pool the same key changes who beats whom
   rather than the level — CTDE-Comm falls from first to fourth and plain CTDE rises to first, ten of fifteen
   pairs separate against the committed pool's four — and the between-block SD of five of the six arms becomes
   1.3–4.5× what the randomised checkpoints show (CTDE-Comm 0.115 against 0.026; CTDE-CAC swings 0.615 → 0.129
   across blocks), which is the mechanism the earlier tables could only report as a difference in levels
   ([§ 8.13](#no-dr-pool)). Against uniform-random play the same key lowers every arm by 0.115-0.236 and
   multiplies CTDE-Comm's between-block SD tenfold ([§ 8.13](#no-dr-absolute)).
8. On the JAX runtime the study reproduces its null and not its order — both experiments change leader — and
   with every docs/10 remedy on together (v3) the between-seed SD of all six arms falls, from a mean of 0.171
   to 0.093, with CTDE above CTE on all ten v3 seeds (sign-flip *p* = 0.002). **That is the readout, not the
   training**: each of the two candidate keys alone does as much, and re-reading the same checkpoints with the
   key flipped only in the evaluation shows that policies trained under either key spread as much as the
   control (0.175 and 0.171), while the control's own checkpoints under a cycled readout fall to 0.097 and
   separate CTDE from CTE (*p* = 0.006). The per-replicate spawn the committed readout assigns is a large
   share of the study's "training variance" ([§ Which remedy](#which-remedy)). On the common pool the v3
   checkpoints separate 12 of 15 pairs, with CTDE-Comm fifth ([§ v3 on the opponent scales](#v3-pools)).
   Against a scripted engage-and-fire opponent the study's arms win 0.248-0.347, about the share an equal team
   would take, in a third order matching neither pool ([§ 8.11](#scripted-opponents)).

**What it cannot claim:** that any architecture is best, or that the six admit a strict ordering — CTDE-Comm
and DTE cannot be told apart, and neither can CTDE, CTDE-CAC and CTDE-VD; that the ordering is settled by six
checkpoints per architecture, since the count of separated pairs has moved at every replication step
(2 → 8 → 5) and two of the three-block table's headline separations disappeared at six; that within-experiment differences exist under the committed configuration, since every corrected
significance there is *cross*-experiment — the within-experiment separations are v3's and the cycled
re-reading's, both under a readout other than the committed one; that win rate here measures fighting skill rather than, in a third of matches,
survival to the clock; that the ablated configurations generalise — each arm's own table is measured inside its
own co-adapted runs, and while all three have now been through the common-opponent pool
([§ 8.13](#no-dr-pool)), the two capacity arms reach it at three blocks rather than ten and only `no_dr` has been
through the random-pool instrument; or
that any of it holds under a different setting of the keys [§ 8.13](#ablations) shows to matter.

## 8.16 QMIX and VDN against CTDE under the study's protocol <a name="qmix-benchmark"></a>

[Open item 19](11_code_audit.md#open-work-suggested-measurements) asked for this comparison, and
`bash scripts/run_item19_campaign.sh` ran it. A replicate is one 3v3v3 training run in which QMIX, VDN and CTDE each
control one team (`PARADIGM_CYCLE=QMIX,VDN,CTDE`, experiment `exp3` of `scripts/run_study.py`). Everything the study's
other arms use is shared: **500,000 environment steps**, **ten seeds**, domain randomisation on in training, the
`seed % 3` rotation of paradigm over spawn slot, and a final evaluation of **150 greedy held-out matches** per replicate
at `seed + 9000` (which keeps the run's rotation,
[A-60](11_code_audit.md#the-intermediate-learning-curve-points-measured-untrained-networks)). The QMIX mixer masks dead
agents exactly as VDN's does and as CTDE's loss does (`qmix_mixer_forward(..., mask)`, `tests/test_qmix_factorised.py`).
Every checkpoint is versioned (`data/campaign_replicates/qmix_matched/` and `qmix_width128/`: 30 `.npz` each) and was
loaded back from disk for its evaluation
([A-59](11_code_audit.md#qmix-and-vdn-checkpoints-could-be-saved-but-not-loaded)).

Two arms, run one after the other, differ in how capacity is set:

| Arm | CTDE | QMIX | VDN |
|---|---:|---:|---:|
| **`study_qmix_matched`**: every arm's trainable parameters matched to CTDE's 74,506 (`RL_PARAM_TARGET`) | width 128, 74,506 | width 212, 74,485 | width 264, 74,720 |
| **`study_qmix_width128`**: every arm at the study's width | width 128, 74,506 | width 128, 44,329 | width 128, 18,824 |

QMIX's count includes its 25,505-parameter mixing network; VDN has none. The mixer and CTDE's critic are training-time
machinery, so the networks that *act* in the matched arm are 35,465 (CTDE's actor), 48,980 (QMIX at 212) and 74,720
(VDN at 264) parameters. Matching total trainable parameters is a choice, not the only one.

**Held-out win rate, mean over ten replicates** (the between-seed SD, match-pooled intervals and secondary metrics are
in each `report.md`; equal strength would give 1/3 to each paradigm):

| Paradigm | Matched: mean | Between-seed SD | Best in | Width 128: mean | Between-seed SD | Best in |
|---|---:|---:|---:|---:|---:|---:|
| CTDE | **0.498** | 0.270 | 7 / 10 seeds | **0.609** | 0.212 | 8 / 10 |
| QMIX | **0.233** | 0.166 | 2 / 10 | **0.172** | 0.126 | 0 / 10 |
| VDN | **0.213** | 0.142 | 1 / 10 | **0.197** | 0.177 | 2 / 10 |

Seed-level tests, the independent unit: paired t on ten replicates, with the exact sign-flip p in brackets. The
Bonferroni threshold over the three comparisons of an arm is alpha = 0.0167.

| Comparison | Matched: difference | p | Seeds favouring the first | Width 128: difference | p | Seeds favouring the first |
|---|---:|---:|---:|---:|---:|---:|
| CTDE − QMIX | +0.265 | 0.080 (0.084) | 8 / 10 | +0.437 | 0.001 (0.002) | 10 / 10 |
| CTDE − VDN | +0.285 | 0.041 (0.045) | 7 / 10 | +0.413 | 0.006 (0.014) | 8 / 10 |
| QMIX − VDN | +0.020 | 0.739 (0.732) | 7 / 10 | −0.025 | 0.755 (0.750) | 5 / 10 |

Friedman over the ten replicates: matched chi² = 4.20, p = 0.122 (mean ranks CTDE 1.50, QMIX 2.10, VDN 2.40); width 128
chi² = 9.80, p = 0.007 (1.20, 2.50, 2.30). The pooled-match Fisher tests in the reports call every CTDE gap
significant; they treat the 1,500 matches of a paradigm as independent, which they are not, and are not used here.

**What it supports.**

* CTDE is ahead of both factorised methods in both arms, in direction and in most seeds. At **width 128** the lead
  clears the Bonferroni threshold against both (CTDE − QMIX +0.437, 10 of 10 seeds; CTDE − VDN +0.413, 8 of 10).
* At **matched parameters** the gaps are smaller (+0.265 and +0.285) and do **not** clear it: CTDE − QMIX p = 0.08,
  CTDE − VDN p = 0.045 (nominal only), and the Friedman test does not reject. The study's power calculation for those
  spreads asks for about 30 and 22 replicates, so ten neither confirm nor exclude them.
* **QMIX and VDN are indistinguishable** in both arms (p = 0.74 and 0.76). The monotonic hypernetwork mixer bought
  nothing measurable over a sum here; detecting a gap of the size seen would take on the order of 900 to 1,000
  replicates.
* Neither factorised method reaches 1/3 in either arm: they sit at 0.17 to 0.23. They also fire about half as often per
  match (39 to 56 shots against 99 to 104 for CTDE) and eliminate 0.9 to 1.2 opponents against 3.1 to 3.9. This says
  they lose, not why.
* Matching capacity did not move any arm detectably: the paired change between the two arms is +0.111 for CTDE
  (p = 0.45), −0.061 for QMIX (p = 0.47) and −0.017 for VDN (p = 0.86). A 44,329- or 18,824-parameter QMIX or VDN is not
  measurably worse than a 74,485- or 74,720-parameter one at ten seeds.
* The spread is large. CTDE's per-seed win rate runs from 0.000 to 0.807 in the matched arm and from 0.280 to 0.873 at
  width 128, the same order as the study's other arms ([§ 8.14](#which-remedy)).

**What it does not support.**

* *A ranking of the methods.* It is a ranking of **these three implementations at these settings** in one arena.
  QMIX's and VDN's hyperparameters (`FACTORISED_SETTINGS`: batch 32, learning rate 5e-4, an update every second step, a
  100,000-transition buffer, epsilon 1.0 to 0.05 decaying 0.9995 per TD update, Double-Q targets, Polyak averaging) were
  fixed before the run and **not tuned**, while CTDE's settings came out of this repository's earlier work on the same
  arena. Tuning the factorised methods could close some or all of the gap, and nothing here measures how much.
* *The cause.* Off-policy value learning against a non-stationary opposing pair, an exploration schedule that suits
  this reward badly, the arena's sparse eliminations, and a mixer that cannot represent what the PPO critic does are all
  natural explanations. None was tested.
* *Two implementation limits present when this campaign ran (now fixed in code,
  [A-61](11_code_audit.md#qmix-and-vdn-targets-used-the-current-mask-and-treated-timeouts-as-terminal)).*
  During this campaign the factorised learners treated the end of a match as terminal where PPO bootstraps through it,
  and the bootstrapped target used the **current** step's alive mask (`masks`) instead of `next_masks`. Both were the
  same in the two factorised methods, so they do not explain a QMIX-versus-VDN difference, but they may have cost both
  something against CTDE. The committed checkpoints predate A-61.
* *A comparison with the other experiments.* CTDE's win rate here (0.50 and 0.61) is its share against these two
  opponents. The CTDE of the study's CTDE-CTE-DTE experiment (0.40) faced a different opponent set, so the numbers are
  not comparable.
* *Bit-reproducibility.* The replicates were trained four at a time, so a rerun lands at the same statistics, not
  necessarily the same digits
  ([A-47](11_code_audit.md#the-jax-training-update-is-not-bit-deterministic-under-concurrent-load), measured again in
  [§ 8.1](#learning-curves)).

The engine was frozen for the whole campaign: `git diff a19015a -- src scripts/run_experiment.py scripts/run_study.py
ctde_arena/scripts/run_experiment.py` is empty at its end. `scripts/plot_study.py` and `scripts/run_item19_campaign.sh`
were edited afterwards, for the figure of § 8.1 only.

**Reproduce:** `bash scripts/run_item19_campaign.sh` (about 6.7 hours at four jobs: 158.8 min for the matched arm, 135.9
for width 128 and 104.9 for the JAX curves of § 8.1), then `python scripts/report_study.py --results-dir
results/study_qmix_matched`. The tables above are recomputed from
`results/study_qmix_matched/per_seed_metrics.csv` and `results/study_qmix_width128/per_seed_metrics.csv`.

### The earlier smoke test

`scripts/train_qmix_study.py` (4,000 steps at three seeds, 15 matches each, `results/study_qmix/`) showed the stack running
end to end and stays **a smoke test**: slots not rotated (the Team 3 spawn wins 48.8 % of matches in the committed arena,
[A-32](11_code_audit.md#the-arena-spawn-geometry-is-not-symmetric)), a hidden width of 64 against CTDE's 128, a QMIX loss
that did not yet mask dead agents, and an epsilon that had barely decayed (about 2,000 updates at 0.9995 leave it above
0.37). Its win rates (CTDE 0.600, VDN 0.333, QMIX 0.044, with seed 3 reversing the order) are superseded by the campaign
above and should not be quoted.

---

## 8.17 League mechanics check: ratings and payoffs over untrained controllers <a name="league-benchmark"></a>

`scripts/train_league.py` was originally run as a mechanics check of `src/marl_arena/rl/league.py` — a multi-team Elo
system, a head-to-head payoff matrix, prioritised fictitious self-play (PFSP) matchmaking and a fictitious-play Nash
solver — in the real arena, for 6 generations of 10 matches per main agent (`results/league_campaign/`). **That
committed run did not train policies across generations, so it is a check that the bookkeeping runs, not a
league-training result.** The code defects in `LeagueManager` and `scripts/train_league.py` have since been fixed
([A-63](11_code_audit.md#league-sampling-and-script-defects)), so the script now persists `LeaguePolicy.params` across
generations, binds controllers to their arena slots, trains exploiters and freezes anchors. The
[completed league](13_followup.md#league) used the repaired code for ten seeds and six generations.

The following description applies to the historical script only.

* For every focal main agent and generation it builds **fresh controllers** (`load_checkpoints=False`, a new seed)
  for the focal policy and its two sampled opponents. A controller can learn online inside its ten matches and is
  then discarded.
* `LeaguePolicy.params` is `None` for the three founding policies and is never filled in or loaded:
  `instantiate_controller_for_policy` reads only the policy's id and role. Nothing carries weights from one
  generation to the next.
* The "historical anchors" and "main exploiters" are created every second generation by
  `LeagueManager.checkpoint_policy`, which **copies the leader's match count, wins and Elo**. Nothing trains an
  exploiter against the leader, and the generation-6 copies are created after the last match, so they never play.

The final table (`leaderboard.json`; "Nash" is the fictitious-play weight over all nine policies):

| Rank | Policy | Role | Elo | Matches | Wins | Win rate | Nash |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | `main_ctde` | main agent | 1404.6 | 120 | 58 | 0.483 | 0.996 |
| 2 | `anchor_main_ctde_g6` | anchor | 1404.6 | 120 | 58 | 0.483 | 0.001 |
| 3 | `exploiter_main_ctde_g6` | exploiter | 1404.6 | 120 | 58 | 0.483 | 0.001 |
| 4 | `anchor_main_ctde_g4` | anchor | 1368.3 | 130 | 60 | 0.462 | 0.001 |
| 5 | `exploiter_main_ctde_g4` | exploiter | 1282.6 | 130 | 57 | 0.438 | 0.001 |
| 6 | `main_qmix` | main agent | 1252.3 | 140 | 34 | 0.243 | 0.001 |
| 7 | `anchor_main_vdn_g2` | anchor | 1176.7 | 100 | 35 | 0.350 | 0.001 |
| 8 | `exploiter_main_vdn_g2` | exploiter | 1166.7 | 90 | 32 | 0.356 | 0.001 |
| 9 | `main_vdn` | main agent | 1109.4 | 150 | 44 | 0.293 | 0.001 |

**How to read it.**

* Ranks 1-3 are one row printed three times: the two generation-6 copies carry the leader's counters and have no
  record of their own. That is why their Elo, matches and wins are identical to the digit.
* The Elo of a main agent is the rating of a from-scratch learner of that architecture after at most ten matches of
  online learning, against opponents that are likewise fresh. The ordering CTDE above QMIX above VDN is consistent
  with [§ 8.16](#qmix-benchmark) (CTDE ahead of QMIX and VDN under the full protocol) but is not evidence for it:
  slots are not rotated, widths are not matched and the budget is a handful of matches.
* The Nash weights (0.996 on `main_ctde`) come from a payoff matrix in which the generation-6 anchor and exploiter
  have no head-to-head entries and the earlier ones are untrained copies. They say nothing about whether any
  policy is exploitable, and nothing in this campaign is evidence that exploiters or anchors stabilise training
  or prevent cyclic intransitivity (docs/10 § 10.1): none was trained, and intransitivity was not measured.

**What the run verifies.** The Elo update, PFSP sampling, payoff bookkeeping and the Nash solver run end to end
over real matches; `tests/test_league_training.py` pins their arithmetic and `tests/test_league_campaign.py` runs both
campaign scripts end to end at a tiny budget. The historical directory remains unchanged.

## 8.18 Corrected comparisons and league results

[Chapter 13](13_followup.md) reports three completed ten-seed comparisons and the trained league.
After A-61 and A-64, with a screened learning rate and cycled spawns, CTDE led QMIX and VDN at both
capacity settings. In the separate MAPPO comparison no pair cleared the corrected threshold.
League progress was evaluated against frozen founders, separately from training Elo.
