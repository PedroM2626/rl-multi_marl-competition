# Experiment 2 — CTDE Variants Arena (`ctde_arena/`)

Second experiment of [RL Multi MARL Competition](../README.md). It holds the engine, reward
function and optimiser fixed at the **CTDE** paradigm and varies the architecture inside it, comparing
three ways of giving three decentralised actors a learning signal:

1. **CTDE-VD — Value Decomposition.** Team value is the sum of per-agent terms, in the spirit of VDN.
2. **CTDE-CAC — Centralised Actor-Critic.** Local actors, one critic over the full joint state, in the
   spirit of MAPPO.
3. **CTDE-Comm — Explicit Communication.** Actors exchange differentiable, mean-pooled messages at
   execution time, in the spirit of CommNet.

Each paradigm controls one team; three teams of three agents fight in the same arena.

The original study used PyTorch. [The JAX/Rust replication](../docs/08_results.md#v3) retrained
both experiment trees. The [follow-up comparisons and league](../docs/13_followup.md) run from the
repository root and use different opponents from this experiment.

> The parent repository's root is **Experiment 1**, which compares CTE × DTE × CTDE.
> Full technical detail for both lives in [`docs/`](../docs/README.md). This document covers what is
> specific to Experiment 2.

## Status of this experiment

| Aspect | State |
|---|---|
| Historical 100k-step run | 456 matches, artefacts committed under `data/historical_100k/` |
| Replicated study | 10 seeds × 500,000 steps, slot-rotated, held-out greedy evaluation — [results](../docs/08_results.md#replicated-study) |
| Promoted replicate in `data/` | seed 2, chosen as the one least distant from the study means (`data/PROVENANCE.json`) |
| Untrained baseline | 300 matches in both greedy and uniform modes (`results/baseline/`) |
| Historical PyTorch training replay | yes, verified with `--no-mlflow` |
| Current JAX/Rust replay | the whole study re-trained on it, 10 seeds ([§ 8.14](../docs/08_results.md#v3)): the null reproduces, the leader changes; with every docs/10 remedy on (v3) nothing separates in this experiment, and the spread v3 removes is the held-out readout's spawn assignment rather than training ([§ 8.14](../docs/08_results.md#which-remedy)) |
| License | MIT — [`LICENSE`](../LICENSE) at the repository root covers this tree as well as experiment 1 |
| MLflow curves | **1 logged point** for the 100k run — see [A-9](../docs/11_code_audit.md#mlflow-cadence) |
| Current tests<!--auto:ctde-status--> | 100 passed, 1 skipped, **67 %** statements / **54 %** branches |
| Cross-experiment round-robin | hosted here, since this tree's package is the superset holding all six architectures |
| Absolute strength vs random opponents | `results/absolute_ten/` at the repository root (ten checkpoint sets — every replicate either experiment trained), from `scripts/run_absolute_eval.py`; `results/absolute_six/` is its six-set predecessor, `results/absolute_blocks/` and `results/absolute/` are the three-set and promoted-set predecessors, kept because [§ 8.11](../docs/08_results.md#absolute-strength) quotes their history ([§ 8.11](../docs/08_results.md#absolute-strength)) |
| Docker image | 110-step training, MLflow and checkpoint reload verified |

Read [Results](../docs/08_results.md) and [Threats to validity](../docs/10_threats_to_validity.md)
before quoting any number from here. Everything in the "historical" tables is superseded by the replicated
study; it is kept because those artefacts still ship.

## Architecture

| Team | Paradigm | Actor | Critic | Actor params | Critic params |
|---|---|---|---|---:|---:|
| Team 1 | CTDE-VD | `ActorNetwork` (local obs) | `ValueDecompositionCriticNetwork` | 35,465 | 17,409 |
| Team 2 | CTDE-CAC | `ActorNetwork` (local obs) | `CentralizedCriticNetwork` (joint state) | 35,465 | 39,041 |
| Team 3 | CTDE-Comm | `CommActorNetwork` (local obs + message) | `CentralizedCriticNetwork` (joint state) | 37,644 | 39,041 |

Layer-by-layer specifications: [§ Network architectures](../docs/05_network_architectures.md).

Two implementation facts that change how the comparison should be read:

* **`update_ctde_vd` is a one-line alias of `update_ctde`.** The only difference between the VD and CAC
  arms is the critic's `forward` — and its input capacity, since VD's critic is half the size.
  [§ 6.4](../docs/06_optimisation_procedure.md#64-the-three-update-paths).
* **VD does not decompose over local observations.** The documented formula is
  \(V_{\text{tot}}(s) = \sum_i V_i(o_i)\); the code computes \(\sum_i V_i(\text{slice}_i(s))\) from the
  *global* vector, so it is not a decentralisable factorisation.
  [§ 5.4](../docs/05_network_architectures.md#valuedecompositioncriticnetwork). `VD_LOCAL_CRITIC=true` switches
  in the decomposition the label names ([§ 6.8](../docs/06_optimisation_procedure.md#68-the-docs10-remedies-as-switches)).
* **Comm uses one communication round**, and dead allies contribute a learned non-zero constant message
  because their observations are zero-filled rather than masked.
  [§ 5.5](../docs/05_network_architectures.md#commactornetwork). `COMM_ROUNDS` and `COMM_MASK_DEAD=true` switch in
  more rounds and a live-only mean ([§ 6.8](../docs/06_optimisation_procedure.md#68-the-docs10-remedies-as-switches)).

## Differences from the root experiment

This tree runs the repository's one engine. It used to carry a fork of it, which meant every engine fix
had to be applied twice; once the parity test had reduced the fork to a single line -- the paradigm cycle
-- that line moved into `.env` (`PARADIGM_CYCLE=CTDE-VD,CTDE-CAC,CTDE-Comm`) and the copy was deleted
([§ Cross-tree divergence](../docs/11_code_audit.md#cross-tree-divergence)). `src/marl_arena/__init__.py`
here is a shim: it points the package's import path at `../src/marl_arena` and names this directory as the
project, so this tree still reads its own `.env`, `data/` and `requirements.txt`, and every script and test
here imports exactly as before. `tests/test_tree_parity.py` asserts that the shim is all this `src/` holds.

What still differs is tooling: `scripts/train_rl.py` adds the MLflow run, parameters, metrics and artefacts. `requirements.txt` adds `mlflow==3.17.2`; and this tree has the `Dockerfile`, which is
built from the repository root because the engine lives there. `RANDOM_SEED` also differs (2 here, 9 at the root) because each value is the one that makes
`python main.py` load that tree's promoted checkpoints.

**The physics, the reward, the termination rule, the observation encoder and the collision solver are the
same code in both experiments**, so every engine fix listed in
[§ Code audit](../docs/11_code_audit.md) — the control law, the memory leak, the tie-break, the observation
scaling, the slot rotation — applies to experiment 2 as well. They were applied twice, and the parity test
is what proves it rather than what hopes it.

The full divergence history, including the unintended drift that was removed, is
[§ Cross-tree divergence](../docs/11_code_audit.md#cross-tree-divergence).

## Installation

```bash
git lfs install                    # the checkpoints are Git LFS objects
cd ctde_arena
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install maturin==1.15.0
# Install Rust stable with rustup, then build the native extension -- the one crate, at the repository root:
cd ../native/arena_core
maturin develop --release
cd ../../ctde_arena
```

Pinned runtime: `ursina==6.1.2`, `numpy==2.2.6`, `matplotlib==3.10.3`, `pandas==2.3.3`,
`python-dotenv==1.2.4`, `jax==0.4.38`, `jaxlib==0.4.38`, `pytest==9.2.0`, `mlflow==3.17.2`. Rust stable and `maturin==1.15.0`
build the optional `marl_arena_rust` extension.

## Training and MLOps

```bash
python scripts/train_rl.py
```

The local `CTDE_Comparison_Arena` experiment records a run named `ppo_seed<seed>`.
Each run logs scalar configuration fields, seed, initialisation mode, target steps, slot rotation,
device and randomisation settings. The first completed match, periodic updates and final step
record cumulative performance and available PPO statistics. The run also stores `runtime.json`,
checkpoints, exported plots when available and `logs/training_log.json`.

```bash
mlflow ui --backend-store-uri file:./mlruns
```

> **Historical 100k run.** The metric call sat inside the `RL_LOG_EVERY_STEPS` branch,
> which is evaluated at a match boundary; with a 50,000-step cadence and a 100,000-step budget it fires
> **once**, at step 50,793, and the loop then exits. The 100k run therefore has a single logged point per
> metric and no learning curve. `mlruns/` is git-ignored; the 48 points that do exist are exported to
> [`data/mlflow_export/`](../docs/07_experimental_protocol.md#73-runs-actually-performed) so the claim is
> checkable. [A-9](../docs/11_code_audit.md#mlflow-cadence).

The mid-training snapshot at 50,793 steps already reproduces the final ordering:

| Team | Win rate @50,793 | Final cumulative |
|---|---:|---:|
| CTDE-VD | 0.4039 | 0.4067 |
| CTDE-CAC | 0.4433 | 0.4289 |
| CTDE-Comm | 0.1527 | 0.1644 |

## Visual simulation

**Experiment 2 as the trained policies actually play it** — CTDE-Comm (red) vs CTDE-VD (blue) vs
CTDE-CAC (green), seed 2, slot rotation 2, rendered by Ursina offscreen on the fixed training timestep and
selected greedily, which is the same configuration the study measures. The per-frame alive and shot counts
are in [`../docs/assets/gameplay_exp2.json`](../docs/assets/gameplay_exp2.json).

![Experiment 2 gameplay](../docs/assets/gameplay_exp2.gif)

Regenerate with `python scripts/render_trailer.py --frames 240 --fps 14 --out ../docs/assets/gameplay_exp2.gif`
from this directory. See the [root README](../README.md#what-the-arena-looks-like) for what the render path
does and does not guarantee.

```bash
python main.py
```

Loads `data/checkpoints/team_N_<paradigm>.npz` and runs the arena with greedy actions. Which paradigm is in
which slot is `RANDOM_SEED % 3`; at the shipped value of 2 the promoted replicate (seed 2, rotation 2) maps
Team 1 → red / CTDE-Comm, Team 2 → blue / CTDE-VD, Team 3 → green / CTDE-CAC, and the legend panel and
obstacle colours are built from the live variant rather than hard-coded. Orbit with `EditorCamera`;
**Restart Match** resets.

If you change `RANDOM_SEED` to a value with a different remainder, the checkpoint files for those slots do
not exist and each controller now **warns** instead of silently running random networks. To demo the shipped
policies, keep the seed's remainder at 2.

## Docker

```bash
# from the repository root: the image needs the shared engine in src/ as well as this tree
docker build -t ctde-arena -f ctde_arena/Dockerfile .
docker run --rm -v ${PWD}/ctde_arena/data:/repo/ctde_arena/data -v ${PWD}/ctde_arena/mlruns:/repo/ctde_arena/mlruns ctde-arena
```

`python:3.10-slim` plus OpenGL/X11 libraries; `CMD` is headless training. Run
`docker run --rm ctde-arena python scripts/smoke_training.py` for the isolated training and reload check.

## Results

### Replicated study — primary evidence

10 independent replicates at 500,000 steps each, with the paradigm-to-slot assignment rotated by
`seed % 3`, each measured by 150 held-out greedy matches on the fixed evaluation variant. Full analysis:
[§ 8.1 Replicated study](../docs/08_results.md#replicated-study).

| Paradigm | Mean win rate | Between-seed SD | Pooled wins | Pooled 95 % CI | Elim./match | Survival | Shots/match | Accuracy |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **CTDE-VD** | **0.367** | 0.171 | 551/1500 | [0.343, 0.392] | 1.97 | 23.1 s | 92.8 | 3.01 % |
| CTDE-Comm | 0.331 | 0.218 | 496/1500 | [0.307, 0.355] | 2.18 | 19.2 s | 111.6 | 2.40 % |
| CTDE-CAC | 0.282 | 0.182 | 423/1500 | [0.260, 0.305] | 1.98 | 21.5 s | 112.3 | 2.35 % |

Per-seed held-out win rate — every column is one independent replicate:

| Paradigm | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | s10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CTDE-VD | 0.387 | 0.367 | 0.153 | 0.547 | 0.220 | 0.153 | 0.373 | 0.273 | 0.613 | 0.587 |
| CTDE-Comm | 0.253 | 0.253 | 0.553 | 0.173 | 0.153 | **0.767** | 0.580 | 0.193 | 0.187 | 0.193 |
| CTDE-CAC | 0.340 | 0.333 | 0.280 | 0.220 | 0.620 | 0.067 | **0.047** | 0.520 | 0.187 | 0.207 |

> **Nothing here is statistically distinguishable.** Paired per-seed *t*-tests give *p* = 0.679 (CAC vs
> Comm), 0.363 (CAC vs VD) and 0.746 (Comm vs VD). The forward power analysis in
> [§ 8.1](../docs/08_results.md#power-analysis) puts those comparisons at ~576, ~117 and ~939 replicates —
> 100 to 1,700 CPU-hours. The match-level Fisher tests reject two of the three, which is the anti-conservative
> treatment this design warns about.
>
> Three of these ten replicates end most of their matches on the 90 s clock rather than by elimination
> ([§ 8.1](../docs/08_results.md#two-regimes)), so part of what this table ranks is survival-to-buzzer, not
> fighting.

### Both historical conclusions reverse

| | Historical (1 seed, training-time, pre-A-1-fix) | Study (10 seeds, held-out, fixed, rotated) |
|---|---|---|
| Order | CAC 42.9 % > VD 40.7 % ≫ **Comm 16.4 %** | **VD 36.7 % > Comm 33.1 % > CAC 28.2 %** |
| Defended claim | "Comm loses to both others" | **does not reproduce** — Comm is now middle |
| Historical winner | CTDE-CAC | **CTDE-CAC finishes last** |

CTDE-Comm moves from last by 26 points to middle, and the arm that historically won finishes third. Either
the broken heading controller produced the original deficit or the single seed did; the data cannot separate
the two, and both readings imply the same operational conclusion — the old ranking was not a property of the
architectures.

The hypothesis this experiment was built around, that Comm needs more steps than the others because messages
must become informative before they help, is not supported by the final evaluations -- and its *trajectory*
cannot be tested from this study at all: the intermediate curve points measured untrained networks
([A-60](../docs/11_code_audit.md#the-intermediate-learning-curve-points-measured-untrained-networks)). The 25 % values quoted here before (0.650 in the 5-seed study, 0.190 here) were
initialisations, which is why their order and sign flipped.

### On a common opponent pool with experiment 1
The three variants here only ever fight each other, so their ranking is conditional on that.
[§ 8.10](../docs/08_results.md#cross-arena) plays all six architectures from both experiments against each
other over **30,000 slot-balanced matches** — ten independently trained checkpoint sets per architecture,
every replicate this study produced, five match streams each: **CTDE-Comm 0.359, CTDE-VD 0.331,
CTDE-CAC 0.315**, against DTE 0.310, CTDE 0.317 and CTE 0.304. Four of the fifteen pairs separate past
Bonferroni-corrected McNemar tests, three of them
robust to leaving any checkpoint set out, and all four are CTDE-Comm above something. Among this tree's own
three variants that means **one** separation: Comm above CAC (*p* = 2.25e-07, robust), with Comm against VD
failing to reach the threshold (*p* = 0.051) and VD against CAC nominal only (*p* = 0.036). That is the mirror
of the six-block pool, where Comm > VD was the separation (*p* = 0.00021) and Comm > CAC was nominal
(*p* = 0.020); at three sets the same two arms looked further apart still (Comm > CAC at *p* = 9.19e-08).
Which of the two pairs separates has moved at every replication step, which is why the leave-one-block-out
column is printed beside every pooled p and why no ordering of these three variants is claimed. Reproduce with
the fifty-run loop of [§ 9.3](../docs/09_reproducibility.md#93-commands).

### Configuration ablations (this experiment too)

`no_dr`, `narrow_64` and `wide_256` re-train these three variants with one key changed each — `no_dr` on
seeds 1-10, the capacity arms on seeds 1-3
([§ 8.13](../docs/08_results.md#ablations)). Domain randomisation off drops CTDE-Comm from 0.331 to 0.216 —
below the control on 8 of its 10 seeds — and swaps it with CTDE-CAC at the bottom of experiment 2, while
halving the hidden width costs Comm 0.020. Neither experiment's ranking is a property of the paradigms alone. Measured on three seeds
this same arm read a 0.253 drop for Comm and put plain CTDE 0.193 *below* its control — on ten seeds CTDE is
0.074 *above* it ([§ 8.13](../docs/08_results.md#no-dr-pool)).

### Against untrained play

`scripts/random_baseline.py`, 300 headless matches. [§ 8.9](../docs/08_results.md#random-baseline) has both
experiments and the interpretation.

| | Uniform random actions | Greedy, untrained | Trained (study mean) |
|---|---:|---:|---:|
| Ended by wipeout | 97.0 % | **2.0 %** | mostly |
| Hit the cap / drawn | 2.0 % / 1.0 % | 56.7 % / **41.3 %** | 2.0 % drawn |
| Survival VD / CAC / Comm | 9.4 / 8.1 / 10.3 s | 83.3 / 63.6 / 84.9 s | 23.1 / 21.5 / 19.2 s |
| Shots/match | 43.5 / 37.5 / 43.4 | 358.2 / 88.2 / 397.9 | 92.8 / 112.3 / 111.6 |
| Accuracy | 5.1 / 5.9 / 6.2 % | **0.10 / 0.10 / 0.20 %** | 3.0 / 2.4 / 2.4 % |
| Win rate | 0.257 / 0.270 / 0.463 | 0.167 / 0.037 / 0.383 | 0.367 / 0.282 / 0.331 |

Training raises conversion by 15–30× over the greedy-untrained floor and largely removes the
timeout-and-draw regime, which is the strongest positive result in this repository. Against genuinely random
aiming, though, trained policies fire more and convert less — the learned skill is engagement, not
marksmanship. The uniform column is tree-independent (it never queries a network), so it is the same 300
matches as the root's, relabelled.

### Historical single-seed run

Cumulative over 456 matches, kept because these artefacts ship in `data/historical_100k/`.
[§ 8.2](../docs/08_results.md#historical-single-seed-runs).

| Team | Paradigm | Win rate | Elim./match | Mean survival | Shot accuracy | Hits | Misses |
|---|---|---:|---:|---:|---:|---:|---:|
| Team 1 | CTDE-VD | 40.67 % | 2.50 | 10.20 s | 11.29 % | 1,125 | 8,843 |
| Team 2 | **CTDE-CAC** | **42.89 %** | **2.63** | 9.83 s | **12.33 %** | 1,184 | 8,417 |
| Team 3 | CTDE-Comm | 16.44 % | 1.96 | 7.47 s | 12.14 % | 883 | 6,390 |

![Comparative dashboard](data/exports/comparative_dashboard.png)

### One historical analysis that survives

**CTDE-Comm's deficit was a firing-volume deficit, not an aiming deficit.** Decomposing
eliminations = shots × accuracy relative to CTDE-VD:

| Team | Shot volume | Accuracy | Product |
|---|---:|---:|---:|
| CTDE-CAC | ×0.963 | ×1.093 | ×1.052 |
| CTDE-Comm | **×0.730** | **×1.076** | ×0.785 |

Comm's accuracy (12.14 %) was *higher* than VD's (11.29 %). At VD's firing volume with its own accuracy it
would have led on eliminations. Whatever limited this arm acted through the decision to shoot, or through
dying sooner — not through missing. That mechanism is architectural and is the best hypothesis left to
test; what did not survive replication is the conclusion that it made Comm the weakest arm.
[§ 8.5](../docs/08_results.md#decomposing-the-elimination-gap).

## Configuration

Same variables as the root experiment; the full table is in
[§ Hyperparameters as trained](../docs/06_optimisation_procedure.md#67-hyperparameters-as-trained).
The values that matter most here:

| Variable | Committed value | Note |
|---|---|---|
| `RL_TRAIN_TOTAL_STEPS` | 1,000,000 | the code default is 3,000,000, so this committed file is what sets the budget; the study overrode it to 500,000 per replicate |
| `RL_LOG_EVERY_STEPS` | 50,000 | periodic cadence in addition to the first and final records |
| `RL_METRICS_EVERY_MATCHES` | 10 | the CSVs hold one match in ten |
| `RL_HIDDEN_DIM` | 128 | two Tanh layers |
| `RL_DEVICE` | cpu | JAX Windows GPU backend is unavailable on this host — [§ 9.1](../docs/09_reproducibility.md#91-environment) |
| `RANDOM_SEED` | 2 | also the slot rotation: `2 % 3 = 2`, which is what the promoted checkpoints need |
| `REWARD_*`, `TERMINATION_CAP_AWARDS_WIN` | committed defaults | the six knobs [§ 4.4.2](../docs/04_mdp_formalisation.md#442-the-reward-and-the-termination-rule-are-configurable) makes configurable, pinned in `.env` at the values the study ran with: 0.015 / 0 (decay off) / 1.2 / −0.5 / −1.0 / true |

## Tests

```bash
cd ctde_arena
python -m pytest tests/ -q        # current totals and coverage: the status table above
```

`test_components.py` checks tensor shapes for the two new networks; `test_ctde_training.py` terminates real
matches and asserts that all three variants' parameters move after a PPO update, that the VD critic slices
the right agents, and that the Comm arm stores 9-wide local observations; `test_control_law.py` pins the
heading-controller fix; `test_collision.py` verifies the swept collision solver against hand-computed entry
parameters and drives a full projectile step long enough to tunnel a barrier; `test_metrics_store.py` covers
the artefact pipeline. The remaining gap is `ui/dashboard.py`.
[§ Coverage](../docs/11_code_audit.md#coverage).

Run the two trees' suites separately — from the root, `pytest tests/ ctde_arena/tests/` fails at collection
because each tree prepends its own `src/`.

## Open work for this experiment

1. **Done.** MLflow records the first completed match, periodic updates and the final step. The 110-step check recorded steps 51, 102 and 110.
2. ~~Rotate which team slot each variant occupies~~ **Done** — `paradigm_rotation = seed % 3`, recorded in
   every `run_summary.json`.
3. **Implemented.** Set `COMM_MASK_DEAD=true` for the masked communication path used in v3.
4. Match critic capacity across VD and CAC before interpreting that contrast — VD's critic is 17,409
   parameters against CAC's 39,041, so the exp-2 arms differ in critic size as well as in information
   flow.
5. ~~Report shots per second-of-alive-life per agent~~ **Done** — `shots per match / (3 x mean survival)`,
   reported by both instruments and discussed in
   [§ Firing volume per unit of alive life](../docs/08_results.md#firing-rate). The answer for this tree:
   Comm is the *most* prolific arm per second it is standing (1.935 study, 1.93 on the common pool), so its
   raw volume was never restraint; VD is the least (1.340) while also firing the fewest shots.
6. **Done.** The Docker job trains and reloads all three policies.
