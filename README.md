# RL Multi MARL Competition

Nine agents compete in three teams of three. The shared engine uses JAX for training and an optional
Rust extension for movement and collisions. The original PyTorch study compared six PPO architectures.
The [JAX replication](docs/08_results.md#v3) and the [follow-up](docs/13_followup.md) cover the original
comparisons, QMIX, VDN, a shared-reward MAPPO variant and a six-generation league.

> **Full technical documentation lives in [`docs/`](docs/README.md)** — system model, MDP
> formalisation, architectures, optimisation, protocol, results with confidence intervals and power
> analysis, reproducibility, limitations, and a 64-item code audit. This file is the quick start.

[Research dashboard](docs/dashboard.html) · [Follow-up protocol, evidence and limitations](docs/13_followup.md)

Open the downloaded dashboard in a browser. It works offline.

## Documentation

| If you want to… | Read |
|---|---|
| understand what is being tested and why | [Introduction and research questions](docs/01_introduction.md) |
| see how this relates to VDN / MAPPO / CommNet | [Related work](docs/02_related_work.md) |
| understand the physics and combat model, or use the PettingZoo environment | [Arena system model](docs/03_arena_system_model.md) |
| see the exact state, action and reward definitions | [MDP formalisation](docs/04_mdp_formalisation.md) |
| look up a network layer by layer, including QMIX and VDN | [Network architectures](docs/05_network_architectures.md) |
| understand PPO, off-policy QMIX/VDN, and league training | [Optimisation procedure](docs/06_optimisation_procedure.md) |
| know what the CSV columns mean | [Experimental protocol](docs/07_experimental_protocol.md) |
| get the numbers, intervals, significance and power tests | [Results](docs/08_results.md) |
| reproduce a run, or estimate its cost | [Reproducibility](docs/09_reproducibility.md) |
| know what these results cannot support | [Threats to validity](docs/10_threats_to_validity.md) |
| find the bugs before trusting a ranking | [Code audit](docs/11_code_audit.md) |

## Repository status

Honest summary of what is finished and what is not:

| | Experiment 1 (root) | Experiment 2 (`ctde_arena/`) |
|---|---|---|
| Engine and training code | complete | complete |
| Engine shared with the other tree | one package, `src/marl_arena`; the paradigm cycle is a `.env` key | `src/` is a shim onto the root engine, asserted by `tests/test_tree_parity.py` |
| Remedies for every docs/10 threat a code change can address | configuration switches, off by default, byte-identical defaults ([§ 6.8](docs/06_optimisation_procedure.md#68-the-docs10-remedies-as-switches)) | same switches |
| Historical 100k-step run | yes (463 matches) | yes (456 matches) |
| Replicated study | 10 seeds × 500k steps | 10 seeds × 500k steps |
| Held-out greedy evaluation | yes, 150 matches per replicate | yes, 150 matches per replicate |
| Slot rotation across replicates | yes (`paradigm_rotation = seed % 3`) | yes |
| Random-play baseline | yes, greedy and uniform modes | yes, greedy and uniform modes |
| Results committed to Git | yes | yes |
| Checkpoints committed | yes — newly versioned, and loadable by the current code | yes, re-promoted from the study |
| Historical PyTorch training replay | verified | verified with `--no-mlflow` |
| Current JAX/Rust training replay | the whole study re-trained on it, 10 seeds ([§ 8.14](docs/08_results.md#v3)): the null reproduces, the leader changes | same |
| QMIX / VDN value factorisation | [Original runs](docs/08_results.md#qmix-benchmark) predate A-61 and A-64. The [corrected comparison](docs/13_followup.md#full-budget-comparisons) used a tuned common learning rate and cycled spawns. | shared |
| MAPPO | Shared local actor, global critic, team reward and per-agent GAE. Ten seeds against CTDE and DTE. | shared |
| Structured league | [Ten seeds, six generations](docs/13_followup.md#league) with frozen-opponent evaluations. The [earlier run](docs/08_results.md#league-benchmark) tested bookkeeping only. | shared |
| Study with every docs/10 remedy on (v3) | 10 seeds × 500k steps: between-seed SD halved for all six arms, CTDE above CTE on all ten seeds (*p* = 0.002) ([§ 8.14](docs/08_results.md#v3)) | 10 seeds, nothing separates |
| Which remedy does it | `SPAWN_CYCLE_PER_MATCH` and `ARENA_LAYOUT=symmetric` one at a time, 10 seeds each, then the same checkpoints re-read with the key flipped in the evaluation only: both act through the held-out readout, neither through training ([§ 8.14](docs/08_results.md#which-remedy)) | same |
| v3 checkpoints on the opponent scales | versioned, and played on the round-robin (30,000 matches, 12 of 15 pairs separate, CTDE-Comm fifth), the random and the scripted scale ([§ 8.14](docs/08_results.md#v3-pools)) | same |
| Scripted-opponent scale | 4,500 matches, the study's ten blocks against an engage-and-fire rule: trained arms win 0.248–0.347, about an equal team's share ([§ 8.11](docs/08_results.md#scripted-opponents)) | shared |
| MLflow tracking | n/a | first match, periodic and final metrics. The historical 100k run logged one point |
| Cross-experiment round-robin | 30,000 matches, all six arms on common opponents, 10 checkpoint sets x 5 harness seeds — every replicate either experiment trained (shared, run from `ctde_arena/`) | same |
| Absolute strength vs random opponents | 4,500 matches over all 10 checkpoint sets — the same population as the round-robin — slot-matched null 0.330 ([§ 8.11](docs/08_results.md#absolute-strength)) | same |
| Round-robin re-measured under arena v2 | the same 60 networks under the v2 rule, 30,000 matches at the headline's ten blocks: the same 17,614 wipeout matches, top of the ordering intact, bottom swapped (CTE last under the committed rule, DTE last under v2), and 8 pairs separate instead of 4 ([§ 8.12](docs/08_results.md#arena-v2-pool)) | same |
| Round-robin re-measured on the capacity arms | `narrow_64` and `wide_256` played on the common pool, 3 blocks x 5 seeds each: at half width the arm that leads the field falls from 1st to 5th, at double width a different arm falls from 4th to last ([§ 8.13](docs/08_results.md#capacity-pool)) | same |
| Round-robin re-measured on `no_dr` checkpoints | 10 blocks × 5 seeds, 30,000 matches — the headline's own replication: the field reorders around CTDE (0.317 → 0.354, 3rd → **1st**) and CTDE-Comm falls to 4th (0.359 → 0.299), ten of fifteen pairs separate against four in the committed pool, and between-block SD is 1.3× to 4.5× the committed pool's in five of six arms. The three-block version of this table put CTE **second**; at ten blocks it is sixth again ([§ 8.13](docs/08_results.md#no-dr-pool)) | same |
| Optimiser traces for the whole study | The twenty replicates re-trained with the capture in place — 60/60 checkpoints byte-identical to the versioned set — and correlated against the readout: nothing survives correction or a change of unit to the run, and the collapsed replicate is mid-field in its own KL and entropy ([§ 8.1](docs/08_results.md#traces-measured)) | same |
| Study re-measured under a sampled readout | 27,000 held-out matches over the same sixty cells at T = 0 / 0.5 / 1; the T = 0 control is bit-identical to the published study, and experiment 2's first place moves from CTDE-VD to CTDE-Comm ([§ 8.1](docs/08_results.md#readout-re-measured)) | same |
| Arena-v2 re-measurement | 10 seeds × 500k steps under a decayed alive bonus and draw-on-cap ([§ 8.12](docs/08_results.md#arena-v2)) | same |
| Configuration ablations | `no_dr` at 10 seeds × both experiments (the control's full replication), `narrow_64` and `wide_256` at 3 on PyTorch and at 10 on JAX ([§ 8.13](docs/08_results.md#capacity-ten)); `no_dr` also on the random pool ([§ 8.13](docs/08_results.md#no-dr-absolute)) | same |
| Study re-measured at the shipped step budget | the same twenty replicates trained to 3,000,000 steps instead of 500,000: the lead changes hands in **both** experiments (CTDE 0.429 overtakes DTE; CTDE-Comm 0.395 takes first while CTDE-VD falls to last) and no paired comparison clears the corrected bar ([§ 8.13](docs/08_results.md#budget-3m)) | same |
| Dependency audit | The measured PyTorch lock has recorded advisories and is kept for historical reproduction ([§ 9.10](docs/09_reproducibility.md#dependency-audit)); the runtime requirements are audited and CI-gated too, with 0 advised pins since `python-dotenv`, `pytest` and `mlflow` were upgraded ([§ 9.10](docs/09_reproducibility.md#runtime-dependency-audit)) | same |
| Gameplay clips of the trained policies | yes (`docs/assets/`) | yes |
| Current tests<!--auto:readme-status--> | 273 passed, 1 skipped, **91 %** statements / **82 %** branches | 100 passed, 1 skipped, **67 %** statements / **54 %** branches |
| Continuous integration | both suites on Ubuntu (Python 3.10 and 3.11) and Windows, a Rust parity job that cannot skip, a Docker build, tree parity, documentation links, inventory and pooled/absolute re-derivation, artefact-path portability, campaign-script syntax — and the re-derivation gate is what caught [A-42](docs/11_code_audit.md#a-committed-artefact-recorded-windows-paths) ([§ 9.4](docs/09_reproducibility.md#continuous-integration)) | same jobs |
| Docker | n/a | 110-step training, MLflow logging and checkpoint reload verified |

Seven defects documented in the audit were **fixed** during this work, and each changed what the results
mean:

* **A-1** — the low-level heading controller computed its bearing from the vertical axis, so turning was
  effectively saturated noise. Every policy trained before the fix learned in that world, which is why the
  original single-seed numbers are now labelled historical and the study was re-run.
  [Details](docs/11_code_audit.md#turn-control-defect).
* **A-2** — `BaseTeamController` retained every transition forever: 4.53 KB per env step, ~13.6 GB
  extrapolated to 3 M steps. That, not compute, is what made a replicated study impossible. Now 16 B per
  step. [Details](docs/11_code_audit.md#unbounded-transition-retention).
* **A-3** — root-anchored `.gitignore` patterns excluded experiment 1's data while committing experiment
  2's, so cloning the repo left you unable to recompute experiment 1's headline table. Both trees are now
  versioned. [Details](docs/11_code_audit.md#versioning).
* **A-10** — a three-way tie on survivors was resolved by dictionary order, so a slot name chose the winner.
  Ties are now reported as draws.
* **A-17** — observations mixed metres with radians and normalised nothing, so the same agent produced
  features three orders of magnitude apart. Local and global observations are now scaled by the arena
  half-size — which also means the old checkpoints no longer load, and are labelled as historical.
* **A-27** — paradigm-to-slot assignment was fixed, so a slot effect was indistinguishable from an
  architecture effect even across seeds. It is now rotated by `seed % 3`.
* **A-53** — the study launcher passed experiment 1's `.env` to experiment 2's child processes, so the first
  pass of every JAX study trained experiment 1's arms under experiment 2's labels. The 40 affected runs were
  re-trained and collection now refuses such a run
  ([details](docs/11_code_audit.md#the-study-launcher-leaked-one-trees-configuration-into-the-other)).

Still open, and load-bearing for how the results may be read: the study is **underpowered by a wide
margin** (~47 to ~939 replicates, [§ 8.1](docs/08_results.md#power-analysis)), a quarter of replicates
decide matches on the 90 s clock rather than by eliminations
([§ 8.1](docs/08_results.md#two-regimes)), one replicate in sixty reads out as a never-fires policy
([§ 8.1](docs/08_results.md#leave-one-out)). The published PyTorch study has now
been re-read under the cycled readout (`results/readout_remedies/study_cycled`), confirming that slot bias was ~70 %
of its observed variance (mean SD falls from 0.178 to 0.101, *p* = 0.0014), while binomial match noise accounts for
~0.037 and run-to-run training variance is 0.094 ([§ 8.14](docs/08_results.md#which-remedy); [docs/11 item 17](docs/11_code_audit.md)).

## The two experiments

| | Location | Compares | Tracking |
|---|---|---|---|
| **1** | repository root | CTE × DTE × CTDE | JSON / CSV / PNG under `data/` |
| **2** | `ctde_arena/` | CTDE-VD × CTDE-CAC × CTDE-Comm | MLflow + `ctde_arena/data/` |

**Experiment 1 — training and execution paradigms.**

| Team | Paradigm | Actor | Critic |
|---|---|---|---|
| Team 1 | CTE | joint state + slot | joint state |
| Team 2 | DTE | local observation | own value head |
| Team 3 | CTDE | local observation | joint state |

**Experiment 2 — CTDE internals.**

| Team | Paradigm | Idea |
|---|---|---|
| Team 1 | CTDE-VD | additive per-agent value terms (VDN-style) |
| Team 2 | CTDE-CAC | centralised critic over the joint state (MAPPO-style) |
| Team 3 | CTDE-Comm | differentiable mean-pooled messages (CommNet-style) |

## What the arena looks like

Both clips are the real renderer, not a re-drawn approximation: Ursina in offscreen window mode, the same
visual classes `main.py` uses, stepping on the same fixed `SIM_STEP_DT` the training loop uses, running the
**promoted replicate's trained policies under greedy action selection** — the same configuration the study
measures. The screen-space legend and overlay are hidden because the burn-in caption repeats them.

**Experiment 1 — CTE (red) vs DTE (blue) vs CTDE (green)**, seed 9, slot rotation 0.

![Experiment 1 gameplay](docs/assets/gameplay_exp1.gif)

**Experiment 2 — CTDE-Comm (red) vs CTDE-VD (blue) vs CTDE-CAC (green)**, seed 2, slot rotation 2.

![Experiment 2 gameplay](docs/assets/gameplay_exp2.gif)

What each clip shows is recorded beside it in `docs/assets/gameplay_exp*.json` — frame count, seed, rotation,
paradigm per slot, the alive count and cumulative shot count per frame — so the caption is checkable rather
than decorative. Note that these are *single* replicates: the ranking they might appear to illustrate is not
a finding of this study ([§ 8.1](docs/08_results.md#leave-one-out)).

Regenerate either with:

```bash
python scripts/render_trailer.py --frames 240 --fps 14 --out docs/assets/gameplay_exp1.gif
cd ctde_arena && python scripts/render_trailer.py --frames 240 --fps 14 \
    --out ../docs/assets/gameplay_exp2.gif
```

Requires `ursina==6.1.2` and `pillow`, and a GPU context that accepts an offscreen window — this one does,
but the render path is not covered by the test suite, so treat a failure there as environment, not code. The
command writes the sidecar beside the clip in the same run, so a regenerated clip cannot lose the record that
makes its caption checkable.

Both experiments run on one engine (`src/marl_arena`; `ctde_arena/src` is a shim onto it), but each keeps its
own `.env`, `requirements.txt` and `data/`, and the `.env` is what picks the arms. Run all commands **from
the experiment's own directory**.

## Results at a glance

### December 2026 follow-up

Each comparison used ten independent training seeds, 500,000 steps per seed and 150 final matches per seed.
The percentages are mean greedy win rates within each three-way matchup.

| Setting | Mean win rates |
|---|---|
| [Matched parameter target](results/followup/matched/README.md) | CTDE 54.00% · QMIX 21.53% · VDN 22.20% |
| [Width 128](results/followup/width128/README.md) | CTDE 55.27% · QMIX 19.73% · VDN 20.00% |
| [MAPPO comparison](results/followup/mappo/README.md) | MAPPO 36.80% · CTDE 32.20% · DTE 28.93% |

CTDE led both factorised methods after correction for three paired tests per setting. The MAPPO
comparison had no significant pair. [Chapter 13](docs/13_followup.md) explains the changes in learning
rate and spawn cycling and reports separate league results against frozen founders.

### Original study

Held-out greedy win rate, 10 independent replicates per experiment at 500,000 steps, 150 evaluation matches
each, with the paradigm-to-slot assignment rotated across seeds, trained on the PyTorch runtime. Full analysis:
[§ Results](docs/08_results.md#replicated-study); its JAX re-training and the v3 study, which change the leader
in both experiments, are in [§ 8.14](docs/08_results.md#v3).

| Experiment | Paradigm | Mean win rate | Between-seed SD | Pooled 95 % CI | Best in |
|---|---|---:|---:|---|---:|
| 1 | **DTE** | **0.381** | 0.191 | [0.356, 0.406] | 6/10 |
| 1 | CTDE | 0.326 | 0.187 | [0.303, 0.350] | 3/10 |
| 1 | CTE | 0.252 | 0.122 | [0.231, 0.275] | 1/10 |
| 2 | **CTDE-VD** | **0.367** | 0.171 | [0.343, 0.392] | 5/10 |
| 2 | CTDE-Comm | 0.331 | 0.218 | [0.307, 0.355] | 3/10 |
| 2 | CTDE-CAC | 0.282 | 0.182 | [0.260, 0.305] | 2/10 |

**No pairwise comparison is significant at the seed level.** The independent unit is the replicate, not the
match; paired per-seed *t*-tests give *p* = 0.158 to 0.746 across all six comparisons. The match-level
Fisher tests call five of the six significant —
[§ 8.1](docs/08_results.md#replicated-study) shows why that treatment is anti-conservative here.

Findings worth knowing before reading anything else:

* **Both historical headline results fail to reproduce.** With one seed, CTDE-Comm finished last by 26
  points and CTDE-CAC first; replicated, Comm is middle and CAC is last. In experiment 1 the CTDE arm is
  now second behind DTE.
* **Run-to-run variance exceeds the architecture effects.** Single replicates of one architecture range
  from 0.000 to 0.767 win rate, and forward power puts the cheapest comparison at ~47 replicates and the
  rest at 110–939 ([§ 8.1](docs/08_results.md#power-analysis)).
* **One replicate reverses the experiment 1 ranking.** Seed 6's CTDE arm reads out at 3.8 shots per match
  and 0.000 wins; remove it and CTDE goes from second to first, flipping the sign of its difference against
  DTE ([§ 8.1](docs/08_results.md#leave-one-out)).
* **The greedy readout is not the trained policy — and one experiment's winner turns out to be its
  artefact.** That same seed-6 arm *led its own match* during
  training on kills (2.68/match) and accuracy (10.4 %) — and the held-out protocol turns it into something
that never fires, under **every** action rule (0.020 with 7–8 shots at T = 0.5 and T = 1), so the anomaly
is evaluation against fixed opponents rather than argmax. Pooled over all 60 arm-replicate cells, greedy win rate has **2.5× the spread** of the sampled
  policy it summarises (SD 0.177 vs 0.072) and reproduces its rankings just **35.6 %** of the time
  ([§ 8.1 Readout](docs/08_results.md#readout-divergence)). The remedy was then applied rather than
  recommended: all sixty cells were re-played at T = 0, 0.5 and 1 — 27,000 matches — and the T = 0 control
  came back **bit-identical to the published study**, so every difference in the sampled arms is the action
  rule. Under it CTDE-VD, first in experiment 2 at 0.367 under argmax, is **last** at 0.323 (T = 0.5), while
  the between-replicate spread does not shrink at any temperature (0.128–0.220 sampled against
  0.122–0.218 greedy). The
  readout controls which architecture appears best; the instability is not the action rule
  ([§ 8.1 Readout re-measured](docs/08_results.md#readout-re-measured)) — and much of it, it later turned
  out, is the spawn the readout assigns rather than training ([§ 8.14](docs/08_results.md#which-remedy)).
* **Two of every five held-out matches are not measuring fighting.** 37.9 % (exp 1) and 42.4 % (exp 2) of
  the study's held-out matches run to the 90 s clock, and five of twenty replicates are clock-dominated —
  up to 117 of 150 matches. Separated by regime, **the pooled order is the timeout order in both
  experiments**: DTE's and VD's headline leads are survival rates (0.509 and 0.420 at the clock) while the
  fight winners are CTDE (0.397 vs DTE's 0.322) and Comm (0.376 vs VD's 0.340) — and Comm is also the arm
  the common-pool round-robin ranked first, whose pooled order followed its *wipeout* order, the opposite
  residue with a similar clock share ([§ 8.1](docs/08_results.md#two-regimes)).
* **One configuration key moves the outcome more than the paradigm does — and three seeds got its sign
  wrong.** Turning domain randomisation off shifts a paradigm's held-out win rate by up to **0.161**, paired
  on the study's full ten seeds, while the whole between-paradigm spread of the ten-seed study is 0.085–0.129.
  It reorders experiment 1 completely — the control's best arm, DTE, finishes last — and swaps the bottom pair
  in experiment 2. Measured on three seeds the same arm read 0.253, inverted both experiments, and put plain
  CTDE 0.193 *below* its control; on ten seeds CTDE is 0.074 *above* it
  ([§ 8.13](docs/08_results.md#ablations)). At ten seeds, halving or doubling the hidden width moves nothing in
  experiment 1 and lowers only CTDE-Comm in experiment 2 ([§ 8.13](docs/08_results.md#capacity-ten)). So every "X beats Y" claim in this repository is to be read as "under hidden width 128 and
  domain randomisation on".
* **Two opponent pools agree, once each architecture is replicated at the same count on both sides.**
  Ranking the six architectures by how often they beat trained peers and by how often they beat
  uniform-random teams, over **ten** independently trained checkpoints on both scales, gives Spearman
  **+0.886** and Pearson +0.787, with the same arm first (CTDE-Comm) and only two rank swaps between the
  scales. Compared on one checkpoint set against a three-set peer table the identical statistic is **−0.04**,
  and the six-set absolute rates read against the ten-block peer pool give **+0.66** — so the agreement comes
  from replicating the training *and* matching the counts, and the mismatch costs 0.23 of rank correlation
  without changing a single match ([§ 8.11](docs/08_results.md#absolute-strength)).
* **On the shipped runtime the null reproduces and the order does not; with every remedy on, the variance
  halves.** Re-trained on JAX with every default unchanged, neither experiment ranks its arms and both change
  leader (CTDE first in experiment 1, CTDE-Comm in experiment 2). With every docs/10 remedy on together
  (v3), the between-seed SD of all six arms falls — mean 0.171 to 0.093 — and CTDE beats CTE on all ten seeds
  (sign-flip *p* = 0.002) ([§ 8.14](docs/08_results.md#v3)).
* **Much of the "training variance" is the spawn the readout assigns.** Trained one key at a time, spawn
  cycling and the symmetric arena each shrink the spread as much as all of v3 — but re-reading the same
  checkpoints with the key flipped only in the evaluation shows that neither does it through training:
  policies trained under either key, read out the committed way, spread as much as the control (0.175 and
  0.171), while the control's own checkpoints, read with each team cycled through all three spawns, fall from
  0.171 to 0.097 and separate CTDE from CTE (*p* = 0.006) without a weight changing
  ([§ 8.14](docs/08_results.md#which-remedy)). On the common pool the v3 checkpoints separate 12 of 15 pairs,
  with CTDE-Comm fifth ([§ 8.14](docs/08_results.md#v3-pools)).
* **The trained policies are about as strong as a hand-written rule.** Against two scripted teams that
  turn to the nearest enemy and fire, the six arms win 0.248–0.347 — about what an equal team takes from the
  slot rotation — in an order that matches neither the peer pool nor the random pool
  ([§ 8.11](docs/08_results.md#scripted-opponents)).

Against a genuine random-play baseline
([§ 8.9](docs/08_results.md#random-baseline)) training clearly does something — trained agents survive
2–3× longer and end matches by elimination instead of timing out — but it does **not** improve aim:
uniform random shots convert at 5–6 % while trained policies convert at 2.4–3.6 % while firing ~2.5× more.

**And a fourth measurement that puts all six on one scale.** The two experiments never fought each
other, so their tables were comparable only by assumption. [§ 8.10](docs/08_results.md#cross-arena) plays every
three-architecture combination among the six trained policies — **30,000 matches**, common opponents,
slot-balanced, over **ten independently trained checkpoint sets per architecture**, which is every replicate
either experiment produced — and finds Comm 0.359, VD 0.331, CTDE 0.317, CAC 0.315, DTE 0.310, CTE 0.304.
Four of the fifteen pairs clear Bonferroni-corrected McNemar tests, all four put learned communication above
another arm, and three of those survive leaving any one checkpoint set out. What the replication taught is
worth more than the table: the number of separated pairs went **2, then 8, then 5, then 4** as the checkpoint
sets went 1, 3, 6, 10 — and the last step deleted the top band the previous one had created, moving DTE from
second to fifth and CTDE-VD from fifth to second. The stable residue is one arm above four others and **no
ordering at all among the five architectures without learned communication**. It also measures the arena's own
bias: the Team 3 spawn position wins 48.8 % of matches against 22.4 % and 25.7 % for the other two, for every
architecture ([A-32](docs/11_code_audit.md#the-arena-spawn-geometry-is-not-symmetric)).

The two historical single-seed 100k-step runs are still reported, relabelled, in
[§ 8.2](docs/08_results.md#historical-single-seed-runs); their artefacts now live in
`data/historical_100k/`.

## Installation

Requires Python 3.10+. Repeat for each experiment directory.

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Windows PowerShell
                                  # source .venv/bin/activate on POSIX
pip install -r requirements.txt
pip install maturin==1.15.0
# Install Rust stable with rustup, then build the native extension:
cd native/arena_core
maturin develop --release
cd ../..
```

The Rust extension is optional for source-only use; building it enables the native movement and collision
path. There is one crate and one engine: `ctde_arena/src` is a shim onto `src/marl_arena`, so the same
native build serves both experiments. To run experiment 2 with MLflow in this environment, also install
`pip install -r ctde_arena/requirements.txt`. Install `requirements-pettingzoo.txt` for the upstream API tests.

The checkpoints are Git LFS objects: run `git lfs install` before cloning (or `git lfs pull` after), or the
checkout holds pointer files and nothing that loads a policy will run.

`.env` is tracked and identical to `.env.example`; copy the latter if you delete it.

## Usage

| Command | Run from | Effect |
|---|---|---|
| `python scripts/train_rl.py --seed 1` | either | Train; `--from-scratch` skips checkpoint loading |
| `python main.py` | either | 3D arena with the versioned checkpoints, greedy actions |
| `python -m pytest tests/ -q` | either | Test suite (**run the two separately**) |
| `python scripts/plot_metrics.py` | either | `data/metrics/summary.json` → `exports/metrics/` |
| `python scripts/run_experiment.py --seed 1 --steps 500000 --out data/runs/exp1_seed1` | either | One replicate: train, then held-out greedy evaluation |
| `python scripts/run_study.py --steps 500000 --seeds 1,2,3,4,5,6,7,8,9,10 --jobs 20` | root | Fan both experiments out and collect `results/study/` |
| `python scripts/report_study.py` | root | All study tables, paired tests, Fisher tests and forward power |
| `python scripts/plot_study.py --runs-dir <runs> --out <results>` | root | Learning curves of a campaign evaluated after A-60 (the PyTorch study's were withdrawn); repeat `--runs-dir` to add `ctde_arena/data/<runs>` for experiment 2 |
| `bash scripts/run_item19_campaign.sh` | root | Original item 19 launcher. It reuses existing outputs. Use the follow-up commands for the corrected comparison. |
| `python scripts/run_followup.py --jobs 3` | root | Screen learning rates and train the two factorised comparisons and MAPPO |
| `python scripts/run_league_study.py` | root | Train the six-generation league for seeds 1–10 |
| `python scripts/collect_followup.py --require-all` | root | Validate complete groups and export results from local training directories |
| `python scripts/build_dashboard.py` | root | Rebuild the offline dashboard from versioned results |
| `python scripts/check_pettingzoo.py` | root | Run the upstream parallel API and seed tests after installing `requirements-pettingzoo.txt` |
| `python scripts/random_baseline.py --matches 300 --policy uniform` | either | Untrained reference point |
| `python scripts/promote_run.py --experiment exp1 --seed median` | root | Copy one replicate into the versioned `data/` |
| `bash scripts/run_item16_campaign.sh` | root | The v3 checkpoints on the round-robin, random and scripted scales, then the two single-key arms ([§ 8.14](docs/08_results.md#which-remedy)); `bash scripts/run_remedy_readout.sh` re-reads their checkpoints with the key flipped in the evaluation |
| `bash scripts/run_v3_campaign.sh` | root | The JAX replication, v3, the ten-seed capacity arms and the scripted / `no_dr` scales, resumable phase by phase ([§ 8.14](docs/08_results.md#v3)) |
| `mlflow ui --backend-store-uri file:./mlruns` | `ctde_arena/` | Tracking UI |

```bash
# experiment 1: reproduce the whole study
python scripts/run_study.py --steps 500000 --seeds 1,2,3,4,5,6,7,8,9,10 --jobs 20
python scripts/report_study.py
python scripts/plot_study.py

# just look at it
python main.py
```

> **Running the test suites together fails at collection** (`pytest tests/ ctde_arena/tests/`), because
> each tree prepends its own `src/` to `sys.path`. See
> [§ Commands](docs/09_reproducibility.md#93-commands).

> **`train_rl.py` resumes from existing checkpoints** unless you pass `--from-scratch`, and it writes into
> `data/checkpoints/` — which is versioned evidence. Set `ARENA_DATA_DIR` to a scratch directory for
> exploratory runs so a throwaway training job cannot overwrite the shipped policies. This is how the
> original experiment 1 checkpoints were lost
> ([A-24](docs/11_code_audit.md#test-isolation)).

> **`RANDOM_SEED` decides which paradigm sits in which slot** (`seed % 3`), and checkpoint filenames carry
> the slot. The shipped `.env` is set so that `python main.py` loads the promoted policies; a different
> rotation warns rather than silently demoing random networks. See `data/PROVENANCE.json`.

**Cost.** The runtime that trains today is JAX with the optional Rust core. Four warmed repeats of its
benchmark put the Rust route at **290.8 steps/s** against 254.3 for the Python fallback (about +14 %), on CPU
([§ 9.5](docs/09_reproducibility.md#runtime-jax-rust-sample)); profiling then found most of each step's cost
in the host dispatches around the tiny matmuls, and moving slicing, broadcasting and the PPO syncs to the
host — verified value-neutral bit for bit — is worth a further **+30 % Rust / +25 % fallback** in paired
interleaved measurement, and lets four concurrent replicates each train at solo speed
([§ 9.5 host overhead](docs/09_reproducibility.md#host-dispatch-overhead)). The PyTorch figures are
historical: 368 steps/s for the scalar path with one Torch thread
([A-26](docs/11_code_audit.md#gpu-and-thread-scaling)) and 599.5 steps/s for the batched path in a paired
1,500-step run ([A-44](docs/11_code_audit.md#per-agent-policy-dispatch-was-the-training-bottleneck)); the port
has not been shown to beat that second number, and no controlled backend comparison exists. The published
20-replicate study cost **36.2 CPU-hours and 117.5 minutes of wall clock**, measured before batching.
Running more processes at once is not how a JAX campaign gets cheaper: aggregate throughput peaks at about four
concurrent replicates and then falls, because each training process here carries ~104 threads (NumPy's BLAS
pool plus JAX's CPU backend), and the environment caps in `src/marl_arena/config.py` reduce that from 127
without removing it. The measurement and the control that isolates it are in the section above. One more
runtime property a campaign planner needs: under concurrent load the JAX *training update* is not
bit-deterministic — identical-seed runs can differ by a few float32 ulps
([A-47](docs/11_code_audit.md#the-jax-training-update-is-not-bit-deterministic-under-concurrent-load)) — so
byte-frozen checkpoints require running one process at a time.

## Controls in the 3D view

The window uses Ursina's `EditorCamera`: drag to orbit, scroll to zoom. The **Restart Match** button
resets the arena. The right-hand panel is the legend; the top-left overlay lists per-agent status.

## Configuration

Every tunable is read from `.env` by `src/marl_arena/config.py`. The full table with defaults, ranges
and units is in [§ Hyperparameters as trained](docs/06_optimisation_procedure.md#67-hyperparameters-as-trained)
and [§ Match variants](docs/03_arena_system_model.md#36-match-variants-and-domain-randomisation).

Note: `RL_TRAIN_TOTAL_STEPS` is **1,000,000** in both committed `.env` files, while the code default when
the variable is absent is 3,000,000 — the file, not the default, is what sets the budget of a bare
`python scripts/train_rl.py` run ([§ 6.7](docs/06_optimisation_procedure.md#67-hyperparameters-as-trained));
`RANDOM_SEED` is deliberately different per tree (9 and 2) because it also selects the paradigm-to-slot
rotation that the shipped checkpoints need. Of the 47 keys the committed `.env` files list, only these two
differ from the code defaults. `RESPAWN_ENABLED` was removed rather than left inert
([A-16](docs/11_code_audit.md#dead-configuration)). The six reward and termination keys
(`REWARD_ALIVE_BONUS`, `REWARD_ALIVE_DECAY_HALF_LIFE_S`, `REWARD_KILL`, `REWARD_DEATH`, `REWARD_HIT`,
`TERMINATION_CAP_AWARDS_WIN`) are pinned there too, at the values every published number used; they are
configuration rather than literals because the study's own analysis said the survival term and the buzzer
rule were the two likeliest drivers of the ranking
([§ 4.4.2](docs/04_mdp_formalisation.md#442-the-reward-and-the-termination-rule-are-configurable)). So is
`EVAL_TEMPERATURE=0`, the held-out **readout**: 0 is argmax — the readout of every number in this repository —
and a positive value samples the policy's softmax at that temperature
([§ 7.6](docs/07_experimental_protocol.md#76-statistical-treatment-used-in-this-documentation), point 11).

## Repository layout

```text
.
├── main.py                     # experiment 1: 3D arena
├── scripts/
│   ├── train_rl.py             # headless PPO training, seeded by --seed
│   ├── run_experiment.py       # one replicate: train + held-out greedy evaluation (identical in both trees)
│   ├── run_study.py            # fan replicates out across processes, collect results/study/
│   ├── report_study.py         # tables, paired t, Fisher, forward power
│   ├── plot_study.py           # learning-curve figure
│   ├── random_baseline.py      # untrained reference point (greedy / uniform)
│   ├── promote_run.py          # copy one replicate into the versioned data/
│   ├── run_cross_arena.py      # the cross-experiment round-robin; run_absolute_eval.py plays random / scripted opponents
│   ├── run_*_campaign.sh       # each campaign the docs quote, resumable
│   └── plot_metrics.py         # summary.json -> CSV/PNG (needs pandas)
├── src/marl_arena/
│   ├── config.py               # .env -> ArenaConfig (incl. PARADIGM_CYCLE and the docs/10 switches), seed_all()
│   ├── models.py               # snapshots, TeamMetrics.as_summary, MatchResult
│   ├── controllers/            # base.py (features, rays), rl_controller.py (all six arms), scripted.py
│   ├── rl/                     # actions, buffer + GAE, networks, ppo, qmix/vdn, league (past-self pool; league rating machinery)
│   ├── env/                    # pettingzoo_env.py: ParallelEnv with optional PettingZoo and Gymnasium
│   ├── systems/                # match_variant, simulation, vector (batched evaluator), metrics, plotting
│   └── ui/dashboard.py         # in-game overlay text
├── tests/                      # counts in the status table above; incl. tree-parity, collision geometry, the round-robin statistics, the checkpoint-archive pairing and artefact-path portability
├── data/                       # experiment 1: promoted replicate + historical_100k/ + PROVENANCE.json
├── results/
│   ├── study/                  # per_seed_metrics.csv, analysis.json
│   ├── study_jax/  study_v3/   # the JAX re-training and the v3 study (§ 8.14)
│   ├── readout_remedies/       # the same checkpoints re-read with a slot remedy flipped in the evaluation
│   ├── followup/              # corrected comparisons, MAPPO and league evaluations
│   ├── study_v2/  study_3m/    # arena v2 and the 3 M-step budget
│   ├── ablation_*/             # configuration ablations, PyTorch and JAX (§ 8.13)
│   ├── cross_arena*/           # round-robin pools and their per-run records
│   ├── absolute*/  scripted_*/ # strength against random and scripted opponents
│   └── baseline*/              # untrained reference points, committed and symmetric arena
├── exports/metrics/            # derived charts
├── docs/                       # the full documentation set, 12 chapters
└── ctde_arena/                 # experiment 2: same engine, CTDE variants + MLflow
    ├── main.py  Dockerfile  requirements.txt  README.md
    ├── scripts/                # own train_rl.py (adds MLflow); the shared scripts are byte-identical
    ├── src/marl_arena/         # a shim onto the root engine; this tree's .env picks the VD / CAC / Comm arms
    ├── tests/                  # this tree's suite, run against its own .env
    ├── results/baseline/       # experiment 2's untrained reference
    └── data/                   # promoted replicate, historical_100k/, mlflow_export/, PROVENANCE.json
```

## Output files

Both trees ship the same layout; `exp. 1` and `exp. 2` below mean "in each tree's own `data/`".

| Path | Contents | Versioned |
|---|---|---|
| `data/checkpoints/team_N_<paradigm>.npz` | promoted weights loaded by the JAX runtime | yes, both |
| `data/checkpoints/team_N_<paradigm>.pt` | historical PyTorch checkpoints for the same replicate | yes, both |
| `data/metrics/team_match_metrics.csv` | one row per team per recorded match | yes, both |
| `data/metrics/agent_match_metrics.csv` | one row per agent per recorded match | yes, both |
| `data/metrics/trajectory_metrics.csv` | one row per team per simulation step | yes, both |
| `data/metrics/summary.json` | cumulative aggregate behind the tables above | yes, both |
| `data/exports/comparative_dashboard.png` | four-panel cumulative comparison | yes, both |
| `data/PROVENANCE.json` | which replicate was promoted, how it was chosen, and its full run summary incl. the held-out evaluation | yes, both |
| `data/historical_100k/` | the superseded single-seed artefacts behind [§ 8.2](docs/08_results.md#historical-single-seed-runs), incl. its `training_log.json` | yes, both |
| `data/mlflow_export/` | the 48 metric points that reached MLflow | exp. 2 |
| `results/study/` | the 20-replicate study's aggregate CSV, JSON and figure | yes |
| `results/study_jax/`, `results/study_v3/` | the same aggregates for the JAX re-training and the v3 study | yes |
| `data/campaign_replicates/` | the checkpoints of the configuration ablations, v3 and the two single-key arms, with a `MANIFEST.json` of what each was trained as | yes (the checkpoints through Git LFS) |
| `results/baseline/` | the untrained reference points, greedy and uniform | yes |
| `data/runs/` | per-replicate scratch (checkpoints, per-step CSVs, `evaluation/run_summary.json`) | **no** — see [§ 9.8](docs/09_reproducibility.md#the-versioning-asymmetry) |
| `data/demo/` | what `python main.py` records when a demo match ends; never study evidence | **no** — git-ignored |

A replicate produced by `run_experiment.py` writes its training record to `evaluation/run_summary.json`
rather than a `training_log.json`, so the promoted directory carries checkpoints only; the run summary is
copied into `data/PROVENANCE.json`, which is why that file is the authoritative description of what ships.

Schemas and the difference between "recorded" and "cumulative" matches:
[§ Artefact schemas](docs/07_experimental_protocol.md#75-artefact-schemas).

## Docker

```bash
# from the repository root: the image needs the shared engine as well as ctde_arena/
docker build -t ctde-arena -f ctde_arena/Dockerfile .
docker run --rm -v ${PWD}/ctde_arena/data:/repo/ctde_arena/data -v ${PWD}/ctde_arena/mlruns:/repo/ctde_arena/mlruns ctde-arena
```

The image defaults to headless training. Run `docker run --rm ctde-arena python scripts/smoke_training.py`
to train and verify restored actor and critic weights in temporary storage. The published study ran on the host.

## License

MIT — the full text is in [LICENSE](LICENSE). It covers the whole repository: both experiment trees
(`src/marl_arena/` and `ctde_arena/`), the documentation, the versioned checkpoints under `data/`, and every
committed table under `results/`. Third-party dependencies keep their own licences; nothing here is a
re-licensed copy of upstream source, and the arena is original code.

## Contact

Open an issue or a pull request in this repository to discuss the experiments, the audit findings, or
proposed fixes.
