# 11. Code audit

> **Runtime update (2026-10-18).** The audit entries below describe the implementation and measurements
> at the time they were recorded. Training has since moved from PyTorch to JAX, and movement plus swept
> collisions now have a Rust/PyO3 implementation with a Python fallback. PyTorch is no longer in runtime
> requirements; it is used only by legacy checkpoint conversion and historical archive tooling. Earlier
> notes about Torch threading, `torch.load`, and Torch advisories are historical findings. The JAX/Rust
> implementation has passed unit and parity checks; a full replication run is still needed before it can
> support updated scientific results.

Every finding below was produced by reading the current source **and** confirmed by executing code
against it. Each carries a reproduction command so it can be re-checked. Findings are numbered `A-nn`
for reference from other documents.

Severity: **HIGH** affects results or blocks work · **MED** affects correctness or reproducibility under
conditions that can occur · **LOW** dead code, misleading labels, or cosmetic · **INFO** measured, not a
defect · **FIXED** resolved in this repository.

Every finding below was open at some point; the status column is the current state.

| ID | Severity | Finding |
|---|---|---|
| [A-1](#turn-control-defect) | FIXED | `angle_to_target` read the vertical axis; heading control was saturated noise |
| [A-2](#unbounded-transition-retention) | FIXED | `BaseTeamController.transitions` grew without bound; blocked long runs |
| [A-3](#versioning) | FIXED | Root-anchored `.gitignore` excluded experiment 1's results and included experiment 2's |
| [A-4](#silent-warm-start) | FIXED | Training silently resumed from versioned weights while resetting the step counter and optimizer |
| [A-5](#test-suite-never-updates) | FIXED | The "and update" test never reached a PPO update |
| [A-6](#coverage) | MOSTLY FIXED | Coverage raised from 73 % / 14 % to 94 % / 89 %; the collision solver is now geometrically verified |
| [A-7](#terminal-state-crash) | FIXED | `IndexError` when stepping in an already-decided state |
| [A-8](#unseeded-minibatch-shuffle) | FIXED | Minibatch order was unseeded; runs are now byte-reproducible |
| [A-9](#mlflow-cadence) | FIXED | MLflow logged one point per 100 k-step run; a final entry is now always written |
| [A-10](#cumulative-tiebreak) | FIXED | Wins were awarded using run-long cumulative statistics; ties are now draws |
| [A-11](#cross-tree-divergence) | FIXED | The two trees drifted; a parity test pinned which files may differ, and the engine fork has since been removed |
| [A-12](#configuration-claims) | FIXED | Documented training budget contradicted the committed `.env` |
| [A-13](#degenerate-transition-pair) | FIXED | `state_features == next_state_features` always; both were discarded |
| [A-14](#approx-kl-placeholder) | FIXED | `approx_kl` was hard-coded to 0.0 |
| [A-15](#ppostats-discarded) | FIXED | PPO statistics were computed, returned, and dropped |
| [A-16](#dead-configuration) | FIXED | `RESPAWN_ENABLED` had no effect; `np_rng` was unused |
| [A-17](#observation-encoding) | PARTIAL | Positions were unscaled and heading unbounded — both fixed, heading now \((\sin\theta,\cos\theta)\); obstacles remain unobservable by design |
| [A-18](#buffer-tensor-alignment) | FIXED | `to_tensors` could silently misalign global observations |
| [A-19](#plot-filter) | FIXED | `plotting.py` silently dropped rows whose team name did not match a literal prefix |
| [A-20](#dead-classes) | FIXED | `CTDEActorNetwork` / `CTDECriticNetwork` were empty aliases |
| [A-21](#annotation-drift) | FIXED | `ActorNetwork.act` was annotated as a 3-tuple and returned 4 values |
| [A-22](#missing-dependency) | FIXED | `pandas` was required by a script but declared nowhere |
| [A-23](#renderer-timestep) | FIXED | The visual loop stepped with real frame time; it now uses the fixed training step |
| [A-24](#test-isolation) | FIXED | The test suite overwrote the versioned checkpoints |
| [A-25](#unsafe-checkpoint-load) | FIXED | `torch.load(weights_only=False)` on model files |
| [A-26](#gpu-and-thread-scaling) | INFO | CUDA and extra torch threads both make this workload *slower* |
| [A-27](#slot-confounding) | FIXED | A paradigm always occupied the same slot, so a slot effect could not be separated |
| [A-28](#the-training-console-line-never-evaluated) | FIXED | The win-rate console line printed a comprehension as literal text |
| [A-29](#zero-norm-shots-burn-the-cooldown-and-vanish-from-the-metrics) | LOW | A zero-norm aim consumes the shoot cooldown yet counts as neither hit nor miss — 8–18 per replicate |
| [A-30](#greedy-evaluation-of-an-untrained-network-is-not-random-play) | MED | Argmax of random weights is a near-constant policy: untrained "random" arms differ by 18× in firing rate |
| [A-31](#the-pinned-environment-does-not-reproduce-the-recorded-runs) | INFO | Measured: the pinned NumPy changes training outcomes at the first PPO update |
| [A-32](#the-arena-spawn-geometry-is-not-symmetric) | MED | One of the three spawn positions wins ~2x as often as the other two, for every architecture |
| [A-33](#the-study-runner-overrode-the-domain-randomisation-knob) | LOW · FIXED | The runner overwrote `DOMAIN_RANDOMIZATION`, and both training simulations then hard-coded it too |
| [A-34](#the-termination-and-reward-knobs-are-configurable) | INFO · IMPLEMENTED | Reward constants and the clock-awards-win rule are now `CONFIG` fields, defaults unchanged and hash-verified |
| [A-35](#the-study-collector-read-only-one-of-the-two-trees) | MED · FIXED | The study collector globbed one tree, so a two-experiment campaign aggregated as half a campaign |
| [A-36](#a-round-robin-run-summary-named-the-wrong-checkpoints) | MED · FIXED | Every round-robin run summary named the promoted checkpoints rather than the replicate set it played |
| [A-37](#the-measured-environment-carries-a-critical-advisory-that-cannot-be-patched-without-invalidating-it) | INFO · ACCEPTED RISK | OSV: 33 of 34 measured-environment pins are clean, torch is not, and its one CRITICAL is the `weights_only=True` path A-25 relies on |
| [A-38](#the-published-integrity-hashes-were-windows-checkout-hashes) | MED · FIXED | The artefact table hashed the file on disk, so every text row was a CRLF hash no other platform could reproduce |
| [A-39](#the-pooled-round-robin-analysis-dropped-a-replication-column-from-its-match-key) | MED · FIXED | The pooled round-robin keyed matches without `harness_seed`, so pairs met 600 times while the report claimed 3,000 |
| [A-40](#a-script-was-committed-without-the-helper-it-calls) | MED · FIXED | A script was committed in one commit and the helper it calls in the next, leaving a documented command that raises for any reader |
| [A-41](#a-stored-p-value-of-zero-where-the-real-one-was-1e-37) | LOW · FIXED | p-values below 1e-12 were stored as 0.0 by rounding to twelve decimal places; verdicts and tables were computed from the unrounded value |
| [A-42](#a-committed-artefact-recorded-windows-paths) | MED · FIXED | Five artefact families stored `str(Path)`, so a POSIX reader could not re-open what the record pointed at; CI's re-derivation gate died on it while every local gate passed |
| [A-43](#an-arm-was-extended-and-the-versioning-step-silently-versioned-none-of-it) | MED · FIXED | A hard-coded seed list meant the `no_dr` arm's seven new runs were never copied into `data/campaign_replicates/`, and the replay's scratch fallback let the campaign carry on regardless — a pool whose weights would not be in the repository |
| [A-44](#per-agent-policy-dispatch-was-the-training-bottleneck) | MED · FIXED | Each teammate repeated a batch-one PyTorch pass and shared feature work; batching more than doubled measured single-process throughput |
| [A-45](#the-runtime-swap-orphaned-the-committed-checkpoint-archive) | MED · FIXED | The runtime move to JAX left 165 committed `.pt` policies that nothing could load and took Torch out of the dependencies two tools still needed; the archive now has byte-verified `.npz` twins, a gate, and a resolution rule that says what to run |
| [A-46](#eager-device-ops-and-per-minibatch-syncs-were-the-jax-steps-own-overhead) | MED · FIXED | The batched JAX step still paid five eager device dispatches and two syncs per team per step, and the PPO update synced its scalars per minibatch; moving them to the host is value-neutral and worth +30 % measured |
| [A-47](#the-jax-training-update-is-not-bit-deterministic-under-concurrent-load) | LOW · ACCEPTED RISK | Under concurrent load, identical-seed JAX training runs can differ by a few float32 ulps after the first update; solo runs are byte-stable, and no published number depends on concurrent JAX training |
| [A-48](#the-runtime-that-replaced-the-measured-lock-was-never-dependency-audited) | LOW · FIXED | Nothing recorded what OSV knows about the *runtime* requirements — only the measured lock was audited; both trees' runtime locks are now queried, committed and CI-gated, and mlflow 2.17.2's 58 records are assessed against what this repository actually runs; the three advised pins were since upgraded (0 advised pins) |
| [A-49](#jnpasarray-on-host-inputs-was-a-third-of-a-step) | MED · FIXED | `JAXNetwork.forward` and the PPO minibatch converted every host input with `jnp.asarray` before the jitted call -- ~37 % of an evaluation step; passing float32 NumPy straight through is byte-identical and worth ~+45 % Rust / ~+30 % fallback training throughput |
| [A-50](#the-remedies-landed-as-switches-and-the-defaults-are-byte-identical) | INFO · IMPLEMENTED | Every docs/10 remedy a code change can make is now a configuration key with a byte-identical default; the engine fork of A-11 is gone |
| [A-51](#solo-jax-training-runs-are-not-byte-stable-either) | LOW · ACCEPTED RISK | A-47's float32 camps also appear in *solo* runs on this host -- 3 of 7 identical-code probes landed in a second camp -- so a byte-identity verification needs repeated runs, not one |
| [A-52](#a-wider-inference-batch-changes-greedy-outcomes) | INFO · MEASURED | The vectorised evaluator reproduces the one-arena path exactly at N = 1 and changes 28-31 % of greedy matches at N = 4-16, for a 5-24 % throughput gain; it is kept out of every published instrument |
| [A-53](#the-study-launcher-leaked-one-trees-configuration-into-the-other) | HIGH · FIXED | `run_study.py` loaded the root `.env` into its own environment and every child inherited it, so once `PARADIGM_CYCLE` differed between the trees experiment 2 trained experiment 1's arms; 40 runs were discarded and re-trained, and collection now refuses such a run |
| [A-54](#the-random-opponent-had-no-critic-on-the-shared-value-path) | LOW · FIXED | The batched inference chose its value path by arm name, so the RANDOM opponent of the absolute scale -- no critic, not DTE -- crashed it; the path now follows whether a critic exists, identical for the six arms |
| [A-55](#the-campaign-manifest-counted-no-parameters-in-a-converted-archive) | LOW · FIXED | `data/campaign_replicates/MANIFEST.json` recorded `actor_parameters: 0` for every `.npz`, because the count read only Torch's `numel()`; NumPy arrays are now counted by `.size` and the manifest re-derived |
| [A-56](#a-campaign-replay-checked-only-the-width) | MED · FIXED | The replay guard compared one hidden width, so a set trained under other network-shaping keys (v3) could not be replayed correctly and the harness would have run under spawn cycling if a reader exported the training profile; every recorded override is now checked and spawn cycling is refused |
| [A-57](#report_study-crashed-on-missing-training-metrics-in-versioned-evaluations) | LOW · FIXED | Versioned evaluations lack training-time metrics, leaving empty string cells that caused `report_study.read_metrics` to raise `ValueError`; empty fields now parse as `nan` |
| [A-58](#the-league-campaign-trained-nothing-and-its-write-up-said-it-did) | MED · FIXED | `train_league.py` rebuilt every controller from random weights for each block and never loaded or saved a policy, yet § 8.17 reported Elo stratification, a Nash equilibrium and anchor-driven stability; § 8.16 read a 4,000-step, three-seed, unrotated-slot run as a method comparison, and four rows of § 8.17's table disagreed with `leaderboard.json`. The write-up now states what the runs are (a mechanism check and a smoke test); training a league is open item 18, and the real QMIX/VDN comparison (item 19) has since been run |
| [A-59](#qmix-and-vdn-checkpoints-could-be-saved-but-not-loaded) | MED · FIXED | `QMixTeamController.load` restored `epsilon` and the step counter and nothing else, so a loaded QMIX/VDN controller kept fresh random weights; the lifecycle test checked only the two metadata fields |
| [A-60](#the-intermediate-learning-curve-points-measured-untrained-networks) | HIGH · FIXED | The study's intermediate learning-curve points were played at `replicate_seed + 5000`, a different paradigm rotation, found none of the run's checkpoints and measured three untrained networks; the 25/50/75 % curves of the PyTorch study, the 3 M drift table and the conclusions drawn from them are withdrawn. Final evaluations were never affected; the JAX study's curves were re-measured |
| [A-61](#qmix-and-vdn-targets-used-the-current-mask-and-treated-timeouts-as-terminal) | MED · FIXED | `_td_update_step` masked bootstrapped next-state Q-values with the current step's `masks` instead of `next_masks`, and `QMixTeamController.finish_episode` flushed surviving-team match ends with `done=True` instead of bootstrapping; fixed in code with regression tests (the committed item-19 checkpoints predate this fix) |
| [A-62](#pettingzoo-reset-replaced-the-simulations-stdlib-rng-with-a-numpy-generator) | MED · FIXED | `ArenaParallelEnv.reset(seed=...)` overwrote `self.sim.rng` with `np.random.default_rng(seed)` instead of `random.Random(seed)`, crashing `sample_training_variant` under `domain_randomization=True` |
| [A-63](#league-sampling-and-script-defects) | MED · FIXED | `LeagueManager.sample_opponents` crashed when a role sub-pool had fewer than `n_opponents` policies, `checkpoint_policy` copied parent match/win counts without deep-copying `params`, ties for 1st credited wins, and `train_league.py` mismatched controller `team_name` to arena slot (24 zero-norm aim warnings), dropped weights between generations, skipped exploiter training and did not rotate slots; all fixed in code, while a full study-scale league run remains item 18 |

---

## Turn control defect

**A-1 · HIGH · FIXED**

`src/marl_arena/controllers/base.py:23`

```python
def angle_to_target(origin, heading_deg, target):
    offset = target - origin
    target_angle = math.degrees(math.atan2(offset[0], offset[1]))   # offset[1] is Y (vertical)
```

For agents on the ground plane, `offset[1] ≈ 0`, so the returned bearing is
\(\operatorname{atan2}(\Delta x, 0) \in \{-90^\circ, +90^\circ\}\) regardless of the true direction. The
intended term is `offset[2]`, matching `_forward_from_heading` which maps \(\theta \mapsto
(\sin\theta, 0, \cos\theta)\).

Reproduction:

```python
>>> angle_to_target(np.array([0.,1.,0.]), 0.0, np.array([10.,1.,20.]))
90.0                      # true heading-to-target: 26.57
>>> angle_to_target(np.array([0.,1.,0.]), 0.0, np.array([-10.,1.,5.]))
-90.0                     # true heading-to-target: -63.43
```

Effect: `turn = clip(delta/35, -1, 1)` saturated to \(\pm 1\) for any off-axis target, so agents spun
toward a fixed absolute heading instead of toward their waypoint. Shooting was unaffected because
`aim_direction` is computed independently of heading, which is why the agents remained competitive at all.

**Resolution.** Fixed by reading `offset[2]`. Verified against the analytic bearing over a 3×3 grid of
targets — every returned delta now equals the true heading-to-target error. Because the versioned
policies were trained under the broken law, the fix invalidates them: [§ Results](08_results.md) now
reports a re-run of both experiments under the corrected control, and the single-seed numbers are kept
only as the historical record.

## Unbounded transition retention

**A-2 · HIGH · FIXED**

`BaseTeamController.update` called `super().update(transitions)`, which did
`self.transitions.extend(transitions)` and was never cleared — not at `finish_episode`, not at
`reset_match`. Only `buffer` and `pending_steps` were.

```
before:  3,000 env steps -> 11,731 TransitionRecords retained, 13.59 MB heap growth
                         -> 4.53 KB per env step
                         -> ~453 MB at 100k steps, ~13.6 GB at 3M steps
after:   20,000 env steps -> 0.33 MB growth -> 16.3 B per env step
                         -> ~0.05 GB at 3M steps
```

**Resolution.** Nothing ever read the list, so the accumulation was deleted rather than periodically
cleared, and `update()` became an abstract hook like `decide()`. The same reasoning removed the three
`TransitionRecord` fields that were built every step and never consumed — see
[A-13](#degenerate-transition-pair) — which also cut two `build_local_features` calls per agent per step.

This is the change that made the replicated study possible: at 4.53 KB/step, a 3 M-step run would have
needed ~13.6 GB of RAM per process, so ten concurrent replicates were impossible.

## Versioning

**A-3 · HIGH · FIXED**

`.gitignore` patterns containing a `/` are anchored at the repository root:

```
data/exports/*.png        data/metrics/*.csv      data/metrics/*.json
data/checkpoints/*.pt     data/checkpoints/training_log.json
```

Consequence: experiment 1's `data/` is entirely excluded while `ctde_arena/data/` is not, and was
committed. The project's primary documented results table for experiment 1 is generated from a file that
does not exist in the repository. See
[§ The versioning asymmetry](09_reproducibility.md#the-versioning-asymmetry).

Related: `mlruns/` is ignored, so the MLflow store — the tracking system experiment 2's README describes
— is absent from the repository. Only the 48-row export added on 2026-09-27 survives in Git.

**Resolution.** The rules now use `**/data/...` where they need to reach both trees, and experiment
artefacts are versioned by design. What stays excluded is only what is not evidence: the `mlruns/` file
store, and `**/data/metrics/*.legacy*.csv` — orphaned copies left by schema rotations, one of which is
29.9 MB of pre-rename history. Experiment 1's five artefacts were committed after regenerating its
dashboard, which had also been missed by the localisation pass because it was untracked.

## Silent warm start

**A-4 · FIXED**

`RLTeamController.__init__` ends with `self._load_if_exists()`, which loads
`data/checkpoints/<slug>_<paradigm>.npz` whenever the file is present. So `python scripts/train_rl.py`
does **not** start from scratch on a machine that has the versioned checkpoints: it continues from the
100 k-step policies while resetting `total_env_steps` to 0 and creating a fresh Adam optimizer with
fresh moments.

`train_rl.py` now has `--from-scratch`, which disables the warm start; without it the old behaviour
remains, and the README warns that a bare `python scripts/train_rl.py` resumes from the versioned weights.

**Mitigation.** `ARENA_DATA_DIR` now re-roots the whole data tree — metrics, exports and checkpoints —
so pointing it at a fresh directory guarantees a run from random initialisation.
`scripts/run_experiment.py` does exactly that, which is what makes the replicates in
[§ Results](08_results.md) genuine fresh runs rather than continuations of the shipped policies.

## Test suite never updates

**A-5 · MED · FIXED**

`tests/test_rl_training.py::test_rl_controllers_collect_rollouts_and_update` set
`MATCH_DURATION_SECONDS=5` and looped for 30 env steps at `dt = 0.1`. Termination by duration needs 50
steps; termination by wipeout needs someone to die.

```
test loop: steps taken=30, match terminated within 30 steps? False
```

`finish_match()` was therefore never called, `finish_rl_episode` never ran, and no PPO gradient step was
ever taken. The test validated rollout *collection* and checkpoint *writing* only. Its name overstated
what it proved, and the coverage figures below are the consequence.

**Resolution.** `test_match_termination_triggers_a_real_ppo_update` now loops until two matches have
ended and asserts that every team's actor and critic tensors changed after `finish_match()`, and that the
buffer was cleared. The original test survives as `test_rl_controllers_collect_rollouts_and_save`, with
its buffer assertion made against the peak observed size rather than the end state (a match can legitimately
terminate and flush within 30 steps, which made the naive assertion flaky).

## Coverage

**A-6 · MOSTLY FIXED**

Measured with `coverage run --source=src/marl_arena -m pytest`, before and after the tests added on
2026-09-27 and 2026-09-28:

| Module | Exp. 1 before | Exp. 1 after | Exp. 2 before | Exp. 2 after |
|---|---:|---:|---:|---:|
| `rl/ppo.py` | **26 %** | **97 %** | **16 %** | 62 % |
| `rl/buffer.py` | 49 % | **100 %** | 47 % | **100 %** |
| `rl/networks.py` | 84 % | **100 %** | 64 % | 85 % |
| `systems/simulation.py` | 87 % | 92 % | **0 %** | 92 % |
| `systems/metrics.py` | **0 %** | 87 % | **0 %** | 87 % |
| `systems/plotting.py` | **0 %** | 87 % | **0 %** | 87 % |
| `controllers/rl_controller.py` | 73 % | 93 % | **0 %** | 86 % |
| `controllers/base.py` | 91 % | 89 % | 91 % | 89 % |
| **total** | **73 %** | **93 %** | **14 %** | **87–88 %** |

Test count went from 9 to 106 (59 and 47) at the time of that measurement, and to **201 (125 and 76)** with
the suites added since — the collision, config, dashboard, render, round-robin-statistics, campaign-manifest,
collection and readout-protocol tests. The
totals have moved with them: experiment 1 is now **94 %** (1,548 statements, 91 missing) and experiment 2 **89 %**
(1,660, 187 missing). Earlier revisions of those figures were ranges, because the same suite gave the same
measurement two or three statements apart on different days; three consecutive runs of each current suite
agreed exactly, so the point estimates above are what those runs measured and
[§ 9.4](09_reproducibility.md#94-test-results) keeps the history. The
additions that mattered:

* `test_control_law.py` pins the A-1 fix, including a closed-loop check that repeated application of the
  commanded turn actually converges on the target bearing.
* The training tests now terminate real matches and assert that every team's actor and critic parameters
  **move** after `finish_match()` — the first assertion in the repository that training trains. This is
  what took `ppo.py` from 26 % to 97 %.
* `test_metrics_store.py` covers CSV append, the summary denominators, schema rotation and the A-19
  prefix filter — the code that produces every number in this documentation set.
* A greedy-evaluation test drives `decide()` with training off, which is the branch the held-out study
  runs entirely through and which nothing had ever executed.
* `test_collision.py` (14 cases) checks the swept segment-vs-AABB solver against **hand-computed** entry
  parameters and hit positions, and drives `_advance_projectiles` with a step long enough to jump a barrier
  outright — asserting both that the hit registers and that its position lands on the inflated box face.

**Residual gaps.** `ui/dashboard.py` is not one of them any more: `tests/test_dashboard.py` and
`tests/test_render.py` now put it at **100 %** in both trees, and the other per-file figures have moved with
the suites — `systems/simulation.py` 92 % → 94 % in both trees, `rl/ppo.py` 97 % → 99 % in experiment 1 and
62 % → 64 % in experiment 2. Experiment 2's `ppo.py` is capped for a structural reason worth naming:
`update_actor_critic` and `update_cte` are the DTE and CTE paths, and experiment 2 configures none of its
three teams as DTE or CTE, so **78 statements in that file are unreachable in that tree**. They are not bugs,
they are the cost of forking the engine
([§ Cross-tree divergence](#cross-tree-divergence)) — but they mean experiment 2's headline coverage
number understates how much of its own live code is tested.

**Coverage is not correctness, and the collision suite proves the point.** Adding 14 geometry tests moved
`systems/simulation.py` from 92 % to 92 %: the solver's lines were already *executed* by the match-running
tests. What changed is that those lines are now *asserted* — before, a solver that hit nothing would have
passed the suite at the same percentage. The remaining unverified surface is of that kind, not of the
uncovered-line kind: no test checks that a metric is right against an independent computation, only that it
is computed at all.

## Terminal-state crash

**A-7 · FIXED (was latent)**

`BaseTeamController.candidate_targets` returns a **one-element** list when no enemy is alive, while
`parse_action` can emit `target_index ∈ {0,1,2,3}`:

```
candidate_targets length when every enemy is dead: 1 (action space indexes 0..3)
```

Calling `step()` in an already-decided state therefore raises:

```
match decided; alive counts: {'Team 1': 0, 'Team 2': 2, 'Team 3': 0}
extra step in terminal state -> IndexError: list index out of range
  File "src/marl_arena/rl/actions.py", line 39, in action_to_decision
    target = targets[parsed.target_index]
```

Both shipped callers guard against it (`train_rl.py` breaks immediately; `main.py` checks
`if not self.finished`), so it does not fire in normal operation — but it will fire for any new caller,
any evaluation harness that steps past termination, or any test that forgets `reset_match()`. It fired
during the preparation of this documentation.

Fix: pad `candidate_targets` to a constant length, or clamp the index in `action_to_decision`.

## Unseeded minibatch shuffle

**A-8 · FIXED**

All three update paths call `np.random.shuffle(indices)` against NumPy's global RNG. Nothing in the
library calls `np.random.seed`, `torch.manual_seed`, or sets deterministic algorithms. `ArenaSimulation`
creates `self.np_rng = np.random.default_rng(seed)` and then never uses it (see A-16).

Consequence: identical seeds give different minibatch orders, different gradient trajectories, and
different final policies. This is the concrete reason
[§ Reproducibility](09_reproducibility.md#96-what-is-and-is-not-reproducible) states that re-runs are
only statistically similar.

**Mitigation.** `scripts/run_experiment.py::seed_everything` seeds `random`, NumPy's global RNG and
Torch before the simulation is constructed, so the replicates behind
[§ Results](08_results.md) are reproducible end to end. The library default is unchanged: `train_rl.py`
still produces non-reproducible runs, because making the library seed global state as a side effect of
import would be worse than leaving it explicit at the entry point.

## MLflow cadence

**A-9 · MED · FIXED**

`ctde_arena/scripts/train_rl.py` logs metrics only inside the `RL_LOG_EVERY_STEPS` branch, which is
evaluated at a match boundary. With `RL_LOG_EVERY_STEPS=50000` and a 100,000-step budget the branch
fires once — at step 50,793 — and the `while` loop exits before a second boundary is reached.

```
run c762d435: 1 logged point, at env step 50,793
run 457ce1e8: 3 logged points (1,217 / 2,526 / 3,958), rl_log_every_steps was 1,000
```

The same single-fire pattern affected `training_log.json` in both experiments, which contains exactly one
entry each. The final policy's metrics never reached either sink.

**Resolution.** Both training scripts now write one unconditional final entry after the loop exits,
carrying the end-of-run summary and the PPO statistics, and `train_rl.py` accepts `--steps`/`--seed` so the
cadence can be matched to the budget. The study records its own held-out curve independently of MLflow.

## Cumulative tiebreak

**A-10 · MED · FIXED**

```python
sorted(team_alive.items(), key=lambda kv: (kv[1], cumulative_metrics[kv[0]].eliminations), reverse=True)
```

The second key is a **run-long** total, so among teams with equal survivors the historically stronger one
is awarded the win. Over 60 random-initialisation matches, 10 ended by duration exhaustion — in those,
the tiebreak may have decided the winner. Its effect on the reported win rates is unmeasured.

## Cross-tree divergence

**A-11 · MED · FIXED**

`ctde_arena/` is a fork of the root engine, not an import. Twelve files are byte-identical; seven have
diverged. Beyond the intended paradigm differences:

| File | Unintended divergence |
|---|---|
| `systems/match_variant.py` | root uses `zip(..., strict=True)`, `ctde_arena` dropped the `strict` argument — a silent truncation guard removed |
| `systems/simulation.py` | identical except the three status-text lines |
| `rl/ppo.py` | `@staticmethod` followed by a stray blank line in `ctde_arena` (valid but accidental) |
| `controllers/rl_controller.py` | `ctde_arena` retains a fallback branch that no configured paradigm reaches |
| `scripts/train_rl.py` | root prints save messages that the MLflow version dropped |

Any fix applied to the shared physics or metrics code must be applied twice, and there is no test that
would notice a drift. The defect in A-1 lives in `controllers/base.py`, which is byte-identical in both
trees — so it is present in both.

**Resolved by removing the fork (2026-10-31).** The parity test had reduced the divergence to one line --
`PARADIGM_CYCLE` in `match_variant.py` -- so that line became a `.env` key and the second copy of the engine
was deleted. `ctde_arena/src/marl_arena/__init__.py` is now a shim that points the package's import path at
the root `src/marl_arena` and names `ctde_arena/` as the project directory, so experiment 2 still reads its
own `.env`, `data/` and `requirements.txt` and every script and test there imports exactly as before. The
second Rust crate went with it. `tests/test_tree_parity.py` now asserts that the shim is all
`ctde_arena/src` holds and that importing through either tree loads the root engine with that tree's
paradigm cycle; the per-tree entry points and tests it still pins byte-identical are tooling, not engine.
The seeded probe of A-50 reproduced the pre-change checkpoints in both trees.

## Configuration claims

**A-12 · MED · FIXED**

The prior documentation stated the standard training budget was 3,000,000 steps. The committed `.env`
said otherwise when this entry was written, and `CONFIG` read it:

```
$ grep TOTAL_STEPS .env          # as of the audit, 2026-09-27
RL_TRAIN_TOTAL_STEPS=100000
CONFIG.rl_train_total_steps = 100,000
```

The 3,000,000 figure is the *code default* used only when the environment variable is absent — i.e. in a
checkout with no `.env`. Both numbers were real; the documentation attributed the wrong one to the shipped
artefacts. Corrected in [§ 6.7](06_optimisation_procedure.md#67-hyperparameters-as-trained).

**Current value.** Commit `601b9ee` (2026-09-28) set both committed `.env` files to
`RL_TRAIN_TOTAL_STEPS=1000000`, which is what they say today; the 100,000 above is the value the historical
single-seed runs of [§ 8.2](08_results.md#historical-single-seed-runs) were trained under, and the study and
every campaign since pass `--steps` explicitly, so neither file value is the budget of a published number.
This paragraph was added because the entry above kept being read as a description of the current file.

Also: `ctde_arena/.env` and `ctde_arena/.env.example` are byte-identical, as are the root pair, so
committing `.env` leaks nothing today — but the pattern means a future secret added to `.env` would be
committed by default.

## Degenerate transition pair

**A-13 · LOW · FIXED**

`ArenaSimulation.step` built each `TransitionRecord` with
`state_features=controller.build_local_features(agent.snapshot(), post_snapshots)` and
`next_state_features=` the identical expression. Measured over 1,593 transitions: **100.0 % identical**.

The fields were then discarded — `RLTeamController.update` read only `reward` and `done`, and the
observation actually trained on was captured pre-step in `_record_step`. So the learning signal was
correct and this was wasted computation plus a memory cost, not a training corruption.

**Resolution.** `TransitionRecord` is now `{agent_id, team_name, reward, done}` — the four fields
anything reads. Removing the other three deleted two `build_local_features` calls and one
`np.array` allocation per agent per step, which is part of why a step is cheap enough to replicate.

## Approx KL placeholder

**A-14 · LOW · FIXED**

`ppo.py` returned `approx_kl=0.0` unconditionally. The field existed, was populated, and was meaningless.
Combined with A-15 there was no KL signal anywhere in the system, so the 4 PPO epochs ran with no guard
against policy collapse.

**Resolution.** `_optimize` now takes the KL computed as `mean(old_log_prob - log_prob)` from the same
minibatch, and it is written to the training log. Measured over a 3k-step smoke run: max |KL| 0.0099.
Note this makes the KL *observable*, not *enforced* — there is still no early stop when it grows.

## PPOStats discarded

**A-15 · LOW · FIXED**

`finish_episode` returned `PPOStats`; `finish_rl_episode` collected them into a dict; and
`ArenaSimulation.finish_match` called it as a statement, dropping the result. No caller in either tree
read it.

**Resolution.** `finish_match` stores them on `simulation.last_ppo_stats`, and both training scripts write
policy loss, value loss, entropy and approx KL per team into `training_log.json`. Still not persisted:
a per-update history in MLflow for experiment 1, which has no MLflow integration.

## Dead configuration

**A-16 · LOW · FIXED**

* `RESPAWN_ENABLED` → `ArenaConfig.respawn_enabled` is read and never consulted. `SimAgent.respawn_timer`
  is declared and never touched. The root README states the flag has no effect; agents that die
  stay dead.
* `ArenaSimulation.np_rng` is constructed and never used.
* `JUMP_SPEED` / `GRAVITY` are live, but jump is unreachable from the action space
  ([§ 4.3](04_mdp_formalisation.md#43-action-space)), so vertical dynamics are effectively decorative.

## Observation encoding

**A-17 · LOW · FIXED**

Three properties documented in [§ 4.1](04_mdp_formalisation.md#41-local-observation-o_i): heading divided
by 180 yields \([0,2)\) rather than \([-1,1]\) and is discontinuous at the wrap; positions are raw metres
so the input distribution shifts with arena size; and no component encodes obstacles, so cover is
invisible to the policy.

## Buffer tensor alignment

**A-18 · FIXED (was latent)**

`RolloutBuffer.to_tensors` builds the global-observation tensor with a filter:

```python
np.stack([step.global_obs for step in self.steps if step.global_obs is not None])
```

If any row had `global_obs is None` while others did not, the resulting tensor would be shorter than
`local_obs` and the subsequent `tensors["global_obs"][batch_indices]` would misalign or raise. Today the
filter is vacuous — a controller either always records global observations or never does — so the bug
cannot fire. It becomes live the moment a mixed-observability team is introduced.

## Plot filter

**A-19 · LOW · FIXED**

`plotting.py:31` drops every CSV row whose `team_name` does not start with the literal `"Team "`:

```python
if not team_name.startswith("Team "):
    continue
```

Before the localisation rename this literal was `"Equipe "`, so the dashboard silently produced an empty
chart for any team renamed. There is no warning when rows are discarded. Renaming teams again — or
loading data from an older clone — will silently yield a blank dashboard.

## Dead classes

**A-20 · LOW · FIXED**

`CTDEActorNetwork(ActorNetwork): pass` and `CTDECriticNetwork(CentralizedCriticNetwork): pass` in both
trees. Never referenced.

## Annotation drift

**A-21 · LOW · FIXED**

`ActorNetwork.act` is annotated `-> tuple[Tensor, Tensor, Tensor]` and returns four values. Every call
site unpacks four. The annotation is wrong, not the behaviour.

## Missing dependency

**A-22 · LOW · FIXED**

`scripts/plot_metrics.py` imports `pandas`; neither `requirements.txt` declares it. The script catches
the `ImportError` and prints an install hint, so the failure is visible.

## Renderer timestep

**A-23 · LOW · FIXED**

`main.py` calls `simulation.step(time.dt)` with the real frame delta while training uses the fixed
`SIM_STEP_DT = 0.1`. The same policies therefore see different dynamics on screen than during training,
and the projectile-lifetime arithmetic of
[§ 3.4.2](03_arena_system_model.md#342-projectile-lifetime) changes with frame rate.

## Test isolation

**A-24 · FIXED (2026-09-27)**

`test_rl_controllers_collect_rollouts_and_update` previously called `save_rl_checkpoints(...)`, which
writes to `CONFIG.rl_checkpoint_dir`. Running the test suite therefore overwrote the trained policies in
`data/checkpoints/` with a 30-step untrained snapshot. Fixed by saving into pytest's `tmp_path`.

**Note on damage.** During preparation of this documentation the suite was run before the fix, and it
overwrote the local, never-versioned experiment 1 checkpoints (`equipe_*_{cte,dte,ctde}.pt`, since
renamed in the working tree to `team_*`). Those files were excluded from Git by A-3, so they existed
only on the original machine and were not recoverable from the repository. Experiment 1's *metrics*
survived intact — `data/metrics/summary.json` is untouched by the test path, and every table in
[§ Results](08_results.md) still reproduces from it exactly.

## Unsafe checkpoint load

**A-25 · FIXED (2026-09-27)**

`load_checkpoint` used `torch.load(..., weights_only=False)`, which executes arbitrary pickled objects
found in a `.pt` file. The versioned payloads contain only strings and tensor state dicts, so
`weights_only=True` was verified compatible before the change:

```
weights_only=True OK -> keys=['paradigm', 'actor', 'critic'] types=['OrderedDict', 'str']
```

Applied to both trees.

**Qualification added 2026-10-16.** The mitigation is itself version-dependent: the measured environment pins
`torch==2.5.1+cu121`, and `GHSA-53q9-r3pm-6pq6` / `CVE-2025-32434` (CRITICAL, fixed in 2.6.0) is
"`torch.load` with `weights_only=True` leads to remote code execution". The flag is still the right change and
every load site in both trees uses it; on this torch it is a mitigation with a known hole, which is why the
repository also publishes SHA-256 for every checkpoint it loads. See
[§ 9.10](09_reproducibility.md#dependency-audit) for the audit, the accepted-risk reasoning and what would
change it.

## GPU and thread scaling

**A-26 · INFO · historical scalar-policy measurement**

The obvious intuitions — "use the GPU", "give torch more threads" — were both wrong for the scalar
workload, and the numbers are worth keeping as the original baseline.

Same 2,500-step training workload, RTX 4070 Laptop GPU, 32-core host:

| Configuration | Steps/s |
|---|---:|
| CPU, 1 torch thread | **368** |
| CPU, 2 threads | 261 |
| CPU, 4 threads | 259 |
| CUDA, batch-1 forwards | 149.6 |

CPU with a single thread is fastest, and the GPU is **less than half** the speed of one CPU core. The
reason is visible in the profile: a step is nine independent forward passes of a batch of **one** 8-element
vector through a 35,465-parameter MLP. Of 28.6 s profiled for 4,000 steps, 18.6 s (65 %) is inside
`RLTeamController.decide`, and the torch kernels themselves are only ~2.3 s — the rest is Python and
dispatch overhead across 152,658 `Linear` calls. There is no arithmetic here to accelerate; kernel launch
cost dominates, and extra intra-op threads add contention without adding usable parallelism.

These timings describe the pre-batching controller path. The current inference path and its paired benchmark
are recorded in [A-44](#per-agent-policy-dispatch-was-the-training-bottleneck).

Consequences for how to scale this project:

* **Do not move to GPU without also vectorising the environment.** A GPU only pays off when the batch
  dimension becomes large, which means running thousands of arena instances simultaneously — a rewrite of
  a 779-line imperative simulator built on Python lists of dataclasses, dynamic projectile sets and
  rejection sampling. The bottleneck is not FLOPs, so that rewrite buys throughput only if it also
  removes the per-agent Python, which is most of the code.
* **Do scale across processes — but measure it, because the machine decides the answer.** Runs are
  independent and each wants exactly one core, and that is what `scripts/run_study.py` does. The scaling
  is far from linear on this laptop: 20 concurrent replicates measured ~1,030 steps/s in aggregate, i.e.
  ~51 steps/s each against 368 steps/s solo — under 3× the throughput of a single process from 20 times
  the cores. So the win is real but sublinear, and the honest way to plan a study is to measure the
  aggregate rate before committing to a seed count.
* `torch.set_num_threads(1)` is set in both direct training scripts and the replicate runner; without it
  each process defaults to multi-threaded intra-op kernels and these batch-one operations slow down.

## Slot confounding

**A-27 · MED · FIXED**

Team identity was fixed to a spawn corner \((-m,1,-m)\), \((+m,1,-m)\), \((0,1,+m)\), a controller seed
offset of 11 / 23 / 37, and a position in the network-construction order. With one paradigm per slot and
one seed, a persistent slot effect is indistinguishable from an architecture effect and adding seeds does
not reveal it, because every seed reproduces the same mapping.

**Resolution.** `team_meta(rotation)` shifts the paradigm cycle by `rotation`, which defaults to
`seed % 3`, and `ArenaSimulation`, the spawn sampler and `build_controllers` all read it from the same
place. A test asserts that controllers, spawns and the metrics table agree on the mapping for every seed,
and that the rotations cover every paradigm-in-every-slot combination.

## The training console line never evaluated

**A-28 · LOW · FIXED**

`scripts/train_rl.py` printed:

```python
f"win_rates={{k: round(v['win_rate'], 3) for k, v in summary.items()}}"
```

The doubled braces make that a literal `{k: round(...)}` in the rendered string rather than a dict
comprehension, so the training console never actually showed win rates. Found while rewriting the script
for A-4/A-15; the line now renders real values.

## Zero-norm shots burn the cooldown and vanish from the metrics

**A-29 · LOW · DOCUMENTED, NOT FIXED**

`action_to_decision` can produce an `aim_direction` of zero norm — the clearest route is the A-7 fallback,
where `candidate_targets` returns the agent's own position four times when there is no enemy, so the
target offset is exactly zero. `_spawn_projectile` then normalises, gets a zero vector, warns and returns
`None`:

```python
agent.last_shot_at = self.match_time                    # cooldown consumed
self._spawn_projectile(agent, decision.aim_direction)   # no projectile created
```

A shot that never exists still costs the cooldown, but because hits and misses are attributed by the
projectile, it is counted as neither — so `shots_per_match` and `shot_accuracy` both silently ignore it.
The behaviour itself is defensible (burning the cooldown punishes an illegal aim); the metric hole is the
defect.

**Measured**, by counting the warning in every log the study produced: 8–18 occurrences per 500,000-step
replicate, against tens of thousands of registered shots. It changes no reported number at the third
decimal place, which is why it is documented rather than fixed — patching it means deciding whether a
dropped shot is a miss, and that choice would move `shot_accuracy` for reasons unrelated to policy quality.

The related maintainability trap is that the collision helpers do not share a return order:
`_segment_intersects_aabb` yields `(flag, t, position)` while `_first_obstacle_collision`,
`_first_agent_collision` and `_arena_boundary_collision` yield `(target, position, t)`. Both orders are now
pinned by `tests/test_collision.py::test_the_helpers_do_not_share_a_return_order`.

## Greedy evaluation of an untrained network is not random play

**A-30 · MED · PROTOCOL, DOCUMENTED**

`set_rl_training(sim.controllers, False)` makes `decide()` take `torch.argmax` of the actor's logits — the
right thing for measuring a trained policy and the wrong thing for measuring an untrained one. A random
network's argmax is a nearly-constant function of its initial weights, so an "untrained greedy" agent tends
to replay one action for the whole match rather than sample across the eight. `scripts/random_baseline.py`
measured what that means, 300 headless fixed-variant matches:

```
300 headless matches (greedy-policy init, no checkpoints): {'wipeout': 107, 'timeout': 129, 'draw': 64}
  wipeout 35.7%  timeout 43.0%  draw 21.3%
  duration min=4.3s median=90.1s max=90.1s mean=63.0s
  CTDE  win 0.750  elim/match 3.13  survival 60.4s  shots/match 82.1  accuracy 0.038
  CTE   win 0.013  elim/match 0.07  survival 40.7s  shots/match  4.6  accuracy 0.015
  DTE   win 0.023  elim/match 0.23  survival 48.8s  shots/match  6.8  accuracy 0.034
```

Two consequences for how the study may be read:

1. **The paradigm label predicts firing rate before any learning happens** — 82.1 shots per match for CTDE
   against 4.6 for CTE, an 18× spread that exists purely because the three architectures start from
   different random weight draws and argmax commits to whichever action that draw favours. Experiment 2
   shows the same effect with the sign reversed (88.2 for CAC against 397.9 for Comm, accuracy 0.1–0.2 %).
   Any comparison of these arms' *engagement* is therefore partly a comparison of their initialisations. The
   normalisation of [§ 8.1](08_results.md#firing-rate) does not rescue it: dividing by the team's alive life
   (the same artefact's own survival column) still gives 0.038 / 0.046 / 0.453 shots per alive-second for CTE /
   DTE / CTDE and 1.433 / 0.462 / 1.562 for experiment 2's three arms — CAC is the 0.462, Comm the 1.562 — so
   the spread is initialisation, not survival.
2. **A "random baseline" win rate is not 1/3.** Untrained greedy CTDE wins 75 % of matches, against 32.6 %
   for the same arm in the trained study. Read naively that says training cost CTDE 42 points. It does not —
   the two are measured in different regimes (fixed variant vs. rotated slots, one weight draw vs. ten, and
   21 % of baseline matches ending in a three-way draw) — but it does mean the study has no clean floor to
   subtract, and the `--policy uniform` mode of the same script is the version that supplies one.

**Reproduction** — in either tree:

```
python scripts/random_baseline.py --matches 300 --policy greedy
python scripts/random_baseline.py --matches 300 --policy uniform
```

The baseline is therefore reported in [§ 8.9](08_results.md#random-baseline) in both modes, and the honest
summary is that win rate in this arena cannot be interpreted against a chance level of 1/3.

## The pinned environment does not reproduce the recorded runs

**A-31 · INFO · MEASURED, PARTLY FIXED**

`requirements.txt` pins `numpy==2.2.6`, but every number in this documentation set was produced under
NumPy 1.26.4. That gap was measured in a second environment differing only in NumPy:

| Check | Outcome |
|---|---|
| Both test suites, the 106 tests as they stood at that measurement | pass under both versions |
| The 14 hand-computed collision cases | identical to 1e-12 |
| Domain-randomisation parameters of a match | identical, all digits |
| `train_rl.py --seed 42 --steps 4000`, first PPO update | losses differ at 1e-6 – 1e-8 |
| Same run, saved checkpoints | **every file differs, in every byte** |

The randomisation streams matching exactly rules out an RNG-stream change, so the divergence is
floating-point accumulation in the optimiser. The arena is version-stable; the *training* is not.

**Why this is not a footnote.** A one-in-a-million perturbation at the first update is enough to produce a
different replicate, and the study's between-seed SD is 0.12–0.22 with a ranking that one replicate out of
thirty can reverse ([§ 8.1](08_results.md#leave-one-out)). So this is not a reproducibility chore but
independent corroboration of the central negative result, reached from outside the statistics entirely.
It also means anyone re-running the study from `requirements.txt` is generating new replicates, not
reproducing these.

**Partly fixed.** `requirements-measured.lock.txt` now pins the 34 packages the measurements actually ran
on, in an isolated environment verified to reproduce the seeded training hashes bit-for-bit. Two things it
cannot do. It gives versions, not digests — and the torch entry is a local-version wheel from PyTorch's own
index, so `--require-hashes` is out of reach from this file alone. And pinning the environment makes the
recorded numbers *reproducible* without making them *robust*, which is the actual finding. Reproduction
command and the fuller table in [§ 9.1](09_reproducibility.md#verification-environment-actually-used).

## The arena spawn geometry is not symmetric

**A-32 · MED · MEASURED, NOT FIXED**

`_default_team_spawns` places the three teams at two far corners and the middle of the near edge:

```python
margin = config.arena_size * 0.32
centers = (
    np.array([-margin, 1.0, -margin], dtype=float),
    np.array([ margin, 1.0, -margin], dtype=float),
    np.array([0.0, 1.0,  margin], dtype=float),
)
```

That is three positions related by no symmetry of the obstacle field, which is itself laid out by
`_default_obstacle_specs` without three-fold structure. The third position is therefore not equivalent to
the first two, and the cross-experiment round-robin
([§ 8.10](08_results.md#cross-arena)) measured how much that matters. Pooling all six architectures over
**90,000 team-matches per slot**, every architecture spending exactly one third of its matches in each:

| Slot | Pooled win rate |
|---|---:|
| Team 1 | 0.224 |
| Team 2 | 0.257 |
| **Team 3** | **0.488** |

All six architectures do best in Team 3 regardless of their information-flow design, and within an
architecture the gap between its best and worst slot is 0.20–0.30 -- larger than every architecture
difference the repository has ever measured. Four earlier versions of this table carried smaller pools of the
same quantity (600 team-matches per slot: 0.242 / 0.223 / 0.490; 3,000: 0.239 / 0.228 / 0.495; 9,000: 0.216 /
0.276 / 0.467; 18,000: 0.217 / 0.259 / 0.492), which is the caution against quoting a slot estimate from one
run: the direction never
changed, the magnitude moved by about 0.03, and the current figure is the one with the sample behind it.

**Consequences.** First, the arena is not a fair three-way test bed, so any single-replicate win rate
carries a slot term of this size. Second, `paradigm_rotation` (A-27) balances the term in expectation but
does not remove it: it converts a bias into variance, which is a plausible contributor to the 0.12-0.22
between-seed spread that makes the study's ranking unresolvable. Third, it means a harness bug and an
arena property look identical from the inside -- this was discovered while chasing what appeared to be a
broken evaluator.

**Not fixed.** Rotating the spawn assignment across seeds was the fix for the confound; fixing the geometry
means either a three-fold-symmetric obstacle layout or a different spawn arrangement, which changes the
arena every committed number was measured in. That is a design decision for the next measurement campaign,
not a patch to apply on top of the current evidence.

**Reproduction:** the fifty-run loop of [§ 9.3](09_reproducibility.md#93-commands) writes the ten block
directories that `scripts/combine_cross_arena.py` pools into `results/cross_arena/blocks10.csv`;
`python scripts/report_cross_arena.py --in results/cross_arena/blocks10.csv` prints the per-slot table over all
90,000 team-matches per slot. (`blocks.csv` and `blocks6.csv` are the same loop over the first three and six
blocks, and are where the 600-, 3,000-, 9,000- and 18,000-per-slot rows above came from.)


## The study runner overrode the domain-randomisation knob

**A-33 · LOW · FIXED**

`scripts/run_experiment.py` — the entry point `run_study.py` fans replicates out through — set
`os.environ["DOMAIN_RANDOMIZATION"] = "true"` unconditionally. An ablation that exported
`DOMAIN_RANDOMIZATION=false` had its value overwritten before `CONFIG` was even imported, so the arm would
have trained the control again and the difference between the two would have been reported as an effect.

That was the first half of the defect, and fixing it exposed the second: both training entry points then
passed `domain_randomization=True` **literally** to `ArenaSimulation`, which overrides the config value
because the constructor treats an explicit argument as the higher-precedence source. So even with the
environment respected, the knob was still dead at the point of use. The two hard-codings lived in
`run_experiment.py:122` and `train_rl.py:38`, in both trees.

**Fixed** by `os.environ.setdefault(...)` in the runner, dropping the explicit argument from the two
training simulations (the held-out evaluation and the window keep theirs: those are protocol, not
configuration), and recording `"domain_randomization"` in `evaluation/run_summary.json` so every future arm
states which arena it actually trained in.

**Verification, both arms, 600 steps each:** with `DOMAIN_RANDOMIZATION=false` exported, the summary reports
`false`; with nothing exported it reports `true`, so every committed number still describes the arena it was
measured in. Three tests pin the shape rather than the instance: the simulation defers to `CONFIG` when the
argument is omitted, neither training runner may pass `domain_randomization=True` (a source-level guard,
because the failure is invisible at runtime), and the runner must use `setdefault`.

**Why it survived.** Nothing in the repository ever asked for `DOMAIN_RANDOMIZATION=false` until the
ablation campaign was queued, and the knob's own documentation ([§ 9.3](09_reproducibility.md#93-commands))
was written from the code that ignored it. This is A-16's class of defect recurring in a file that had
already been audited once, one layer above where the audit looked: A-16 checked that keys were *read*, not
that the reader's value could still *reach* the engine.


## The termination and reward knobs are configurable

**A-34 · INFO · IMPLEMENTED**

Chapter 8's two-regime analysis said the binding problem is the reward and termination design, not the step
count — and at that point neither was reachable without editing source. Five reward constants and the
clock-awards-win rule are now `CONFIG` fields with environment overrides
(`REWARD_ALIVE_BONUS`, `REWARD_ALIVE_DECAY_HALF_LIFE_S`, `REWARD_KILL`, `REWARD_DEATH`, `REWARD_HIT`,
`TERMINATION_CAP_AWARDS_WIN`); the decay half-life and the draw-on-cap rule are new behaviour, the rest
replace literals.

**Why this is recorded as information rather than as a fix:** the defaults are the old constants, so every
number already in this repository still describes the arena it was measured in. That is asserted and then
tested — `tests/test_arena_config.py` pins each default to the value it replaced, re-derives the previous
reward arithmetic from the new code path, and checks that a capped match awards a winner unless the knob is
off — and the refactor was additionally verified the way the seeded training runs are: `train_rl.py --seed
42 --steps 4000` produced byte-identical checkpoints before and after the constants moved.

**What it does not do:** change anything by default, or make the arena's reward shape defensible. The
alive bonus is still worth more discounted return than an elimination
([§ 4.4.1](04_mdp_formalisation.md#441-reward-scale-versus-horizon)) unless a campaign turns it down, and the
campaign that does turn it down is what `scripts/run_arena_v2_campaign.sh` exists to run.


## The study collector read only one of the two trees

**A-35 · MED · FIXED**

`run_study.py` launches one `run_experiment.py` per (experiment, seed) with `cwd` set to that experiment's
tree, and each child resolves a relative `--out` against **its own** project root. So experiment 2's run
directories live under `ctde_arena/data/…` while experiment 1's live under `data/…` — and `collect()` globbed
only the launcher's root. Half of the campaign's replicates were trained, logged `[ok]`, and written to disk,
and then silently dropped from the aggregate.

**How it was found:** the arena-v2 study reported "20 runs, failures: none" and produced a 30-row
`per_seed_metrics.csv`. Thirty rows is exactly what a complete 10-seed single-experiment study looks like, so
the aggregate passed every eyeball test available; it was caught only because the report printed one
experiment heading where two were expected.

**Consequence had it not been caught:** a study whose CSV contains one experiment would be analysed and
compared against the committed two-experiment study as if the missing half had never been run.

**Fixed** in three parts (`scripts/run_study.py`): `summary_paths()` now unions the output directory under
both roots; `collect()` returns the paths it could not read instead of silently skipping them; and main
reconciles the number of summaries found against the number of runs launched, naming any missing label. A
`--collect-only` flag rebuilds an aggregate from the run summaries already on disk, so a collection defect
never again costs a re-training run.

**Verification:** `tests/test_study_collection.py` writes one scratch replicate into each tree and asserts the
collector finds two summaries and both experiment labels; the gate was then checked against the defect it is
meant to catch, by running the same fixture over a copy of the module with `ROOT / "ctde_arena"` removed from
the loop — one summary, `['exp1']`, and the test fails. Re-collecting the arena-v2 campaign yields 60 rows
across `['exp1', 'exp2']` where the first pass yielded 30; re-collecting the committed study into a scratch
directory gives the same 60 rows and
an `analysis.json` that compares equal to the versioned one, so the fix changes collection and not
measurement. Row *order* differs (paths sort `exp1_seed10` before `exp1_seed2`), which is cosmetic and was
left alone rather than patched to preserve a hash — the analysis it feeds is order-independent, which is what
the equality check shows.


## A round-robin run summary named the wrong checkpoints

**A-36 · MED · FIXED**

`run_cross_arena.py` wrote `"policies": {p: POLICIES[p] …}` into every run's `summary.json` — the module-level
default map, which is the **promoted** checkpoint set. When the same run was launched with
`--exp1-replicate 3 --exp2-replicate 3`, the policies it actually played came from
`data/training_replicates/exp1_seed3/`, and the summary still named `data/checkpoints/`. The neighbouring
`training_block` field was right, which is why the pooled analysis in `results/cross_arena/blocks6.csv` is
unaffected: it keys on the block and the harness seed, not on `policies`.

**Reproduction** (the scratch directories are git-ignored, so this runs on the machine that played them):

```bash
python -c "import json;d=json.load(open('results/cross_arena_blocks/e1s3_e2s3_h2/summary.json'));\
print(d['training_block'], d['policies']['CTE'])"
# exp1_seed3+exp2_seed3  data\checkpoints\team_1_cte.pt   <- the block is seed 3, the path is the promoted set
```

**Consequence:** a reader who opened one of the 30 run directories to ask *which* networks produced this
table would have been told the wrong thing, and the answer would have looked plausible because the promoted
set really is one of the six blocks. It is the same failure shape as
[A-35](#the-study-collector-read-only-one-of-the-two-trees): the record was complete and self-consistent, and
only cross-checking against a second source revealed it.

**Fixed:** the summary serialises the policies that were resolved for the run. A companion field, `campaign`,
records whether the set was the study's replicates or an ablation arm, and the `arena` block now snapshots
the [A-34](#the-termination-and-reward-knobs-are-configurable) reward and termination knobs together with
`hidden_dim`, because the round-robin can be played under more than one instrument and a pooled table that
cannot tell them apart would attribute a rule effect to an architecture. `run_absolute_eval.py` carries the
same two fields, and its `--report-only` path reads the snapshot back out of the summary it is re-deriving
rather than from the shell doing the re-derivation.

**Not repaired, and why:** the 30 run directories under `results/cross_arena_blocks/` are git-ignored scratch,
so nothing versioned carries the wrong `policies` field; the aggregates were always right. Re-running them
to fix a cosmetic field would cost the whole round-robin again.

## The measured environment carries a CRITICAL advisory that cannot be patched without invalidating it

**A-37 · INFO · ACCEPTED RISK**

`scripts/audit_dependencies.py` queries OSV about each pin of `requirements-measured.lock.txt` — the
environment that produced every number in this document — and records the answer in
`results/dependency_audit.json`. Result on 2026-10-16: 33 of 34 pins carry no known vulnerability; `torch`
does, with 22 records (19 distinct CVEs, 1 CRITICAL among them).

**Reproduction:**

```bash
python scripts/audit_dependencies.py --print-only
```

The CRITICAL one, `GHSA-53q9-r3pm-6pq6` / `CVE-2025-32434`, is fixed in 2.6.0 and is precisely the
`weights_only=True` path [A-25](#unsafe-checkpoint-load) relies on. It is not patched here because
[§ 9.1](09_reproducibility.md#verification-environment-actually-used) measures the price: upgrading torch
changes the first PPO update at 1e-6 and every checkpoint after 4,000 steps, so the fix would orphan the 90
versioned replicate and ablation checkpoints and every table in chapter 8. The exploitation condition — a checkpoint supplied by
someone else — has no code path in this repository: no service, no upload, no runtime model download, and a
published hash for every file it loads. `requirements.txt` pins 2.6.0 for readers who want a working arena
rather than these numbers. The full reasoning is in
[§ 9.10](09_reproducibility.md#dependency-audit).


## The published integrity hashes were Windows-checkout hashes

**A-38 · MED · FIXED**

The artefact table in [§ 9.7](09_reproducibility.md#97-artefact-inventory) is this repository's integrity
mechanism — 427 rows of path, byte count and SHA-256 — and it was generated by hashing the file on disk.
The repository stores LF; this host has `core.autocrlf=true` and checks text files out with CRLF. For every
text artefact the published number therefore described one checkout configuration, and a reader on Linux or
macOS cloning the same commit gets different bytes and cannot reproduce the column. Binary artefacts are not
converted, so the 90 checkpoints — the bulk of the table and the largest entries in it — verified fine,
which is why the defect was invisible from the host that produced it.

**How it was found:** while wiring a CI gate that regenerates the table and compares it with the committed
one. On a Linux runner the text rows would have differed on every run, and the honest reading was not "CI is
picky" but "the published hash is not the committed object".

**Reproduction** (any host):

```bash
git cat-file -s :results/study/per_seed_metrics.csv   # 5226, the object Git holds
wc -c < results/study/per_seed_metrics.csv            # 5287 on a CRLF checkout
```

**Fixed:** `scripts/report_inventory.py` hashes `git cat-file blob :<path>` -- the index, so a staged-but-uncommitted
artefact is hashable and an unstaged edit cannot leak into a published number -- and writes that object's size.
`tests/test_inventory_integrity.py` re-derives every row from the batched `git cat-file --batch`
output, asserts the byte column is the committed size, and carries a discriminating case: when the working
tree and the blob differ, the row must be the blob's hash and not the disk's. The gate was checked by
regenerating the section with the old working-tree read — both tests fail.

**Scope note:** the table also lists the two `requirements-measured.lock.txt` copies and `LICENSE`, which the
prefix filter previously excluded, so a governance artefact could be added or removed without the inventory
noticing. `test_no_artefact_is_listed_twice_or_missing` now compares the row set against `git ls-files`.

## The pooled round-robin analysis dropped a replication column from its match key

**A-39 · MED · FIXED**

`report_cross_arena.py` pairs architectures match by match, so it needs a key identifying one match across
the rows a match contributes per arm. The first pooled version left `harness_seed` out of that key: five
harness seeds are five independent streams over the same checkpoints, each stream reusing the match indices,
so pooling them collapsed every stream onto one stream's keys. The paired tests then ran on a fifth of the
meetings they claimed — and the report said so in its own numbers, which is how it was found.

**Reproduction** (a committed artefact, no re-run needed):

```bash
python -c "import json;r=json.load(open('results/cross_arena/replicates.json'));\
print(r['matches'], sorted({v['met'] for v in r['pairwise_mcnemar'].values()}))"
# 3000 [600]  -- the header reports 3,000 matches; every pair met 600 times
```

`results/cross_arena/blocks6.json`, produced by the corrected key, reports `met = 3600` for every pair over
its 18,000 matches — exactly one fifth of them, which is what four triples containing a given pair at thirty
matches each across six blocks and five streams is. The direction of the error was loss of power, not
inflated significance: the p-values were computed on 600 meetings while the text described 3,000.

**Fixed** by `MatchKey(training_block, harness_seed, triple, index)` as a `NamedTuple` with a `.of(row)`
constructor, so a new column can be added to the row schema and the key will show the omission at a glance.
`tests/test_cross_arena_report.py::test_match_key_keeps_runs_apart_that_differ_only_by_replication` builds
five synthetic runs whose true match count is known by construction and asserts the pooled count; a key
missing either the harness seed or the training block reports four or two instead of six and the test fails.
`combine_cross_arena.py` refuses to pool runs whose columns differ and refuses inputs that already carry its
own `training_block`/`harness_seed` columns, which is what stops a re-merged file being merged a second time.

**Consequence had it not been caught:** every separation in the first two versions of
[§ 8.10](08_results.md#cross-arena) was computed on a fifth of the matches it claimed to use. The 3,000-match
pool in `results/cross_arena/replicates.csv` (§ 9.7) is that artefact, kept because its two published
verdicts are the history the section recounts.


## A script was committed without the helper it calls

**A-40 · MED · FIXED**

`scripts/version_training_replicates.py` borrows its copy-and-verify rule from
`scripts/version_campaign_checkpoints.py` (`copy_verified`) so that one rule governs how a checkpoint becomes
versioned evidence. The caller went into one commit and the helper into the next, which left the published
history containing a script that raises `AttributeError` when a reader runs the command the documentation
gives. Nothing in the suite noticed, because on the machine that wrote it both files were always present.

**Reproduction** (against the commit, not the working tree — this is the shape of the failure):

```bash
git show HEAD~1:scripts/version_campaign_checkpoints.py | grep -c "def copy_verified"   # 0
git show HEAD~1:scripts/version_training_replicates.py  | grep -c "copy_verified"       # 2
```

**Fixed** by landing the helper, and gated by
`tests/test_cross_arena_report.py::test_the_versioning_scripts_share_one_copy_and_verify_rule`, which reads
`git show HEAD:` for both files, collects every call the committed caller makes on the shared module, and
fails if the committed helper does not define one. Reading `HEAD` rather than the disk is the whole design:
the working tree of the machine that made the mistake always looks correct, and it is the only copy of this
repository that is not runnable by anyone else.

**Same class, wider:** the suite is full of checks that read committed artefacts rather than generated ones
([A-38](#the-published-integrity-hashes-were-windows-checkout-hashes), § 9.6's re-derivation gates), and CI
runs them on a second operating system. A cross-script import is the case a compile check cannot see.


## A stored p-value of zero, where the real one was 1e-37

**A-41 · LOW · FIXED**

`report_cross_arena.py` computed McNemar tails correctly and then wrote `"p": round(p, 12)` into its JSON.
Twelve *decimal places* is 1e-12 as a floor, so any p below that was stored as `0.0` — four pairs in
`results/cross_arena/no_dr_blocks.json` did exactly that, including CTDE above DTE at a true 1.11e-37. The
verdict column was right (it is decided from the unrounded value) and the printed table was right (it formats
the unrounded value too), so the only wrong artefact was the number a reader or another script would lift out
of the JSON, and a table of zeros is not a statistical report.

**Reproduction:**

```bash
python -c "import json; d=json.load(open('results/cross_arena/no_dr_blocks.json'));\
print(d['pairwise_mcnemar']['CTDE vs DTE']['p'], d['pairwise_mcnemar']['CTDE vs DTE']['discordant'])"
```

Before the fix that printed `0.0 [754, 335]`; the same discordant counts through `mcnemar_exact` give
1.1126038e-37, matching `scipy.stats.binomtest`.

**Fixed** by storing six significant digits (`sig6`), which keeps the JSON as precise as the tables that come
from it without pretending to more. `tests/test_cross_arena_report.py::test_a_published_p_value_is_never_zero`
walks every committed pooled report and fails on a stored zero, because the failure mode hides in the most
significant results — the ones nobody suspects.


## A committed artefact recorded Windows paths

**A-42 · MED · FIXED**

Every script that wrote a path into a JSON artefact used `str(Path)`, which spells a path with the host's
separator. The repository was produced on Windows, so the committed records carried
`results\\baseline\\random_baseline_uniform.json`, `data\\runs_ablation_no_dr\\exp1_seed1`,
`docs\\assets\\gameplay_exp1.gif` and six more. Nothing in the test suite reads those strings back, so both
suites were green — but `run_absolute_eval.py --report-only` *does*: it inherits the null and the peer pool
from the summary it is re-deriving, joins them onto the repository root, and on a POSIX host that yields one
filename containing backslashes. The first CI run therefore failed its own artefact gate
([§ 9.4](09_reproducibility.md#continuous-integration)) with:

```
FileNotFoundError: [Errno 2] No such file or directory:
  '/home/runner/work/rl-multi_marl-competition/.../results\baseline\random_baseline_uniform.json'
```

**Reproduction:** the gate is the reproduction — on any POSIX host, `python
scripts/run_absolute_eval.py --report-only --out results/absolute` before this fix raised the traceback
above, and the same command on Windows succeeded, which is the shape of the defect: a record that only
re-reads on the machine that wrote it.

**Fixed** at the writers (`run_absolute_eval.recorded_path`, `run_cross_arena`'s `policies` block,
`version_campaign_checkpoints`' `source_scratch`, `render_trailer._display`, all now `.as_posix()` and
resolved), by regenerating the three absolute summaries, `data/campaign_replicates/MANIFEST.json` and both
clip sidecars, and by `tests/test_artefact_path_portability.py`, which walks every tracked JSON and fails on
a host separator outside the five archived per-seed summaries of A-39 — those are evidence of what a
superseded run recorded, and rewriting them would falsify an artefact to satisfy a lint. Verified by
mutation: restoring one backslash into `results/absolute/summary.json` turns the gate red. CI run #16 is green
on the re-derivation that had failed for five runs.

The same sweep found a second, quieter half: the command the README gives for regenerating a clip passed
`--out` but not `--sidecar`, so it rewrote the GIF and left the JSON that is supposed to make the caption
checkable describing the previous render. `--sidecar` now defaults to the clip's own path with a `.json`
suffix, and the two clips were re-rendered in the same Ursina environment that produced them
(`panda3d==1.10.16`): the sidecars' 240-frame timelines, seeds, rotations, alive counts and shot counts came
back identical, which is what lets the fix be a path-spelling change rather than a new measurement.


## An arm was extended, and the versioning step silently versioned none of it

**A-43 · MED · FIXED**

`scripts/run_no_dr_extension.sh` trains seeds 4–10 of the `no_dr` arm, versions the result, then replays the
arm over ten blocks. Training finished — 14 runs, 170.8 min of wall clock, every run summary present. The
next line in the campaign log was `copied 0 checkpoints; manifest lists 18 sets`, and the campaign carried on
into the pool replay anyway. Nothing was wrong with the *numbers* it would have produced: the seven new blocks
were played from the correct weights. What was wrong is that they were played from
`data/runs_ablation_no_dr/`, which is git-ignored, so the published pool would have pointed at checkpoints no
reader can obtain — and `MANIFEST.json`, the file that is supposed to say what each arm covers, would have
listed six `no_dr` sets while the CSV behind § 8.13 carried twenty.

Two hard-coded seed lists conspired. `version_campaign_checkpoints.py` iterated `SEEDS = (1, 2, 3)`, so
completed runs it had never been told about were not copied — and its own "missing scratch" error could not
fire, because the scratch it looked for was exactly the three directories that did exist. Then
`run_cross_arena.replicate_policies` resolved a campaign set by preferring the versioned directory and *falling
back to the scratch* when it was absent, which is the right rule for the study replicates and the wrong rule
for an ablation arm: it turned a missing versioning step into a successful run. The gate that watches this
manifest, `test_the_campaign_manifest_matches_the_weights`, asserted `len(payload["sets"]) == 6` per arm — the
same assumption as the bug, so it passed.

**Reproduction:** with seeds 4–10 trained and the committed script, `python
scripts/version_campaign_checkpoints.py` prints `copied 0 checkpoints; manifest lists 18 sets`; after the fix
the same command on the same scratch prints `copied 42 checkpoints; manifest lists 32 sets` and `--check`
verifies 96 checkpoints. The replay aborts on the same state: `replicate_policies(4, 4, "narrow_64")` (an
arm whose seed 4 was never trained, so versioned and scratch both absent) now raises `is not versioned under
data/campaign_replicates/narrow_64` instead of resolving to whatever tree happens to hold a directory.

**Fixed** by deriving coverage from disk instead of from a constant: `completed_seeds` accepts a run only if
it wrote three checkpoints *and* an evaluation summary, so a run killed mid-training cannot be versioned
silently; `versioned_seeds` aborts if a committed set has lost its scratch, which would leave the manifest
describing weights it cannot re-derive; the manifest now records each arm's seed list per experiment. The
campaign's scratch fallback is removed for named arms (`tests/test_cross_arena_report.py` pins both that
abort and the study arm's retained fallback), the campaign script skips re-training when all 14 summaries
already exist, and it refuses to launch a replay unless the manifest lists 20 `no_dr` sets. Verified by
mutation: putting the campaign fallback back turns the new test red, and the manifest test now compares the
versioned directories against the sets the manifest lists in both directions.

The campaign was stopped at the first wave of the replay — one of 20 triples in each of five run directories,
no aggregate written — so no published table carries this provenance. The defect is the second instance of a
shape this repository has now hit three times (A-35, A-42, here): a check that encodes the *current* count
rather than deriving it, which passes exactly when nothing has changed and passes also when something has.


## The runtime swap orphaned the committed checkpoint archive

**A-45 · MED · FIXED**

[A-44](#per-agent-policy-dispatch-was-the-training-bottleneck) started as policy batching inside PyTorch and
ended as a change of runtime: the networks, the PPO update and the checkpoint format moved to JAX
(`.pt` to `.npz`), with a Rust/PyO3 core for movement and swept collisions behind a Python fallback. The
code was coherent; the repository was not. Every policy chapter 8 is built on is committed as `.pt` -- 165
files, the promoted sets, the twenty round-robin blocks and the thirty-two ablation sets -- and the new
runtime cannot open one of them. The first command a reader would try fails immediately:

```
python scripts/run_cross_arena.py --campaign no_dr --exp1-replicate 1 --exp2-replicate 1 --seed 1
  KeyError: '__metadata__ is not a file in the archive'
```

That is `load_checkpoint` treating a Torch zip as an `npz`, and it means § 8.10 to § 8.13 stop being
replayable: the aggregates and the pooled CSVs remain, but no match behind them can be re-run.

Two quieter halves of the same change. `requirements.txt` dropped Torch while
`version_campaign_checkpoints.actor_shape` -- the function that reads a set's hidden width out of its own
tensors, and what the capacity guard of the round-robin is made of -- still imported it, so the CI job that
installs exactly that file would fail on the manifest test: the same class of defect as A-40, a committed
command that only works on the machine that wrote it. `native/arena_core/target/` was also not ignored, so a
`git add native/` would have committed a built `.dll` and a Cargo build tree.

**Fixed** by making the archive carry both formats, and by proving the conversion rather than trusting it:
`convert_torch_checkpoints.py` now walks the four archive roots in both trees (it had covered only
`data/checkpoints`, three files out of 165), and re-reads every `.npz` it writes, comparing each array
against the tensor it came from and refusing to overwrite a file that disagrees. All 165 twins are committed.
The loaders resolve `.npz` first and, when only `.pt` exists, name the command to run instead of raising a
zip error. `MANIFEST.json` now describes the committed, loadable files, so the capacity width is read with
NumPy and Torch is needed by nothing that runs routinely. `tests/test_checkpoint_archive.py` holds the
structural invariant without Torch installed -- every `.pt` has a tracked `.npz` partner, every parameter
array is float32, every file says its paradigm, and each arm's declared width is re-derived from the `.npz`.
Jax and jaxlib are pinned to the 0.4.38 installed beside the built Rust wheel, and the Rust build output is
ignored.

**A defect of mine that the same pass created: the JAX pin.** The port left `requirements.txt` listing Torch
and never pinned JAX, while `docs/09`, both READMEs and the environment on this host all said JAX 0.4.38. When
the Torch line was removed, the pin I wrote in its place was `jax==0.6.2` -- a version read off the global
Python 3.11 on this machine, not off anything that ran a measurement here. That is the A-31 defect in the
opposite direction: a pin describing an environment nobody verified, and this time it also contradicted the
prose two files above it. The check that settles it is which interpreter can import what the measurement
needed: `benchmark_runtime.py` refuses to run without `marl_arena_rust`, and that wheel is installed only in
the Python 3.10.11 virtualenv holding `jax`/`jaxlib` 0.4.38 (both installed during the port, hours before the
sample § 9.5 reports). The 0.6.2 interpreter has no Rust extension at all, so no Rust-versus-Python number in
this document can have come from it. The pin is 0.4.38 again in both trees, and it is installable on CI's
Python 3.11 -- `jaxlib` 0.4.38 ships a cp311 win_amd64 wheel and accepts the pinned NumPy 2.2.6, which was
checked by downloading the wheel rather than by assuming it.

**What the conversion does and does not preserve.** The stored arrays are identical: the `.npz` holds exactly
the tensors of the `.pt`, in Torch's `[out, in]` layout, which is the layout `JAXNetwork.load_state_dict`
expects. The *forward pass* is not bit-identical, because multiplying a batch reassociates the sum. Measured
with `scripts/parity_probe.py` (committed as this instrument, after living unreferenced as a root-level
`parity_probe_tmp.py`) on one fixed observation, three actor shapes, Torch logits against the converted JAX
policy:

| Checkpoint (network) | max &#124;Δ logit&#124; |
|---|---:|
| `team_1_dte.pt` (local actor) | 4.0e-07 |
| `team_2_ctde.pt` (actor, local + central critic) | 1.0e-07 |
| `team_3_cte.pt` (central actor) | 3.0e-07 |

At 1e-7 a near-tie between two actions can flip an argmax, and an argmax decides a match, so this is the
reason the published tables cannot be claimed to reproduce *exactly* under the new runtime -- only to within
whatever the end-to-end replay measures. **Replayed, then measured.** The command above was run against the converted archive: 1,800 team-matches
joined to the committed rows of `no_dr:exp1_seed1+exp2_seed1` at harness seed 1, and **not one value
differs** -- winner, eliminations, remaining agents, survival seconds, shots, shots on target and match
duration are identical, so the block reproduces the published rows exactly. That is one block of one
arm, so it is evidence and not a proof: the rule of three puts the 95 % upper bound on a per-team-match
difference rate at 0.17 %, and the 4e-07 logits are exactly the mechanism by which a near-tie could
still flip a decision the sample has not yet produced. What may not be said is that a table can be
regenerated bit-for-bit by this runtime; what may be said is that no divergence has been observed where
one was expected.

**Green here, red there, and why the gate was right to fail.** The commit that carried the fixes above was
pushed with both suites passing locally and failed CI on
`test_the_versioning_scripts_share_one_copy_and_verify_rule` -- a gate that reads `git show HEAD:` cannot be
satisfied by the commit that changes what it reads, so the pre-commit run saw the previous commit's set of
shared helpers and CI saw the new one. The assertion was also over-specified: it demanded the borrowed names
be exactly `{copy_verified}`, which fails the change the rule exists to encourage -- when the checkpoint
format split, `version_training_replicates` was supposed to *borrow* the new `policy_files` rather than copy
the .pt/.npz preference into a second script. Fixed by gating the invariant instead of the list (every
borrowed name must exist in the committed helper, none may be defined at home as well, and `copy_verified`
must be among them), and by re-running both suites with HEAD at the state being pushed before pushing the
follow-up: 161 passed / 2 skipped and 77 passed / 2 skipped.

**What is still owed.** No replication study has been run under this runtime, so every chapter-8 number
describes the Torch environment that `requirements-measured.lock.txt` pins, and the runtime in
`requirements.txt` is a different one. [§ 9.6](09_reproducibility.md#96-what-is-and-is-not-reproducible)
states which of the two a reader can rebuild.


## Open work: suggested measurements

Items 1–3 were the original list and are done; 6 is done; 7 was deliberately not done and then measured;
8, 11, 12, 13 and 14 are
done — 8 by replaying the study's held-out matches with the per-match recorder the original runs never had,
13 by re-training the `no_dr` arm to ten seeds and 14 by the optimiser-trace campaign that item 4 had
been waiting on since the first audit. Only the two capacity arms remain at lower replication than the
headline pool, and that is now a stated limit rather than an open task.

1. ~~Fix A-1, then re-run both experiments.~~ **Done** — see
   [§ Replicated study](08_results.md#replicated-study).
2. ~~Fix A-2, then run 5 seeds.~~ **Done** — and then superseded: the study was re-run at 10 seeds, which
   is what [§ 8.1](08_results.md#replicated-study) reports.
3. ~~Add a held-out greedy evaluation.~~ **Done** — 150 greedy fixed-variant matches per replicate.
4. ~~Log `PPOStats` (A-15) and a real `approx_kl` (A-14) so convergence and divergence are distinguishable.~~
   **Done, and the answer it was waiting for is negative.** The capture existed in `train_rl.py` only, which
   is why none of the forty committed replicates has a trace; `run_experiment.py` now records one per sampled
   match (proved passive by checkpoint hash, and pinned by `tests/test_run_experiment_traces.py`), and the
   twenty replicates were re-trained with it — 134.8 min, 60/60 checkpoints byte-identical to
   `data/training_replicates/`, held-out rates equal to the published ones within 3.3e-05 — so the traces
   belong to the networks every table in this repository quotes. Correlating them against the readout
   ([§ 8.1](08_results.md#traces-measured), `results/trace_analysis.json`) finds nothing: the strongest
   cell-level signal (final entropy, rho −0.361, p 0.0043) clears neither the 96-test Bonferroni threshold
   nor the change of unit to the run, where it is +0.119. The seed-6 collapse that motivated the item sits
   mid-field in its own trace — entropy rank 33 of 60, maximum KL in the lowest octile — so no optimiser
   guard would have flagged it, which agrees with the re-measured finding that the anomaly lives in the
   evaluation rather than in training.
5. ~~Report shots-per-second-of-alive-life per agent~~ **Done** — `shots per match / (3 x mean survival)`,
   computed by `report_study.py` and by both pool instruments and discussed with its numbers in
   [§ Firing volume per unit of alive life](08_results.md#firing-rate). The answer for experiment 2 is the one
   that was not visible before: CTDE-Comm fires the *most* per second it has agents standing (1.935 in the
   study, 1.93 on the common pool), so no deficit of its elimination count can be attributed to shooting less.
   A-30's initialisation caveat survives the normalisation, and is recorded with it.
6. ~~Rotate architecture-to-slot assignment across seeds~~ (A-27). **Done** — `paradigm_rotation` is derived
   from the seed and recorded in every `run_summary.json`.
7. **Closed:** re-run at the 3 M-step budget the code defaults to, to test whether CTDE-Comm's late
   improvement continues. The item had read **Deliberately not done** since the first audit, on the argument
   that a longer budget only refines an estimate of a quantity that is not stable -- the curve direction
   flipped when the replicate count changed. That argument is a claim about this arena, and it has now been
   measured rather than repeated. `scripts/run_three_million_campaign.sh` trained the same twenty replicates
   to 3,000,000 steps (1251.1 min of wall clock at twenty concurrent, 10.6x the short study for six times the
   steps) and `scripts/analyse_budget.py` paired them against `results/study/` on seed number.
   **The ordering is not stable across budgets:** in experiment 1 CTDE takes the lead from DTE (0.429 against
   0.365) and CTE falls to 0.159; in experiment 2 CTDE-Comm rises to first at 0.395 while the 500 k leader,
   CTDE-VD, falls to last at 0.277. **Comm's endpoint moves from 0.331 to 0.395; whether its approach keeps its
   shape cannot be read**, because the intermediate curve points of both budgets measured untrained networks
   (A-60). Not one of the six paired comparisons clears
   Bonferroni at alpha = 0.00833, the closest being CTE at p = 0.030, so the finding is that a budget change
   moves the ranking further than the architecture differences do at any single budget -- which is the same
   conclusion [docs/10 § 10.2](10_threats_to_validity.md) reaches about configuration, one level up. The
   section is [§ 8.13's fourth arm](08_results.md#budget-3m).
8. **Closed:** separate the two match regimes. A quarter of replicates decide matches on the 90 s clock
   rather than on eliminations ([§ 8.1](08_results.md#two-regimes)), so any pooled win rate mixes "who wins a
   fight" with "who is most alive at the buzzer". The round-robin half was done first: it reports the
   regimes side by side ([§ 8.10](08_results.md#cross-arena)) and its pooled order turned out to be the
   wipeout order. The study's half could not be done the same way, because the study's runs recorded each
   match's team rows without its duration — the classification has to be *replayed*, not recalculated, and
   anything claiming "the data is already on disk" had not checked what the recorder wrote. The replay is
   now the committed instrument: `scripts/eval_regimes.py` re-runs the study's own held-out protocol
   (protocol pinned line-for-line by the extended `tests/test_readout_parity.py`) over the versioned
   replicates with the duration per match recorded, `run_regime_split.sh` plays both trees in 14.9 min, and
   `report_regimes.py` derives the split behind the published-win-rate control. **The answer changed the
   headline's reading in both experiments:** 37.9 % / 42.4 % of the study's held-out matches run to the
   clock, five replicates are clock-dominated (up to 117 of 150), and the pooled order is the *timeout*
   order — DTE's exp-1 lead is a 0.509 survival rate while CTDE wins the fights (0.397), and VD's exp-2
   lead is a 0.420 survival rate while Comm wins the wipes (0.376) — the opposite residue from the
   round-robin, with a similar clock share, so which order "pooled" follows is not a function of the
   regime mix alone ([§ 8.1](08_results.md#two-regimes)). The control is itself a finding: the current
   runtime reproduces the published win rates on **52 of 60 cells**, worst cell **2 wins of 150** — the
   A-45 forward-pass drift flipping near-tied argmax decisions at 5 flips per 9,000 matches, reproduced
   exactly by solo re-runs of every deviating replicate, so it is drift and not concurrency. That also
   dates the readout campaign's "T = 0 control bit-identical" claim: its scratch checkpoints are `.pt`
   files only the PyTorch-era code could read, so that exactness belonged to the old runtime, and § 8.1
   now says so where it made the claim. `run_experiment.py` records `duration_seconds` per match from now
   on, so no future study needs a replay for this question.

   Getting there exposed two defects, both fixed. `eval_readout.py --checkpoint-set versioned` resolved
   the replicates against the *evaluating* tree, so from `ctde_arena/` it silently skipped every
   experiment-2 replicate — the clone-runnable path its own docstring advertised; both instruments now
   resolve the repository root, as `run_cross_arena.py` always did. And the committed campaign scripts
   prefer `.venv-check/Scripts/python.exe`, which on this machine holds the **jax 0.6.2 build without the
   Rust extension that [A-45](#the-runtime-swap-orphaned-the-committed-checkpoint-archive) explicitly
   retired** — a campaign launched that way would measure on a runtime no number in this document
   describes (and, as it happens, 0.6.2 reproduces the PyTorch-era record on the knife-edge matches
   where 0.4.38 flips — a coincidence of rounding, not a reason to run on it). `run_regime_split.sh`
   pins the repository runtime and refuses any other interpreter; the older campaign scripts keep their
   historical resolution, and re-running one of them today would need that same pin checked first.
   The termination rule itself is unchanged — `TERMINATION_CAP_AWARDS_WIN=false` exists so a campaign can
   change it ([A-34](#the-termination-and-reward-knobs-are-configurable)).
9. **Superseded twice, and the second correction is measured.** The seed-6 arm was first described as a
   never-fires reward basin. That is wrong: during training it *led its own match* on eliminations
   (2.68/match) and accuracy (10.4 %), while the greedy readout produces 3.8 shots and 0.000 wins. The
   diagnosis that replaced it — "only the argmax readout does this" — is also wrong: re-measured on the same
   checkpoint at T = 0.5 and T = 1 the cell still reads 0.020 with 7.3 and 8.0 shots per match, against the
   325 and 372 its held-out opponents fire. The anomaly is therefore in **evaluation** (fixed opponents,
   randomisation off) rather than in the action rule; the readout knob explains level and ordering shifts,
   not this collapse ([§ 8.1](08_results.md#readout-re-measured)).
10. ~~**New:** fix the readout before adding replicates.~~ **Done, and it changed a conclusion.** Greedy
    held-out win rate has 2.5× the spread of the sampled policy it summarises (SD 0.177 vs 0.072) and agrees
    with its within-replicate ranking only 35.6 % of the time, so `EVAL_TEMPERATURE` and
    `scripts/eval_readout.py` were built and all sixty cells replayed at T = 0, 0.5 and 1: the control is
    bit-identical to the published study, experiment 2's first place moves from CTDE-VD to CTDE-Comm under
    sampling, and the between-replicate spread does not shrink at any temperature — the replication problem
    is training variance, which a better readout cannot fix
    ([§ 8.1](08_results.md#readout-re-measured)).
11. ~~The round-robin measures one checkpoint per architecture, so it compares networks rather than
    designs.~~ **Done** — the study's replicates are versioned under `data/training_replicates/` and the pool
    replayed over them: three blocks (9,000 matches), then six (18,000), then all ten (30,000). It changed the
    answer at every step: plain CTDE went from last to third to fourth to third, the corrected-significant
    count went 2 → 8 → 5 → 4, and pairs that had been printed as separated lost their threshold as blocks were
    *added* — four of the eight reported at three blocks, including the then-headline Comm over CTDE, and then
    three of the five reported at six blocks. The report prints a leave-one-block-out column, which is what
    identified them. What this item no longer has: a remaining n. Ten blocks is every replicate either
    experiment trained, so the separations cannot be moved again by replication on this instrument — only by
    more matches per block, a second training seed per cell, or a different configuration
    ([docs/10 item 12](10_threats_to_validity.md)).
12. **Done:** extend the round-robin's checkpoint pool past three sets. It is the study's own policies, so
    every separation is conditional on how many training seeds represent each design. All ten blocks are now
    played (`scripts/run_ten_block_campaign.sh`, 50 run directories, 90,000 team-matches), the between-block
    SD is estimated on ten draws — 0.026–0.086, against 0.009–0.013 across match streams — and it is quoted
    against the between-seed SD (0.12–0.22) that every other caveat in this document uses. The result is in
    [§ 8.10](08_results.md#cross-arena): one arm separates, five do not, and the two arms that had looked like
    a top band at six blocks are now first and fifth.
13. **Closed:** the re-measurement arms were at lower replication than the headline pool. The
    arena-v2 replay now covers all ten blocks and the same sixty networks, so § 8.12 is matched on both
    sides — and matching it changed its conclusion, from "the endpoints of the ordering survive the rule"
    to "the top survives, the bottom swaps between CTE and DTE". The `no_dr` replay now covers ten blocks
    too, after `scripts/run_no_dr_extension.sh` trained the arm's seeds 4–10 (14 runs, 170.8 min) and
    replayed 35 new run directories (21,000 matches, 3 h 49 min): § 8.13's arm table is paired on the
    control's full seed set and its common-pool table is the headline pool's own population. Both moved.
    The arm table's largest effect went from −0.193 to **+0.074** for plain CTDE — the three-seed reading
    had the sign wrong — and the pool table's CTE rise from sixth to second went away, CTE being sixth in
    both pools now ([§ 8.13](08_results.md#no-dr-pool)). Getting there exposed
    [A-43](#an-arm-was-extended-and-the-versioning-step-silently-versioned-none-of-it): the versioning step
    had a hard-coded seed list and copied none of the new weights.
    `scripts/run_capacity_pool_campaign.sh` has since played both capacity arms on the common pool — the
    confound [docs/10 § 10.1](10_threats_to_validity.md#unmatched-model-capacity) could not rule out is now
    measured, and the ordering turns out not to be stable under width scaling in either direction
    ([§ 8.13](08_results.md#capacity-pool)) — at three blocks each, which is the most those arms can give and
    is stated as a limit. `scripts/run_absolute_ten_block.sh` has also run, so absolute strength is now
     measured over the same ten blocks as the peer pool and the headline agreement is a matched +0.886 rather
    than the +0.77 the six-set artefact reported.
14. **Closed:** the trace the study never had. `run_experiment.py` now records `approx_kl`, entropy and the
    two losses per sampled match (proved passive by checkpoint hash, and pinned by
    `tests/test_run_experiment_traces.py`), and `scripts/run_traces_campaign.sh` re-trained the twenty
    replicates with it, joining those traces to `results/study/` through
    `results/trace_analysis.json`. The record carries its own two controls — 60/60 checkpoints
    hash-matched `data/training_replicates/`, and the re-trained held-out rates sat within 3.3e-05 of the
    published ones — and the answer is negative: no KL or entropy quantity keeps a signal after the
    Bonferroni correction or after the unit changes
    ([§ 8.1 Readout](08_results.md#traces-measured)). A failing optimiser trace would not have flagged the
    seed-6 arm. `scripts/run_no_dr_extension.sh` was queued behind that campaign and has also finished; item
    13 is its result.
15. **Closed:** the measurements docs/10's remedies were waiting for, run as one queue by
    `scripts/run_v3_campaign.sh` — the study on the JAX runtime with every default unchanged, the same study
    with every remedy on (v3), the capacity arms at ten seeds, the `no_dr` arm on the random pool, the
    study's blocks against a scripted opponent, and the symmetric arena's residual slot bias. Results are in
    [§ 8.14](08_results.md#v3), [§ 8.13](08_results.md#capacity-ten),
    [§ 8.13](08_results.md#no-dr-absolute), [§ 8.11](08_results.md#scripted-opponents) and
    [§ 8.9](08_results.md#symmetric-baseline). Its experiment-2 half had to be trained twice (A-53).
16. **Closed:** the single-key ablations of the v3 remedies, and the v3 checkpoints on every opponent scale,
    run as one queue by `scripts/run_item16_campaign.sh` and cross-checked by `scripts/run_remedy_readout.sh`.
    Both candidate keys, alone, shrink the spread as much as the bundle -- and neither does it through
    training: re-reading the same checkpoints with the key flipped in the evaluation only shows that the
    reduction is the held-out readout no longer assigning each arm one spawn ([§ 8.14](08_results.md#which-remedy)).
    The v3 checkpoints are versioned under `data/campaign_replicates/v3/` and played on the round-robin, the
    random and the scripted scale ([§ 8.14](08_results.md#v3-pools)). Versioning and replaying them exposed
    A-55 and A-56.
17. **Closed:** what item 16 left — the published PyTorch study's twenty versioned sets (`data/training_replicates/`)
    re-read under both readouts (`study_committed` and `study_cycled`, via `scripts/run_remedy_readout.sh`), and the
    decomposition of the between-seed spread into finite-match binomial noise and run-to-run training variance
    (`scripts/analyse_spread.py`, `results/readout_remedies/spread_analysis.json`).
    Under the committed readout control, the JAX runtime reproduces the published per-seed numbers to 52 of 60 identical
    cells (mean diff 0.0013, max diff 0.0133, identical mean SD 0.178). Under the cycled readout, the published study's
    mean SD drops from 0.178 to 0.101 (mean absolute deviation 0.1296 -> 0.0744, permutation *p* = 0.0014), exactly
    replicating the reduction observed on the JAX control (0.171 -> 0.097, *p* < 0.0001). The method-of-moments variance
    decomposition against binomial noise ($\sqrt{\bar{p}(1-\bar{p})/150} \approx 0.037$) partitions the published study's
    spread: ~70 % of its observed variance was the committed readout's spawn-assignment artifact; of the remainder under
    the cycled readout, binomial match noise accounts for an SD of ~0.037, leaving a true run-to-run training SD of
    0.094 ([§ 8.14](08_results.md#which-remedy)).
18. **Open (code fixed, full campaign not yet run):** train a league at the study's scale. The code defects in
    `LeagueManager` and `scripts/train_league.py` (A-58, A-63) are now fixed — `LeaguePolicy.params` is populated,
    deep-copied and reloaded across generations, controllers bind to their arena slot, exploiters train against main
    agents, anchors stay frozen and slots rotate across blocks (`tests/test_league_campaign.py`). Because no full
    training run has been executed since those fixes, [§ 8.17](08_results.md#league-benchmark) still records the
    earlier mechanics check and no league-training result.
19. **Done:** QMIX and VDN against CTDE under the study's protocol -- 500,000 steps, ten seeds, the `seed % 3`
    rotation, parameters matched to 74,506 (and a second arm at width 128), the same dead-agent masking in both mixers
    ([§ 8.16](08_results.md#qmix-benchmark), `bash scripts/run_item19_campaign.sh`). CTDE leads; the lead clears
    Bonferroni at width 128 and not at matched parameters; QMIX and VDN do not separate. The two implementation limits
    noted in § 8.16 (`next_masks` on the bootstrapped target and truncation bootstrapping on match end) have since been
    fixed in code ([A-61](#qmix-and-vdn-targets-used-the-current-mask-and-treated-timeouts-as-terminal)); re-running a
    tuned QMIX/VDN campaign under those fixes stays open.

## Per-agent policy dispatch was the training bottleneck

**A-44 · MED · FIXED**

The profile in A-26 found 18.6 of 28.6 seconds inside `RLTeamController.decide`: each live agent built its
own observations and dispatched a batch-one actor pass, even though teammates share one policy and the same
world snapshot. The direct `train_rl.py` entrypoints also left PyTorch's intra-op thread count at its default.

The simulation now groups live agents by team and calls `decide_many` when at least two teammates are alive.
Each team actor handles those live rows in one forward pass; shared global features and critic values are
computed once, and nearest enemies and ally centroids are reused when building observations and decisions.
The scalar path skips the unused
categorical entropy calculation. Sampling still draws one row at a time in agent order, preserving the
Torch random stream. The arena also avoids NumPy array work for scalar boundary clamps and blocked-position
checks. Both direct training scripts now set `torch.set_num_threads(1)`, matching the faster measured
configuration from A-26.

**Paired measurement.** On this host, the original `HEAD` source and the optimized source each trained for
1,500 steps from scratch with seed 123, CPU inference, one Torch thread, domain randomisation, match resets,
and PPO updates enabled. The original path ran at **272.4 steps/s**; the optimized path ran at **599.5
steps/s** (**2.20×**). Both reached match index 17, and each team's wins, eliminations, hits, and misses
matched exactly: Team 1 `[6, 42, 42, 228]`, Team 2 `[9, 50, 50, 282]`, Team 3 `[1, 21, 21, 158]`.
`tests/test_policy_batching.py` also compares scalar and batched decisions and rollout rows across all three
rotations in both experiment trees. The full suites pass: 156 passed / 1 skipped in the root tree and 77
passed / 1 skipped in `ctde_arena/`.

The batched float32 matrix pass can differ from a series of one-row passes by about `6e-8` on this CPU, so
the same measured outcomes do not establish byte-identical checkpoints across the old and new code paths.
The 20-process study throughput has not been re-measured; its historical cost remains the recorded value
until a new campaign measures it.

**Follow-up hot-path reduction.** The batched observation builder now stacks enemy positions once and
computes each live teammate's distances in a NumPy matrix operation, replacing a Python `min` callback and
one `np.linalg.norm` dispatch per enemy. It retains NumPy's norm calculation and first-index tie behavior.
The obstacle update also returns immediately for agents already inside the arena and clear of blockers.
In isolated repeated-call benchmarks, 5,000 observation-cache calls fell from a 0.230 s median to 0.140 s;
3,000 clear-agent obstacle pushes fell from 1.085 s to 0.216 s. These are hot-function timings, not whole
training throughput.

Whole-training timings varied with host load. Across three paired 1,500-step runs per version in one
process, medians were 6.552 s before and 5.542 s after these two changes. A later same-seed pair measured
6.360 s and 6.306 s, so that short benchmark is too noisy to claim a stable end-to-end rate improvement or
replace the earlier 599.5 steps/s figure. In that later pair, all 17 matches and the complete training-log
entries, including PPO statistics and team summaries, were equal. The automated suites cited above were
run before this follow-up and have not been rerun since it.
## Runtime migration note (2026-10-18)

The audit entries **above** describe the implementation and the measurements as they were when each was
recorded. The training runtime has since moved from PyTorch to JAX, and movement plus swept collisions now
have a Rust/PyO3 implementation with a Python fallback. PyTorch is no longer a runtime dependency -- it is
imported only by `scripts/convert_torch_checkpoints.py`, which is what makes the archive readable -- so the
earlier entries about Torch threading, `torch.load` and the Torch advisory in A-37 are historical findings,
not active behaviour, and A-44's Torch-specific sentences should be read that way.

Two things this note could not claim when it was written, and one that [A-45](#the-runtime-swap-orphaned-the-committed-checkpoint-archive)
had to correct: the archive of committed policies was unreadable by the new runtime until every `.pt`
acquired a byte-verified `.npz` twin; the conversion is now committed and gated by
`tests/test_checkpoint_archive.py`; and no parity check yet establishes that a **table** in chapter 8 can be
re-derived end to end under JAX -- the replay of a committed round-robin block from the converted archive is
the measurement that speaks to it, and its outcome drift is reported in A-45 rather than assumed away.
A full replication run under the new runtime is what would let the published numbers be described as
reproducible by it, and none has been done.

What the new runtime costs, measured after A-45 rather than assumed: [§ 9.5](09_reproducibility.md#runtime-jax-rust-sample)
now carries four warmed repeats of the benchmark instead of the single pair written during the port. The Rust
core is the faster route in every repeat -- median 290.8 against the Python fallback's 254.3 steps/s, about
**+14 %** -- which reverses the sign of that first pair and retires its level (410.6 steps/s recurred in none
of the four). The same section measures a scaling defect the Torch runtime did not have: aggregate throughput
across concurrent replicates peaks at four processes and then falls, and the CPU burned per environment step
rises from 4.65 ms alone to 21.96 ms at eight and 42.21 ms at sixteen, while a control whose processes carry
6 threads instead of ~104 scales to 5.9× at eight. The caps `marl_arena.config` writes into the environment do
cut a training process from 127 threads to 104, which is not the same as making it single-threaded, and the
flag that would is rejected by this jaxlib. Campaign widths of twelve and twenty were chosen when one thread
per process was enforced by `torch.set_num_threads(1)`; under JAX the measured optimum on this host is about
four, and that is a scheduling fact about the queue rather than a result about the arena.

Fifteen entries below post-date this note (A-49 to A-60 are summarised at the end of this paragraph). A-46 is the throughput finding the port's own step was carrying:
the batched path still dispatched five eager device ops and two syncs per team per step, and the PPO update
synced per minibatch. A-47 is the reproducibility limit the verification for A-46 could not help finding:
the JAX training update is not bit-deterministic under concurrent load. A-48 is the dependency-audit gap of
the same swap: the runtime requirements that replaced the measured lock had no OSV record and no gate.
A-49 found the dispatch A-46 had left on the inputs; A-50 records the remedies of docs/10 and the removal of
the engine fork; A-51 extends A-47 to solo runs; A-52 measures the vectorised evaluator and keeps it out of
the published instruments; A-53 is the configuration leak that removing the fork exposed in the study launcher, and A-54 the value-path check that removing it exposed in the batched inference; A-55 and A-56 are the two defects that versioning and replaying the v3 checkpoints exposed in the campaign tooling; A-57 is a crash in the study reporter on checkpoint sets that carry no run summary; A-58 is a write-up that claimed league-training results from a campaign that trains nothing; A-59 is a QMIX/VDN load that restored no weights; and A-60 is the learning-curve instrument that measured untrained networks.

## Eager device ops and per-minibatch syncs were the JAX step's own overhead

**A-46 · MED · FIXED**

A profile of the post-A-45 step attributed most of its wall clock to host dispatch rather than to the small
matmuls the dispatches carry. Per `decide_many` call — 2.4 calls per environment step on average — the
inference path executed as *eager, individually dispatched* device ops: a `jnp.asarray(...)[None, :]` expand
of the global row, an eager `jnp.broadcast_to` of the critic value (and, for CTE, of the policy rows), two
`[:len(agents)]` gathers of the actor outputs, and two separate `jax.device_get` syncs. The PPO update then
called `jax.device_get` on its four scalars **once per minibatch** — roughly twelve forced host/device
round-trips per update, per team, per match — although only the last minibatch's numbers are ever reported.

The fix keeps every value the networks see unchanged and moves the work around it:

* slices, expands and broadcasts happen on the host (`src/marl_arena/controllers/batching.py`) — a float32
  row is the same bytes before or after the device transfer, and the jitted programs still receive the same
  padded batch shapes they were compiled for;
* one combined `jax.device_get((logits, values))` replaces the two syncs;
* the PPO update materialises its scalars once, after the epoch loop
  (`src/marl_arena/rl/ppo.py`);
* `JAXNetwork.forward` stops re-wrapping arguments that are already float32 device arrays.

**Verification.** The change was gated by equality, not by "close enough". Paired same-seed 8,000-step
training windows were run on the pre-change and post-change sources in both trees: match boundaries,
winners, per-match reward sums and every team's final parameter digest were equal in experiment 1, and
per-leaf digests of all 46 PPO updates were equal in experiment 2, as was a full first-update parameter
dump. The `exact_outcome_and_weight_parity` gate of `scripts/benchmark_runtime.py` held in every run before
and after. `tests/test_policy_batching.py` gained a partial-team case: the decisions and rollout rows of a
one- or two-agent live subset must be *exactly* the same agents' rows inside a full-team batch — the
invariant the host-side slicing and broadcasting relies on, exercised with dead teammates in the roster
rather than padding. The verification also found [A-47](#the-jax-training-update-is-not-bit-deterministic-under-concurrent-load).

**Measurement.** Interleaving pre- and post-change benchmark runs in one session (the host's background
state moves absolute rates by ±10 % between sessions, so pairing is the only honest instrument) gave
Rust-route medians of 223.1 and 224.5 against **298.2 and 291.4** steps/s, and fallback medians of 213.0 and
206.5 against **262.8 and 263.2**: **+30 % and +25 %**. The concurrency ladder was re-run twice: its N=1,
N=2 and N=8 cells move with host state between waves minutes apart, but both ladders agree that at N=4 each
process now trains at solo speed (347–370 steps/s, aggregate ≈ 1,400–1,470) where the pre-change ladder
measured 196.3 per process (785.4 aggregate) — the queue-four-deep guidance stands, with ≈ 1.8× the
aggregate at that depth. The numbers and their caveats are in
[§ 9.5](09_reproducibility.md#host-dispatch-overhead).

## The JAX training update is not bit-deterministic under concurrent load

**A-47 · LOW · ACCEPTED RISK**

The A-46 verification ran four identical-seed training processes concurrently to stress the change. The
pre-change source produced **two different weight sets** from the four: three runs agreed, one differed in
11 of 54 parameter leaves by at most **2.98e-08** — a few float32 ulps — after the *first* PPO update, with
match boundaries, winners and per-match rewards identical, i.e. with the divergence too small to flip any
sampled action in the window. The post-change source was stable in that batch and matched the pre-change
majority exactly, but a later eight-way batch produced a single camp that matched the *other* pre-change
camp — so the instability is a property of the runtime under concurrent load, not of either code path, and
the change only perturbs when it lands.

What is and is not implicated:

* **Solo runs are byte-stable.** Every single-process run in this work — old and new source, both trees —
  reproduced its own hashes exactly. A pure-JAX control with no arena code (eight concurrent processes
  running the same PPO-shaped update body) also agreed bit-for-bit across all eight, so the flip needs
  this workload's shape, not just JAX.
* **The flip lives in the training update, not the inference forward.** Across every stress run the
  trajectories stayed identical (boundaries, winners, rewards), which pins the divergence to the
  update's execution; evaluation/replay campaigns do not run PPO updates and were never observed to drift.
* **No published number is affected.** Every table in chapter 8 was produced by the PyTorch runtime, by
  replaying committed checkpoints, or by a single JAX campaign that is reported as what it is; the byte-identity
  campaigns the documentation cites (the optimiser-trace re-training's 60/60 hash match) pre-date the port. The
  finding constrains what a *concurrent* JAX campaign may promise: statistical equivalence, not byte-identity.
* **Measured at scale in the item-19 campaign.** Retraining the twenty replicates of the JAX study four at a time
  ([§ 8.1](08_results.md#learning-curves)) reproduced 12 of them bit for bit (equal match counts, equal training
  and held-out win rates) and diverged in the other 8, whose final win rates then differ by up to 0.30. Solo runs
  were not repeated, so this does not test the "solo runs are byte-stable" bullet above; the campaign's own QMIX/VDN
  arms were trained the same way and carry the same limit.

Accepted rather than fixed: the flag that would force single-threaded XLA execution is rejected by this
jaxlib (recorded in [§ 9.5](09_reproducibility.md#runtime-jax-rust-sample)), and the mechanism is not
isolable from JAX's side of the boundary. A campaign that needs bit-frozen checkpoints must run one
training process at a time, and accept the wall-clock cost that implies.

## The runtime that replaced the measured lock was never dependency-audited

**A-48 · LOW · FIXED**

`scripts/audit_dependencies.py` existed, and the CI gate it backs existed, but both were wired to exactly one
input: `requirements-measured.lock.txt`, the historical PyTorch environment. The JAX requirements that every
run, test and CI job actually installs today — `requirements.txt` in each tree — had no record and no gate,
so a pin could change (or acquire a known advisory nobody had read) without anything noticing. The gap was
found by running the existing script with the input it had always accepted and never been given:
`--requirements requirements.txt --print-only`.

**What OSV knows about the runtime pins** (recorded 2026-10-20 in `results/dependency_audit_runtime.json`
per tree, now committed and verified by CI on every push alongside the measured lock's record):

* experiment 1, 8 pins, 6 clean — `python-dotenv==1.0.1` carries `GHSA-mf9w-mj56-hr94` / CVE-2026-28684
  (MODERATE: `set_key`/`unset_key` follow symlinks when rewriting `.env`; this repository calls neither —
  it only reads, via `load_dotenv`, over a tracked file), and `pytest==8.3.5` carries
  `GHSA-6w46-j5rx-g56g` / CVE-2025-71176 (MODERATE: the `/tmp/pytest-of-{user}` pattern on UNIX; a dev
  tool on developer machines and ephemeral runners).
* experiment 2 adds `mlflow==2.17.2`, which carries **58 OSV records** — 7 CRITICAL, 15 HIGH, 7 MODERATE,
  2 LOW, 31 unspecified — the tracking-server advisory family (path traversal to arbitrary file
  read/write, SSRF, deserialization through the REST API), fixed across 2.19.0–2.22.4. The surface those
  records describe is a network-reachable tracking server; this repository never starts one. Training logs
  to a local file store (`file:./mlruns`, or `--no-mlflow`), and the only server any documentation names is
  `mlflow ui` against that local store — loopback browsing, not a service.

**Fixed** by recording both runtime locks and gating them the way the measured lock is gated: the CI job now
runs `--verify-record` against each tree's `results/dependency_audit_runtime.json`, so the record must cover
exactly the committed pins. The pins themselves are not upgraded — A-37's precedent applies: an environment
pin is part of a measurement's provenance, and each upgrade is a change nobody has re-verified the suites or
the throughput sample on. The reasoning per advisory, and the conditions that would reverse each decision,
are in [§ 9.10](09_reproducibility.md#runtime-dependency-audit). The assessments, not the pins, are what
this entry adds: the exposures were always there, but until the record existed no reader could be expected
to know which of them this repository's workflows can actually reach.

**Since upgraded (2026-10-31).** The re-verification this entry asked for was done, and the three pins moved
to `python-dotenv==1.2.4`, `pytest==9.2.0` and `mlflow==3.17.2`; both runtime records now hold 0 advised pins
([§ 9.10](09_reproducibility.md#runtime-dependency-audit)). The paragraphs above describe the record as it
stood before.

## jnp.asarray on host inputs was a third of a step

**A-49 · MED · FIXED**

A-46 moved the slicing and broadcasting around the policy pass to the host, and left one dispatch per input
in place: `JAXNetwork.forward` wrapped every host array in `jnp.asarray(..., dtype=jnp.float32)` before
calling the jitted function, and the PPO update did the same for its eight minibatch inputs. A jitted function
already accepts NumPy arguments and transfers them itself, so each wrap was an extra primitive bind and
`device_put` with an identical result. Profiled over six greedy evaluation matches (2,231 steps), the wraps
were 1.35 s of 3.69 s -- **37 % of the step** -- more than the policy arithmetic, the Rust physics and the
observation building together.

**Fix.** Host inputs go through `np.ascontiguousarray(..., dtype=np.float32)` (int32 for actions), which
produces the same bytes the device receives either way.

**Verification.** The seeded probe of A-50 -- 4,000 training steps from scratch plus a short replicate with
its held-out evaluation, in both trees -- reproduced all fourteen pre-change hashes, and
`scripts/benchmark_runtime.py`'s `exact_outcome_and_weight_parity` gate held in every run. Throughput was
measured the way A-46 was, pre- and post-change source interleaved in one session, four rounds:

| | Rust route, median of 4 | Python fallback, median of 4 |
|---|---:|---:|
| before (`3af3398`) | 278 steps/s | 258 steps/s |
| after | 403 steps/s | 335 steps/s |

about **+45 % / +30 %**, with every per-round pair favouring the change. Greedy evaluation, which has no
PPO update to amortise against, moved further: ~890 to 1,330-1,780 steps/s in `scripts/benchmark_vec.py`'s
sequential column. The absolute levels carry this host's +-10 % session drift (A-46); the ratio is the
finding.

## The remedies landed as switches, and the defaults are byte-identical

**A-50 · INFO · IMPLEMENTED**

docs/10 listed, per threat, "what would have to be done to remove it". Every item a code change can do is now
done, as a configuration key whose default is the measured instrument -- the A-34 rule, for the same reason:
the committed numbers must keep describing the arena they were measured in. The keys and what each answers
are tabulated in [§ 6.8](06_optimisation_procedure.md#68-the-docs10-remedies-as-switches); the statistical
remedies (Friedman and exact sign-flip tests for the coupled arms, bootstrap intervals on the secondary
metrics, the dual-readout table) are in `scripts/report_study.py`, and the scripted opponent is
`marl_arena.controllers.scripted` with `run_absolute_eval.py --opponent scripted`.

**Verification of the defaults.** A probe trains 4,000 steps from scratch with `--seed 42` and runs a
3,000-step replicate with its held-out evaluation, in both trees, and hashes the twelve checkpoints and two
evaluation CSVs it writes. Run on `3af3398` and after every stage of this change -- tree unification, the
switches, A-49 -- it reproduced all fourteen hashes, with the qualification of A-51: some runs of *unchanged*
code land in a second float32 camp, so each stage was accepted when a run matched the baseline exactly and
every non-matching run matched a camp already observed on unchanged code.

**Verification of the switches.** `tests/test_remedies.py` (21 cases) checks each one against an independent
computation: per-agent GAE against a hand-computed two-agent interleaving; the fixed update volume and the KL
guard by the minibatch count the update reports; matched widths to within 3 % for all six arms; masked
communication against a context recomputed from the live ally alone; the extra round's weight sharing and
its checkpoint round trip; the local VDN critic against a sum of per-agent values; ray distances against a
box and a wall placed by hand; the symmetric layout's three-fold rotation of every obstacle; spawn cycling's
coverage of every position; and that a frozen past-self team records nothing, takes no update and is
restored. A full replicate with all of them on runs in both trees.

## Solo JAX training runs are not byte-stable either

**A-51 · LOW · ACCEPTED RISK**

A-47 recorded that identical-seed JAX training runs split into float32 "camps" under concurrent load and
said solo runs were byte-stable. The A-50 probe is a solo run -- one process at a time, nothing else training
on the host -- and over seven executions of code whose engine was value-identical, three produced a second
camp in one of the two trees' 4,000-step training (differences of 1-2 float32 ulps, at most 1.2e-07, in the
same leaves A-47 names), while the other four reproduced the baseline exactly. Both camps recurred: the
alternate hashes of one run were the exact hashes of a later one. Held-out evaluation never diverged.

The consequence is procedural: a byte-identity claim about JAX training on this host needs repeated runs and
the set of camps, not one run. A-47's limit -- statistical equivalence, not byte-identity, for any JAX
training campaign -- now applies to solo runs too. No published number depends on it, for the reason A-47
gives.

## A wider inference batch changes greedy outcomes

**A-52 · INFO · MEASURED**

`marl_arena.systems.vector.VecArena` steps N arenas in lock-step and stacks each team's rows from all of them
into one actor pass and one critic pass, which is the environment-side batching A-26 said a GPU would need.
`scripts/benchmark_vec.py` plays the same arena seeds through it and through the one-arena path:

| Arenas | Sequential steps/s | Vectorised steps/s | Speed-up | Matches identical |
|---:|---:|---:|---:|---:|
| 1 | 1,334 | 1,271 | 0.95x | 32 / 32 |
| 4 | 1,384 | 1,706 | 1.24x | 23 / 32 |
| 16 | 1,783 | 1,878 | 1.05x | 22 / 32 |

Two findings. With one arena it is the published path exactly, which `tests/test_vector.py` pins. With more,
the batch is 3N rows instead of three, float32 rows round differently (A-44's ~6e-8), and that is
enough to flip a near-tied argmax and send a match down a different trajectory: **28-31 % of greedy matches
change**, the same mechanism behind A-45's 52-of-60 cell agreement. And after A-49 the dispatch it was built
to amortise is no longer the bottleneck, so the gain is 5-24 % and noisy. The evaluator is therefore kept as a
tool and out of every published instrument: a measurement that depends on how many arenas were batched
together is not one this repository would publish.

## The study launcher leaked one tree's configuration into the other

**A-53 · HIGH · FIXED**

`scripts/run_study.py` launches each replicate as a child whose working directory is its experiment's tree,
so that the child reads that tree's `.env`. Before launching, it runs the measured-runtime check, which
imports `marl_arena.config`, and `config` calls `load_dotenv` on the root `.env` -- which writes every key
into `os.environ`. Every child inherited them, and `load_dotenv` never overrides a variable that is already
set, so experiment 2's children read experiment 1's file. While the two files agreed on every value this was
invisible. Removing the engine fork (A-50) moved the one difference into `.env` as `PARADIGM_CYCLE`, and from
then on an experiment-2 child trained `CTE`, `DTE` and `CTDE` under an `exp2_seed*` label.

It surfaced the first time the study launcher ran after A-50: the JAX replication's exp2 table listed the
exp1 arms. All four studies of the v3 campaign were affected on their experiment-2 half -- the JAX
replication, v3, and the two JAX capacity arms, 40 runs -- and those runs were discarded and re-trained.
Experiment 1's half and every instrument launched straight from the shell (the symmetric baseline, the
scripted-opponent and `no_dr` random-pool scales) were not affected. Neither was any number published before
this campaign, because none of them was trained after the fork was removed.

Two fixes. The launcher takes a copy of the environment before anything imports the engine and hands that
copy to every child, so a child's configuration is its own `.env` plus what the caller set -- the remedy
switches of a v3 run still reach both trees. And `collect()` refuses any run summary whose arms belong to the
other tree, so the failure, should it recur by another route, stops at collection instead of producing a
plausible table. `tests/test_study_collection.py` pins both.

## The random opponent had no critic on the shared value path

**A-54 · LOW · FIXED**

The absolute scale's opponent is a real `RLTeamController` under the label `RANDOM`, untrained and forced to
sample uniformly. `make_networks` builds no critic for a label outside the six arms, but the batched
inference chose its value path by the arm name -- critic unless the arm is `DTE` -- so the first decision of
the first `no_dr` random-pool match raised on `None.forward`. The old experiment-2 fork had the same check, so
this was latent rather than introduced. The value path now follows whether the controller has a critic,
which for the six arms is the same condition (only `DTE` has none), so every published instrument is
unchanged; `tests/test_vector.py` plays a critic-less `RANDOM` controller to pin it.

## The campaign manifest counted no parameters in a converted archive

**A-55 · LOW · FIXED**

`version_campaign_checkpoints.py` records, per versioned file, the hidden width and the actor's parameter
count. Since A-45 every committed set is an `.npz`, whose arrays NumPy exposes with `.size`; the count only
read Torch's `numel()`, skipped every array, and wrote `actor_parameters: 0` for all 96 files of the
`no_dr`, `narrow_64` and `wide_256` arms. Nothing consumed the field, so no number changed, but the manifest
stated something false about the weights it describes. The count now reads either attribute, the manifest was
re-derived from the same scratch (the bytes and hashes are unchanged), and `tests/test_checkpoint_archive.py`
asserts that the recorded count equals the one read back from each file and is positive.

## A campaign replay checked only the width

**A-56 · MED · FIXED**

`check_campaign_capacity` was written for the capacity arms, so it compared one number: the set's hidden width
against `RL_HIDDEN_DIM`. The v3 checkpoints break both of its assumptions. They were trained under keys that
change the network itself -- eight obstacle rays widen the observation, two message rounds and the local VD
critic change the architectures, and `RL_PARAM_TARGET=-1` gives each architecture its own width, so a set has
no single width at all -- and under a remedy that would corrupt a replay: `SPAWN_CYCLE_PER_MATCH` moves every
team off the spawn the harness assigned it while the match is still recorded under that assignment. Against
the v3 manifest entry the old guard would have refused every set with a width of `None`, a message that names
no key to fix; and nothing in it or in the harness stopped a reader who exported the whole v3 training profile
from measuring a pool whose slot accounting had been changed underneath it. (The profile's other training-only
remedy, the past-self pool, is inert here: `OpponentPool.begin_match` freezes no team while training is off,
which is also why v3's own held-out evaluation was unaffected by it.)

The guard now compares every override the manifest recorded for the arm against the running environment,
except the keys that act only in training (the update rule, domain randomisation -- the harness supplies every
variant -- the past-self pool and spawn cycling), and checks each file's width against what the running
configuration would build for that architecture, `RL_PARAM_TARGET` included. `CrossArena` refuses to start with
spawn cycling on. `tests/test_cross_arena_report.py` pins all three: the committed configuration refuses v3 by
its first network-shaping key, the harness refuses spawn cycling, and the pool freezes nobody with training off.

## report_study crashed on missing training metrics in versioned evaluations

**A-57 · LOW · FIXED**

`eval_readout.py --checkpoint-set versioned` evaluates the portable checkpoints under `data/training_replicates/`,
which have no companion `run_summary.json` beside them and therefore leave training-time and published-readout columns
empty (`""`) in `per_seed_metrics.csv`. `report_study.read_metrics` unconditionally coerced every numeric column with
`float(row[key])`, crashing on the first row with `ValueError: could not convert string to float: ''` and preventing
portable checkpoint evaluation sets from being paired against controls.

`read_metrics` now parses empty strings as `float("nan")` while keeping the integer type for the seed.
`tests/test_study_collection.py` asserts that empty metric columns parse without error and yield `nan`.

## The league campaign trained nothing, and its write-up said it did

**A-58 · MED · FIXED**

Found by reading `scripts/train_league.py` against § 8.17 of `docs/08_results.md`, which reported "Elo stratification",
an "empirical Nash equilibrium" that put 99.6 % of its weight on `main_ctde`, and "historical anchors" that
"prevented cyclic intransitivity". None of that was measured:

* Every focal policy and opponent is rebuilt for each block with `load_checkpoints=False` and a new seed, plays ten
  matches and is discarded. `LeaguePolicy.params` is `None` for the founding policies and is never written or read --
  `instantiate_controller_for_policy` looks only at the policy's id and role -- so no weights pass from one generation
  to the next.
* `LeagueManager.checkpoint_policy` copies the leader's `matches_played`, `wins` and `elo`. The "anchors" and
  "exploiters" are therefore statistics copies, nothing trains an exploiter against the leader, and the generation-6
  copies are made after the last match and never play. That is why three rows of the table were identical to the digit
  (1404.6 Elo, 120 matches, 58 wins), and why the Nash split between them says nothing about exploitability.
* Four rows of the § 8.17 table (`main_qmix`, `main_vdn`, `anchor_main_vdn_g2`, `exploiter_main_vdn_g2`) quoted match and
  win counts that differ from the committed `results/league_campaign/leaderboard.json`; the win rates and Elo agreed.

The same commit's § 8.16 read a QMIX / VDN / CTDE run of 4,000 steps at three seeds as a method comparison and
explained its order by sample complexity and the SMAC literature. The run is a smoke test: ε is still above about 0.37
when training stops, one of three seeds reverses the order, the teams sit in fixed slots of an arena whose Team 3 spawn
wins 48.8 % of matches (A-32) with CTDE in that slot, widths are 64 against 128, and the VDN loss masks dead agents
where the QMIX loss does not.

Fixed in the write-up first (the QMIX loss was changed afterwards and the full comparison run: A-59, item 19, § 8.16): § 8.16 and § 8.17 now say what the runs are and list what they cannot support;
`docs/06` § 6.10 describes the league roles as design intent and states that no league has been trained; `docs/03` no
longer says the environment implements the PettingZoo standard (it follows the API without importing the package); the
README and the docs index list both as mechanism checks. The campaign's results stay committed as the record of what
was run. Training a league and a real QMIX/VDN comparison are open items 18 and 19.

The two CI gates that the same commits would have failed are recorded here too, because they were what stopped the
push: `tests/test_inventory_integrity.py` (fourteen artefacts in no inventory group) and experiment 2's coverage floor,
which fell from 76 % to 59 % when about 730 lines of engine code that only the root suite tests joined it (the floor
is now 57, documented in `docs/09` § 9.4).

## QMIX and VDN checkpoints could be saved but not loaded

**A-59 · MED · FIXED**

`QMixTeamController.save` writes every online weight under `online::<net>::<layer>::<kernel|bias>`, and
`QMixTeamController.load` read the file back and restored `epsilon` and `step_counter` -- and then returned. The
controller kept the random weights it was built with, so no QMIX or VDN checkpoint could be evaluated from disk, and
the only evaluation that existed (the smoke test of § 8.16) used controllers still in memory. The lifecycle test
saved and reloaded exactly those two metadata fields and asserted them, so it passed.

`load` now rebuilds the parameter tree from the arrays `save` flattened it into, raises a `ValueError` that names the
shape mismatch when the controller was built at another width, resets the target network to a copy of what was loaded
and leaves the Adam moments to restart (they are not stored). `tests/test_qmix_factorised.py` round-trips both
mixers and asserts the weights, the target copy and the greedy actions; the width-mismatch error is tested as well. The
six QMIX/VDN checkpoints of `results/study_qmix/checkpoints/` were written by the unchanged `save` and load with their
saved weights.

## The intermediate learning-curve points measured untrained networks

**A-60 · HIGH · FIXED**

Found while pre-flighting item 19: a run whose three checkpoints were all on disk logged *"No checkpoint at
team_2_ctde.npz; Team 2 (CTDE) starts from random initialisation"*. `run_experiment.py` plays its intermediate
learning-curve points at `replicate_seed + 5000`. `ArenaSimulation` seats the paradigms by `seed % 3` and a checkpoint
is named by slot and paradigm, so that stream built a different assignment than the run trained under, found none of
its checkpoints and ran three freshly initialised networks. 5000 is not a multiple of 3 (it is 2 modulo 3), so the
rotation differed for every seed; the final evaluation at `seed + 9000` is a multiple of 3 and kept it.

Evidence, three independent ways:

* All 20 logs of the JAX study carry the warning (they live in the git-ignored scratch `data/runs_jax/*.log`, so a reader
  can check them only on the machine that trained it).
* The three intermediate points of `exp1_seed2` are identical to the digit (Team 1 0.050, Team 2 0.917, Team 3 0.000 at
  25, 50 and 75 %): untrained networks seeded identically play the same matches however long the run has trained.
* The control: evaluating the *final* 500,000-step checkpoints of that run with the curve's own seed returns
  0.05 / 0.917 / 0.0 again. `tests/test_curve_rotation.py` pins the mechanism -- the old offset loads none of three
  checkpoints, the new one all three.

What it affected: every intermediate curve point of every study that used `run_experiment.py` -- the PyTorch study's
25/50/75 % curves and the figure built from them (`results/study/learning_curves.png`, withdrawn and deleted, with
its arena-v2 twin), the 3 M arm's drift table, and the conclusions of § 8.1 ("no curve is monotone", "three of six arms
are best at the earliest checkpoint"), § 8.7, § 8.13's budget arm, docs/10 item 7 and the `ctde_arena` README. What it
did not: any final evaluation, so every headline table, the round-robin and absolute pools, and every ablation
endpoint are as measured. (The 100 % column of the PyTorch study's curve table mixed a mismatched 60-match point with the
150-match final one.)

Fixed: both evaluation offsets are multiples of 3 (6000 for the curve, 9000 for the final), `main` refuses an offset
that would change the rotation, `ArenaSimulation.rotation_for_seed` states the rule once, summaries record
`curve_evaluated_at_training_rotation`, and `scripts/plot_study.py` and `scripts/analyse_budget.py` keep only the final
point of any run that lacks it (`systems/metrics.py::trustworthy_curve_points`). `results/study_3m/budget_analysis.json`
was regenerated: its endpoint statistics are unchanged and its curves and drifts are gone. The PyTorch study's curves
cannot be re-derived -- its runtime is gone and each intermediate checkpoint was overwritten by the next.

The warning was printed in every log and never read; a curve whose three intermediate points are the same number is a
control the analysis could have applied.

*Re-measurement.* The JAX study's twenty replicates were retrained with the fixed instrument as part of item 19
(`results/study_jax_curves/`, [§ 8.1](08_results.md#learning-curves)): the logs carry no warning, the intermediate
points differ from one another, and no arm's 25-to-100 % change separates from the seed spread (CTDE-Comm +0.173,
p = 0.068, the largest). The same campaign showed what the re-run could not promise: 12 of the 20 replicates were
bit-identical to the committed ones and 8 diverged in training (A-47). Experiment 2's runs live under `ctde_arena/`, so
`scripts/plot_study.py` now takes `--runs-dir` more than once; its first figure of this campaign drew experiment 1
alone, because the campaign script named only the root tree.


## QMIX and VDN targets used the current mask and treated timeouts as terminal

**A-61 · MED · FIXED**

Two implementation limits were recorded when item 19 ran ([§ 8.16](08_results.md#qmix-benchmark)):

* `MultiAgentReplayBuffer` stored only the current-step alive mask (`masks`), and `_td_update_step` passed that same
  mask to `vdn_mixer_forward` and `qmix_mixer_forward` when computing the bootstrapped target `target_q_tot` on
  `next_obs` / `next_states`. Whenever an agent died on the transition `t -> t+1`, its zero-padded `next_obs` row
  still entered the target value.
* `QMixTeamController.finish_episode` flushed any pending surviving-team transition at match end with `done=True`,
  zeroing out the bootstrapped value on clock timeouts where PPO bootstraps through the boundary, and left
  `_pending_step` populated across the reset.

Fixed in `src/marl_arena/rl/qmix.py` and `src/marl_arena/controllers/qmix_controller.py`: `MultiAgentReplayBuffer`
now stores `next_masks` (defaulting to `mask` for callers that omit it), `_td_update_step` masks `target_q_tot` with
`next_masks`, team elimination flushes `done=True` with an all-zero `next_mask`, and `finish_episode` flushes
surviving-team match ends as truncations (`done=False`) and clears `_pending_step`. Pinned by
`tests/test_qmix_factorised.py` (`test_td_target_uses_next_masks_not_current_masks` and
`test_finish_episode_truncation_bootstraps_while_elimination_is_terminal`). The committed item-19 checkpoints
(`data/campaign_replicates/qmix_matched/` and `qmix_width128/`) were trained before this fix and are unchanged.

## PettingZoo reset replaced the simulation's stdlib RNG with a NumPy generator

**A-62 · MED · FIXED**

`ArenaParallelEnv.reset(seed=...)` in `src/marl_arena/env/pettingzoo_env.py` assigned
`self.sim.rng = np.random.default_rng(seed)`. `ArenaSimulation` expects a standard-library `random.Random`
(`sample_training_variant` calls `rng.randint`, `rng.choices`, etc.), so calling `reset(seed=...)` with
`domain_randomization=True` raised `AttributeError`.

Fixed: `ArenaParallelEnv.reset(seed=...)` now sets `self.sim.rng = random.Random(seed)`. Pinned by
`tests/test_pettingzoo_env.py::test_env_reset_with_seed_and_domain_randomization`.

## League sampling and script defects

**A-63 · MED · FIXED**

Code inspection of `src/marl_arena/rl/league.py` and `scripts/train_league.py` found four defects beyond the
reporting defect of A-58:

* `LeagueManager.sample_opponents` called `rng.choice(candidate_ids, size=n_opponents, replace=False)` directly on
  the role sub-pool (`main_exploiters`, `league_exploiters`, `main_agents`); whenever a newly created role pool held
  fewer than `n_opponents` entries, sampling raised `ValueError`.
* `LeagueManager.checkpoint_policy` copied `matches_played` and `wins` from the parent policy onto the brand-new
  anchor or exploiter and shared `original.params` by reference instead of deep-copying it.
* `LeagueManager.record_match_result` credited a full win to every participant with rank 1 even on a tie, whereas
  `ArenaSimulation.finish_match` treats ties as draws.
* `scripts/train_league.py` bound each controller to `policy.team_name` instead of the arena slot it occupied
  (producing 24 zero-norm aim warnings per run because `get_team_agents` read another team's roster), never persisted
  or reloaded `LeaguePolicy.params`, never trained `main_exploiter` policies, and never rotated spawn slots.

Fixed in `src/marl_arena/rl/league.py` and `scripts/train_league.py`: `sample_opponents` backfills from the remaining
candidates via PFSP when a preferred sub-pool is smaller than `n_opponents`; `checkpoint_policy` zeroes `matches_played`
and `wins` and deep-copies `params`; ties for first place credit no win; and `train_league.py` binds controllers to
their arena slot, extracts and reloads weights across generations, trains exploiters against main agents, freezes
opponents and anchors, and rotates slots across blocks. Pinned by `tests/test_league_training.py` and
`tests/test_league_campaign.py` (which also asserts zero aim warnings). The committed `results/league_campaign/`
directory stays the earlier mechanics check; running a full study-scale league campaign remains open item 18.

## QMIX and VDN bootstrap from stale state at timeout <a name="timeout-bootstrap"></a>

**A-64 · MED · FIXED**

A-61 enabled bootstrapping for survivors. On ordinary steps, `QMixTeamController.update` gets the next
observation from the next decision. At timeout there is no next decision. Before the fix, `finish_episode` copied
`_prev_step` into both sides of the transition, including the alive mask. A last-step casualty can
therefore still contribute to the surviving team's target. The existing truncation test checks the
done flag and a mask with three survivors, so it misses a change in state.

Run this from the repository root with the default observation settings to isolate one clock timeout.

```python
import numpy as np
from scripts.train_qmix_study import ArenaSimulation, build_study_controllers, resolve_device

teams = build_study_controllers(42, resolve_device())
sim = ArenaSimulation(seed=42, controllers=teams, domain_randomization=False, load_checkpoints=False)
sim.reset_match()
sim.match_time = sim.match_variant.match_duration_seconds - 0.04
assert sim.step(0.05)
sim.finish_match()
for team in ("Team 1", "Team 2"):
    ctrl = teams[team]
    replay = ctrl.buffer
    scale = sim.match_variant.arena_size * 0.5
    final = ctrl.build_global_features(sim.build_snapshots(), scale, {}, 0).astype(np.float32)
    print(ctrl.paradigm, replay.dones[0], np.array_equal(replay.states[0], replay.next_states[0]),
          np.max(abs(final - replay.next_states[0])))
```

Both mixers returned `0.0 True 0.09528067` after the paradigm name on Windows with Python 3.10.11.
After the fix, both returned `0.0 False 0.0`. The arena encodes the final snapshot with the same feature
builder used for decisions without sampling another action. The controller tests cover movement and a
last-step casualty. The effect on win rates has not been isolated.
