# 1. Introduction and research questions

## 1.1 Problem

Multi-agent reinforcement learning (MARL) algorithms differ less in the loss they optimise than in
**where information is allowed to flow** — at training time, at execution time, or through an explicit
communication channel. Three axes organise the design space:

1. **Training-time centralisation.** Does the value function see the joint state of all agents, or
   only each agent's local observation?
2. **Execution-time centralisation.** Does action selection see the joint state, or only local
   observations? (This is the constraint that decides whether a policy survives deployment on
   independent robots.)
3. **Value decomposition.** Is the team value a single function of the joint state, or a structured
   sum of per-agent contributions?

The standard claim in the literature is a trade-off: centralised training reduces the variance of the
learning signal, decentralised execution is what makes a policy deployable, and value decomposition
tries to have both. Explicit communication is a fourth option that changes the *architecture* rather
than the *training regime*.

These claims are usually demonstrated on different environments, by different papers, with different
hyperparameters — which makes them hard to compare directly. This repository exists to run them
against each other **inside one engine**, with one simulator, one reward function, one observation
encoding and one PPO implementation, so that the only thing that varies is the information-flow
architecture.

## 1.2 Setting

The test bed is a 3D free-for-all battle arena: **three teams of three agents** (nine agents total)
compete in a walled, obstacle-filled arena. Each agent can move forward/backward, turn, and fire
projectiles at enemies. An agent that is hit is eliminated and takes no further action for the rest of
the match. A match ends when at most one team still has living agents, or when the duration limit is
reached. Each team is controlled by one policy network trained with PPO, and the three teams in a
match implement three different architectures — so the architectures compete directly, and the
competitive outcome is itself the measurement.

The engine is written from scratch in NumPy; the 3D rendering layer is Ursina. Training and the
simulation are decoupled: the same engine runs headless for training and drives the visual window for
inspection.

## 1.3 The two experiments

| | Experiment 1 (root) | Experiment 2 (`ctde_arena/`) |
|---|---|---|
| Question | *Which training/execution paradigm wins?* | *Within CTDE, which architecture wins?* |
| Contenders | CTE, DTE, CTDE | CTDE-VD, CTDE-CAC, CTDE-Comm |
| Axis varied | Centralisation at train and execution time | Value decomposition vs centralised critic vs learned communication |
| Reference style | — | VDN, MAPPO, CommNet |
| Extra infrastructure | — | MLflow tracking, Dockerfile |
| Versioned results | Yes | Yes |
| Replicated across seeds | **10** (500 k steps each, slot-rotated) | **10** (500 k steps each, slot-rotated) |

Experiment 2 is a self-contained fork of the same engine, not an import of it. The two trees share
most files byte-for-byte but have diverged; the divergence is catalogued in
[§ Code audit](11_code_audit.md#cross-tree-divergence) because it is a live reproducibility risk.

## 1.4 Research questions

* **RQ1.** Does centralised training with decentralised execution (CTDE) outperform fully centralised
  execution (CTE) and fully decentralised actor-critic (DTE) in this arena, under matched
  hyperparameters and a fixed step budget?
* **RQ2.** Among CTDE variants, does a decomposed value function (VD), a centralised actor-critic
  critic (CAC), or an explicit differentiable communication channel (Comm) yield the highest win rate?
* **RQ3.** Is the observed ranking stable — across seeds, across training length, and across the
  match-to-match variance of the arena?
* **RQ4.** Do the two experiments' win rates belong on one scale? They were measured in separate campaigns
  against separate opponents, so this is asked as a measurement rather than assumed: [§ 8.10](08_results.md#cross-arena)
  plays all six arms against common opponents.
* **RQ5.** Is any arm strong in absolute terms, rather than stronger than its three co-adapting rivals?
  [§ 8.11](08_results.md#absolute-strength) answers it against a fixed pool of uniform-random opponents,
  with a null matched slot by slot.

RQ1 and RQ2 are answered in [§ Results](08_results.md#replicated-study) from a ten-seed, 500 000-step
replicated study with held-out greedy evaluation and the paradigm-to-slot assignment rotated by seed. RQ3 is answered in two parts: **stability across seeds
and across the arena's match-to-match variance is measured**, and the per-seed spread is reported rather
than pooled away; **stability across training length is only partially addressed**, because the budget is
500 k steps rather than the 3 M the code defaults to, so a paradigm still improving at the end of the run is
reported as "not yet settled" rather than "no".

The repository previously answered these questions from a single 100 k-step run per experiment, measured
during training. That evidence is retained and labelled historical in chapter 8, and the reasons it should
not be relied on are set out in [§ Threats to validity](10_threats_to_validity.md).

## 1.5 Contributions

1. A self-contained, dependency-light MARL arena (NumPy physics + PPO, no external RL framework) in
   which six distinct information-flow architectures share one simulator, one reward and one
   observation encoding.
2. A from-scratch implementation of all six architectures in 1,438 lines of model and training code
   (`rl/`, `controllers/`, `models.py`; 1,234 excluding blank lines), including a swept-AABB projectile
   collision solver whose geometry is verified against hand-computed entry parameters, including a step
   long enough to tunnel a barrier
   ([§ Collision detection](03_arena_system_model.md#343-collision-detection), `tests/test_collision.py`).
3. **A replicated, held-out study of both experiments — 10 seeds each, 500 000 steps, slot-rotated — that
   does not reproduce the single-seed conclusions the repository originally shipped, in either experiment.**
   The ordering reverses, no seed-level comparison reaches significance, and one replicate out of thirty
   paradigm-slots is enough to flip which architecture is reported as the winner
   ([§ 8.1](08_results.md#replicated-study)).
4. **A cross-experiment round-robin placing all six architectures on one common opponent pool** — 30,000
   slot-balanced matches over ten independently trained checkpoint sets (every replicate either experiment
   produced) and five harness seeds, each policy
   driven by the code of the tree that trained it. It yields the repository's only differences that survive
   multiplicity correction (four pairs, all four putting learned communication above another arm, three of
   them still significant with any one checkpoint set left
   out), and its first 600-match single-checkpoint run reached the opposite verdict on both the ranking and
   the separations — which is the case for replicating an *evaluation*, in both dimensions, not only a
   training run ([§ 8.10](08_results.md#cross-arena)). All 60 have since been replayed under
   the arena-v2 termination rule at the same ten blocks, where the top of the ordering holds, the bottom
   swaps between CTE and DTE, and *more* pairs separate; and the
   no_dr arm's 18 networks have been played against the same pool, where the ordering does break — the two
   variations the table's own caveats asked for, at their own replication counts ([§ 8.12](08_results.md#arena-v2-pool),
   [§ 8.13](08_results.md#no-dr-pool)).
5. **Evidence that the headline readout is not the trained policy.** Greedy held-out win rate has 2.5× the
   spread of the sampled policy it summarises (SD 0.177 vs 0.072) and preserves its within-replicate ranking
   in only 35.6 % of comparable pairs ([§ Readout](08_results.md#readout-divergence)). The readout is now
   configuration rather than an assumption — `EVAL_TEMPERATURE`, with a harness that re-plays a frozen
   checkpoint under either rule on the same match streams — so the gap is measurable directly rather than
   inferred from training-time traces.
6. Measurement of the test bed's own bias: one of the three spawn positions wins 49 % of matches against
   22 % and 26 % for the other two, for every architecture
   ([A-32](11_code_audit.md#the-arena-spawn-geometry-is-not-symmetric)).
7. Versioned training artefacts for **both** experiments — promoted policies, per-match metric CSVs,
   aggregate summaries, dashboards, `PROVENANCE.json` recording how each replicate was chosen, the study and
   round-robin aggregates under `results/`, and the exact set of points that reached MLflow.
8. Bit-for-bit reproducibility of training, verified by hashing checkpoints from repeated seeded runs
   rather than asserted ([§ 9.6](09_reproducibility.md#96-what-is-and-is-not-reproducible)) — together with
   the measurement showing that a NumPy major-version change destroys it for training outcomes
   ([A-31](11_code_audit.md#the-pinned-environment-does-not-reproduce-the-recorded-runs)).
9. A written account of what the implementation *actually computes*, as opposed to what the architecture
   names conventionally imply — 48 audited findings, several of which are the reason the results changed on
   re-measurement ([§ Optimisation procedure](06_optimisation_procedure.md#65-what-the-implementation-does-not-do)
   and [§ Code audit](11_code_audit.md)). This is the part that constrains how the results may be read.

## 1.6 Scope boundaries

Out of scope, deliberately or as unfinished work:

* ~~No evaluation against a fixed pool of opponents.~~ **Closed for the two pools that were cheap**: the
  cross-experiment round-robin ([§ 8.10](08_results.md#cross-arena)) evaluates all six arms against common
  *trained* opponents, and [§ 8.11](08_results.md#absolute-strength) evaluates each against a fixed pool of
  uniform-random ones, and over three training replicates the two orderings agree almost perfectly
  (Spearman +0.94). Still open: no
  scripted or human opponents, no pool beyond these six policies, no other game, and **training** remains
  three arms co-adapting inside one run, so the co-adaptation confound is removed at measurement time only.
* ~~No absolute reference point.~~ **Partly closed** by the random-pool floor of
  [§ 8.11](08_results.md#absolute-strength). What that does *not* buy is comparability with the literature:
  uniform-random play in this arena is not any published baseline, and the benchmark itself is local.
* ~~No ablation of domain randomisation, reward coefficients, or network width.~~ **Closed**: the reward
  and termination keys are varied by [§ 8.12](08_results.md#arena-v2) and domain randomisation and network
  width by [§ 8.13](08_results.md#ablations). What those two sections establish is that this is not a
  neutral backdrop -- one key reorders both experiments -- and the ablated configurations have not been
  re-measured through the common-opponent or random-pool instruments.
* Respawn was removed from the configuration rather than left inert, so there is no respawn setting to
  mistake for a working one ([§ Code audit](11_code_audit.md#dead-configuration)).
* No recurrent policies, no opponent modelling, and no trained self-play league. Teams train concurrently against
  each other's moving policies, which is a non-stationary environment none of the three algorithms
  accounts for. (`rl/league.py` holds the rating and matchmaking machinery of a league, but no league has been
  trained with it; [§ 8.17](08_results.md#league-benchmark).)
* The 3D renderer is for human inspection only; no measurement reported here depends on it.

## 1.7 Reading note

[§ Results](08_results.md) carries two bodies of evidence. The **replicated study** — ten seeds per
experiment at 500 k steps, with held-out greedy evaluation of the final policies and the paradigm-to-slot
assignment rotated across seeds — is the primary result
and is what the conclusions should be drawn from. The **historical single-seed runs** at 100 k steps are
reported alongside it because they are what the repository originally shipped, but they were produced
under a defective heading controller
([A-1, now fixed](11_code_audit.md#turn-control-defect)) and with no replication, so they are a record of
what was measured, not evidence for a claim. Read the audit before citing either.
