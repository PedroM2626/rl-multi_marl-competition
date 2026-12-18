# Documentation index

This directory is the technical and academic record of the repository. It describes what was built,
how it was built, what was measured, what the measurements show, and — equally important — what has
**not** been established. Every numeric value in these documents was recomputed from the files that
ship with the repository or from a command executed against the current code; the derivation is
stated next to each value so it can be re-checked.

Read them in order if you want the full argument; jump directly if you only need one part.

| # | Document | Contents |
|---|----------|----------|
| 1 | [Introduction and research questions](01_introduction.md) | Problem statement, the two experiments, research questions, contributions, scope boundaries |
| 2 | [Related work](02_related_work.md) | Positioning against the MARL literature (CTDE, VDN, MAPPO, CommNet, QMIX, PPO, GAE) |
| 3 | [Arena system model](03_arena_system_model.md) | Entities, geometry, kinematics, combat resolution, swept collision detection, termination, PettingZoo ParallelEnv interface |
| 4 | [MDP formalisation](04_mdp_formalisation.md) | Observation and action spaces, feature engineering, reward function, episode structure |
| 5 | [Network architectures](05_network_architectures.md) | Layer-by-layer specification and parameter counts for all six paradigms; value factorization (VDN, QMIX) |
| 6 | [Optimisation procedure](06_optimisation_procedure.md) | PPO objective, GAE, the three update paths, hyperparameters, off-policy TD updates (VDN, QMIX), league training and PFSP |
| 7 | [Experimental protocol](07_experimental_protocol.md) | Protocol, domain randomisation, metric definitions with formulas, artefact schemas |
| 8 | [Results](08_results.md) | The replicated study (primary), historical runs, the JAX study's re-measured learning curves, power analysis, QMIX and VDN against CTDE under the study's protocol (§ 8.16) and a league-mechanics check that trains nothing (§ 8.17) |
| 9 | [Reproducibility](09_reproducibility.md) | Environment setup, commands, measured runtime and cost, artefact inventory with checksums |
| 10 | [Threats to validity](10_threats_to_validity.md) | Internal, construct, external and statistical validity — the limitations section |
| 11 | [Code audit](11_code_audit.md) | Defects found by inspection and by execution, each with a reproduction command |
| 12 | [Glossary and references](12_glossary_and_references.md) | Terminology, symbol table, bibliography |
| 13 | [Follow-up study](13_followup.md) | Corrected targets, MAPPO, league protocol, power and release checks |

[Open the offline research dashboard](dashboard.html) after downloading the HTML file.

## Where the numbers come from

Several distinct data sources exist, and they are not interchangeable:

| Source | Contents | Versioned? |
|--------|----------|------------|
| `data/metrics/summary.json` (root) | Experiment 1, one promoted study replicate | Yes |
| `ctde_arena/data/` | Experiment 2 same | Yes |
| `data/training_replicates/` | The ten checkpoint sets the round-robin is played over: one experiment-1 and one experiment-2 replicate per block, 60 files — every replicate either experiment trained. Each is stored twice since A-45: the `.pt` the published numbers were produced with, and the `.npz` the current runtime loads | Yes |
| `ctde_arena/data/mlflow_export/` | The 48 metric points actually logged to MLflow across two runs | Yes (exported) |
| `results/study/` | 10 seeds × 500 k steps per experiment, slot-rotated, held-out greedy evaluation, paired *t*-tests, Fisher-exact tests and forward power | Yes |
| `results/followup/` | Three ten-seed comparisons, six-generation league records, validation screen, pilot and dashboard curves ([chapter 13](13_followup.md)) | Yes |
| `results/study_jax/`, `results/study_v3/` | the study re-trained on the JAX runtime with every default unchanged, and again with every docs/10 remedy on (v3); 10 seeds × 500 k steps each ([§ 8.14](08_results.md#v3)) | Yes |
| `results/ablation_jax_narrow_64/`, `results/ablation_jax_wide_256/` | the two capacity arms at ten seeds on the JAX runtime, paired with `study_jax/` as their control ([§ 8.13](08_results.md#capacity-ten)) | Yes |
| `results/ablation_jax_spawn_cycle/`, `results/ablation_jax_symmetric/`, `results/readout_remedies/` | the two slot remedies one key at a time, ten seeds on the JAX runtime, and the same checkpoints re-read with the key flipped in the evaluation only ([§ 8.14](08_results.md#which-remedy)) | Yes |
| `results/cross_arena/v3_blocks.*`, `results/absolute_v3/`, `results/scripted_v3/` | the v3 checkpoints (`data/campaign_replicates/v3/`) on the round-robin, the random and the scripted scale ([§ 8.14](08_results.md#v3-pools)) | Yes |
| `results/scripted_ten/`, `results/absolute_no_dr/` | the study's ten checkpoint sets against two scripted engage-and-fire teams ([§ 8.11](08_results.md#scripted-opponents)), and the `no_dr` checkpoints against the random pool ([§ 8.13](08_results.md#no-dr-absolute)) | Yes |
| `results/study_v2/` | the same study re-measured with a decayed, ten-times-smaller alive bonus and a clock-out declared a draw ([§ 8.12](08_results.md#arena-v2)) | Yes |
| `results/cross_arena/` | 30,000 matches over ten independently trained checkpoint sets and five harness seeds (`blocks10.csv`): all six architectures on a common opponent pool, McNemar pairwise tests, the leave-one-block-out column, slot control, per-regime win rates and both stability tables. `blocks6.csv` and `blocks.csv` are the earlier six- and three-block pools, kept because the replication history in [§ 8.11](08_results.md#absolute-strength) is quoted from them and because [§ 8.12](08_results.md#arena-v2-pool)'s arena-v2 control is matched against the six-block pool at its own count. `v2_blocks.csv`, `no_dr_blocks.csv`, `narrow_64_blocks.csv` and `wide_256_blocks.csv` are the three re-measurement arms pooled the same way — ten blocks for the first two, three for the capacity arms ([§ 8.12](08_results.md#arena-v2-pool), [§ 8.13](08_results.md#no-dr-pool)); `no_dr_blocks3.csv` is that arm's superseded three-block pool, kept because § 8.13's correction is quoted from it | Yes |
| `results/ablation_no_dr/`, `results/ablation_narrow_64/`, `results/ablation_wide_256/` | three configuration ablations at 500 k steps, both experiments, each one key away from `results/study/`: `no_dr` on seeds 1-10, the capacity arms on seeds 1-3 ([§ 8.13](08_results.md#ablations)) | Yes |
| `results/absolute*/` | Each trained policy against two uniform-random teams, trained slot rotated: the floor that does not depend on who else trained, with the slot-matched null from `results/baseline/`. `absolute_ten/` is the measurement [§ 8.11](08_results.md#absolute-strength) quotes — ten checkpoint sets, the same population as the round-robin; `absolute_six/`, `absolute_blocks/` and `absolute/` are its six-, three- and one-set predecessors, kept because the replication ladder is that section's finding | Yes |

The first two rows are **one promoted replicate each** — the run closest to its experiment's study means,
selected mechanically by `promote_run.py --seed median` and described by `data/PROVENANCE.json`. They are
what `python main.py` loads and what the dashboards show; they are **not** evidence about the ranking, and
a single replicate can reverse that ranking ([§ 8.1](08_results.md#leave-one-out)). The aggregated study in
`results/study/` is the primary evidence and is what [§ Results](08_results.md) leads with. The superseded
single-seed artefacts live on under `data/historical_100k/`, produced under the heading-control defect
[A-1](11_code_audit.md#turn-control-defect) before it was fixed.

Experiment 1's artefacts were themselves only committed on 2026-09-27 — before that, root-anchored
`.gitignore` patterns excluded them while committing experiment 2's
([A-3](11_code_audit.md#versioning)).

## Conventions

* **Experiment 1** is the repository root: CTE vs DTE vs CTDE.
* **Experiment 2** is `ctde_arena/`: CTDE-VD vs CTDE-CAC vs CTDE-Comm.
* Teams are addressed as `Team 1/2/3`; the paradigm is the experiment-relative label. Team identifiers
  were renamed from Portuguese (`Equipe N`) to English on 2026-09-27; the rename touched labels only,
  never metric values ([details](09_reproducibility.md#localisation-rename)).
* "Verified" means a claim was checked by running code in this session, and the command is quoted.
* "Asserted" means the claim appears in documentation or comments but was not confirmed by execution.

## Reproducing the numbers

| Artefact | Produced by |
|---|---|
| `results/study/per_seed_metrics.csv` | `python scripts/run_study.py --steps 500000 --seeds 1,2,3,4,5,6,7,8,9,10 --jobs 20 --eval-matches 150` |
| The tables in [§ Results](08_results.md#replicated-study) | `python scripts/report_study.py` |
| [§ 8.9](08_results.md#random-baseline) untrained baselines | `python scripts/random_baseline.py --matches 300 --policy greedy` and `--policy uniform`, in each tree |
| The leave-one-out table in [§ 8.1](08_results.md#leave-one-out) | `report_study.paired_t` over the per-seed matrix with one replicate dropped |
| The `--seed median` choice in [§ 9.7](09_reproducibility.md#97-artefact-inventory) | `python scripts/promote_run.py --experiment exp1 --list` |
| [§ 9.7](09_reproducibility.md#97-artefact-inventory) artefact table | `python scripts/report_inventory.py` |
| [§ 9.6](09_reproducibility.md#96-what-is-and-is-not-reproducible) reproducibility claim | two `train_rl.py --seed 42 --steps 4000` runs into separate `ARENA_DATA_DIR`s, then compare SHA-256 of the checkpoints and `training_log.json` |
| [§ 9.1](09_reproducibility.md#verification-environment-actually-used) NumPy-version comparison | the same seeded run under NumPy 1.26.4 and 2.2.6; variant parameters match to the last digit, saved weights do not ([A-31](11_code_audit.md#the-pinned-environment-does-not-reproduce-the-recorded-runs)) |
| Coverage figures in [§ Code audit](11_code_audit.md#coverage) | `coverage run --source=src/marl_arena -m pytest tests/ -q && coverage report` |
| [§ 9.7](09_reproducibility.md#97-artefact-inventory) gameplay clips and their JSON sidecars | `python scripts/render_trailer.py --frames 240 --fps 14 --out docs/assets/gameplay_exp1.gif`, run again from `ctde_arena/` for experiment 2 |
| Documentation cross-references | `python -m pytest tests/test_docs_links.py -q` |
| [§ 8.10](08_results.md#cross-arena) cross-experiment round-robin | the fifty-run loop of [§ 9.3](09_reproducibility.md#93-commands): `run_cross_arena.py` from `ctde_arena/` for each of the ten blocks x five seeds, then `combine_cross_arena.py` and `report_cross_arena.py` from the repository root |
| The published round-robin tables themselves | `python -m pytest tests/test_docs_quote_the_pool.py -q` — recomputes every pooled, pairwise and leave-one-out cell in § 8.10 and the whole rule-control table in § 8.12 from `results/cross_arena/blocks10.json` and `v2_blocks.json`, so the document cannot drift from the report |
| [§ 8.1](08_results.md#readout-re-measured) sampled-readout re-measurement | `bash scripts/run_readout_campaign.sh` — `eval_readout.py` per tree at T = 0, 0.5 and 1 over all twenty replicates, merged into `results/readout/T*/per_seed_metrics.csv` and reported with `report_study.py --compare-to results/study` |
| [§ 8.13](08_results.md#ablations) configuration ablations | `bash scripts/run_ablation_campaign.sh`, then `python scripts/report_study.py --results-dir results/ablation_no_dr --compare-to results/study` (same for the other two arms); `python scripts/version_campaign_checkpoints.py` copies the arms' checkpoints into `data/campaign_replicates/` and writes the manifest that records each one's capacity |
| [§ 8.13](08_results.md#budget-3m) the training-budget arm | `bash scripts/run_three_million_campaign.sh` (twenty replicates at 3,000,000 steps, both trees), then `python scripts/analyse_budget.py --three-m data/runs_3m --half-m data/runs --three-m-results results/study_3m --out results/study_3m/budget_analysis.json`; the record carries the budget each side trained and the 500 k side's parity against `results/study/` |
| [§ 8.11](08_results.md#absolute-strength) absolute strength vs random opponents | `python scripts/run_absolute_eval.py --matches 150 --seeds 1,2,3 --compare-pool results/cross_arena/blocks.json`, run from `ctde_arena/` |
| [§ 9.10](09_reproducibility.md#dependency-audit) dependency audit | `python scripts/audit_dependencies.py` — one batched OSV query over the exact pins of `requirements-measured.lock.txt` (`--requirements <file> --out <record>` audits any other lock; both trees' runtime `requirements.txt` are recorded the same way and gated in CI); exits non-zero and writes nothing if the database is unreachable |

## License

MIT, in [LICENSE](../LICENSE). The grant covers this whole repository — both experiment trees, the thirteen
chapters, the versioned checkpoints under `data/training_replicates/` and `data/checkpoints/`, and every
table under `results/` — because the artefacts of a study are the part other people need to reuse, not just
the prose that reports them. Third-party dependencies keep their own licenses; nothing in either tree is a
modified copy of upstream source.
