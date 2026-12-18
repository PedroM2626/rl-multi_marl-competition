# 12. Glossary, symbols and references

## 12.1 Terminology

| Term | Meaning in this repository |
|---|---|
| **Arm** | One architecture under comparison. The original six are CTE, DTE, CTDE, CTDE-VD, CTDE-CAC and CTDE-Comm. Follow-up studies add QMIX, VDN and MAPPO. |
| **MAPPO** | The local variant uses a shared actor, a centralised critic, team-summed rewards and per-agent GAE. |
| **QMIX and VDN** | Off-policy methods that combine agent action values with a learned monotone mixer or a sum, respectively. |
| **Founder** | A main policy at initialisation. The [league evaluation](13_followup.md#league) freezes the other two founders when testing a learner. |
| **Team** | The slot an arm occupies in a match: `Team 1`, `Team 2`, `Team 3`. Renamed from `Equipe N` on 2026-09-27 ([provenance](09_reproducibility.md#localisation-rename)). |
| **Paradigm** | Synonym for arm as stored in the `paradigm` column of every artefact. |
| **Match** | One episode, terminated by wipeout or duration. The unit of a PPO update. |
| **Recorded match** | A match written to the CSVs — every 10 matches in the default training entry point and every 100 by default in `run_experiment.py`. |
| **Cumulative match** | Any match played; the denominator behind `summary.json`. |
| **Variant** | One geometry/physics configuration. Fixed for evaluation, sampled per match during training. |
| **Waypoint action** | The 8-element discrete action: one of four target roles × a shoot bit. Movement and aiming are executed by a hand-written controller on top of it. |
| **Slot vector** | One-hot encoding of which of a team's three agents is acting, used by CTE and CTDE-Comm. |
| **Global observation** | The 45-float concatenation of per-agent \([p_x, p_z, \sin\theta, \cos\theta, \mathbb{1}_{\text{alive}}]\) for all nine agents. |
| **Local observation** | The 9-float per-agent vector of [§ 4.1](04_mdp_formalisation.md#41-local-observation-o_i). |
| **Wipeout** | A match ending because at most one team has living agents. |
| **Timeout match** | One that reaches the 90 s clock with more than one team alive. Under the committed rule the most-alive team is awarded the win; under arena v2 it is a draw ([§ 8.12](08_results.md#arena-v2)). |
| **Training block** | One experiment-1 replicate paired with one experiment-2 replicate, giving one checkpoint per architecture. The round-robin is played over all ten the study produced; spread across blocks is training variance, spread across harness seeds is evaluation variance. |
| **Harness seed** | The seed of a round-robin *match stream*, not of any policy. Five independent streams are played over the same checkpoints. |
| **Discordant counts (McNemar)** | The two kinds of meeting where one arm won and the other did not. McNemar's exact test compares their counts, which is paired by construction and so survives the negative coupling between the three rows of one match. |
| **Leave-one-block-out** | Re-running a corrected-significant comparison on the subset excluding each training block in turn. A pair that loses its threshold in any one subset is *fragile*: one set of checkpoints carried it. |
| **Matched null** | The chance level for an evaluation, taken from the instrument's own geometry rather than from symmetry: three mutually random teams split 0.257 / 0.270 / 0.463 by spawn slot, so a slot-rotated arm's null is 0.3300, not 1/3. |
| **Scope mismatch** | Comparing statistics computed over different replication counts — one checkpoint set's absolute ranks against three sets' pooled peer ranks, for instance. It produced this repository's most wrong published number ([§ 8.11](08_results.md#absolute-strength)). |
| **Arena v2** | The re-measurement configuration: `REWARD_ALIVE_BONUS=0.0015` with a 30 s decay half-life and `TERMINATION_CAP_AWARDS_WIN=false`. Not the committed arena — the defaults are still the v1 constants. |
| **Readout** | How an action is chosen from the policy's logits at evaluation time. `EVAL_TEMPERATURE=0` is argmax, the readout of every headline table here; a positive value samples the softmax at that temperature. All sixty arm-replicate cells have been replayed under both, and the two order the same weights differently ([§ 8.1](08_results.md#readout-re-measured)). |
| **Alive life** | A team's firing time in one match: three agents, each accruing `agent.survival_time` only while it is standing, so alive life is `3 x mean_survival_seconds`. Shots per alive-second is the ratio that separates "this arm fires less" from "this arm dies sooner" ([§ 8.1](08_results.md#firing-rate)). |
| **Ablation arm** | One re-training of a study campaign differing by exactly one configuration key: `no_dr`, `narrow_64`, `wide_256` ([§ 8.13](08_results.md#ablations)). |
| **Campaign set** | An arm's versioned checkpoints under `data/campaign_replicates/<arm>/`, with `MANIFEST.json` recording its override, hidden width read out of the weights, and a hash per file. Played by `--campaign <arm>`, which refuses a set the running `RL_HIDDEN_DIM` cannot load. |

## 12.2 Symbols

| Symbol | Definition | Where |
|---|---|---|
| \(o_i\) | 9-dim local observation of agent \(i\) | [§ 4.1](04_mdp_formalisation.md#41-local-observation-o_i) |
| \(s\) | 45-dim global observation | [§ 4.2](04_mdp_formalisation.md#42-global-observation-s) |
| \(a\) | Action index in \(\{0,\dots,7\}\) | [§ 4.3](04_mdp_formalisation.md#43-action-space) |
| \(\pi_\theta\) | Stochastic categorical policy | [§ 6.1](06_optimisation_procedure.md#61-objective) |
| \(V_\phi(s)\) | Critic value estimate | [§ 5.3](05_network_architectures.md#centralizedcriticnetwork) |
| \(r_i(t)\) | Reward of agent \(i\) at step \(t\) | [§ 4.4](04_mdp_formalisation.md#44-reward) |
| \(\gamma\) | Discount factor, 0.99 | [§ 6.7](06_optimisation_procedure.md#67-hyperparameters-as-trained) |
| \(\lambda\) | GAE trace coefficient, 0.95 | [§ 6.2](06_optimisation_procedure.md#62-advantage-estimation) |
| \(\epsilon\) | PPO clip range, 0.2 | [§ 6.1](06_optimisation_procedure.md#61-objective) |
| \(c_v,\ c_H\) | Value and entropy loss coefficients, 0.5 / 0.01 | [§ 6.1](06_optimisation_procedure.md#61-objective) |
| \(\hat A_t\) | Normalised GAE advantage | [§ 6.2](06_optimisation_procedure.md#62-advantage-estimation) |
| \(\hat f(\theta)\) | Forward unit vector from heading | [§ 3.2](03_arena_system_model.md#32-kinematics) |
| \(L\) | Arena side length | [§ 3.1](03_arena_system_model.md#31-entities-and-geometry) |
| \(W, E, H, X, S, M\) | Wins, eliminations, hits, misses, survival sum, matches played | [§ 7.4](07_experimental_protocol.md#74-metric-definitions) |
| \(m_k,\ c_i\) | CommNet message and pooled channel | [§ 5.5](05_network_architectures.md#commactornetwork) |

## 12.3 Module map

| Path | Responsibility | Documented in |
|---|---|---|
| `main.py` | Ursina 3D front end; loads checkpoints, runs the visual loop, records metrics per match | [A-23](11_code_audit.md#renderer-timestep) |
| `scripts/train_rl.py` | Headless training loop, checkpoint and log cadence; MLflow in experiment 2 | [§ 7.2](07_experimental_protocol.md#72-procedure) |
| `scripts/plot_metrics.py` | Standalone summary → CSV/PNG using pandas | [A-22](11_code_audit.md#missing-dependency) |
| `src/marl_arena/config.py` | Frozen dataclass reading every tunable from `.env`; creates the data directories | [§ 6.7](06_optimisation_procedure.md#67-hyperparameters-as-trained) |
| `src/marl_arena/models.py` | Dataclasses: snapshots, `TeamMetrics.as_summary`, `MatchResult` | [§ 7.4](07_experimental_protocol.md#74-metric-definitions) |
| `src/marl_arena/systems/match_variant.py` | `TEAM_NAMES`, `PARADIGM_CYCLE`, `team_meta(rotation)`, obstacle specs, fixed and randomised variant sampling | [§ 3.6](03_arena_system_model.md#36-match-variants-and-domain-randomisation) |
| `src/marl_arena/systems/simulation.py` | The engine: kinematics, combat, collision, termination, trajectory recording | chapters 3 and 4 |
| `src/marl_arena/systems/metrics.py` | CSV append with schema rotation, `summary.json`, dashboard trigger | [§ 7.5](07_experimental_protocol.md#75-artefact-schemas) |
| `src/marl_arena/systems/plotting.py` | Cumulative four-panel comparison from the team CSV | [A-19](11_code_audit.md#plot-filter) |
| `src/marl_arena/controllers/base.py` | Feature builders, waypoint heuristics, `angle_to_target` | [A-1](11_code_audit.md#turn-control-defect) |
| `src/marl_arena/controllers/rl_controller.py` | One `RLTeamController` per team: network construction, action dispatch, rollout recording, episode finish | chapters 5 and 6 |
| `src/marl_arena/rl/networks.py` | The five live network classes plus two empty aliases | chapter 5 |
| `src/marl_arena/rl/buffer.py` | `RolloutStep`, `RolloutBuffer`, GAE, tensor conversion | [§ 6.2](06_optimisation_procedure.md#62-advantage-estimation) |
| `src/marl_arena/rl/ppo.py` | `PPOTrainer` and the four update paths | [§ 6.4](06_optimisation_procedure.md#64-the-three-update-paths) |
| `src/marl_arena/rl/actions.py` | Action parsing, decision materialisation, checkpoint I/O | [A-25](11_code_audit.md#unsafe-checkpoint-load) |
| `src/marl_arena/ui/dashboard.py` | Builds the in-game overlay string | — |
| `scripts/run_study.py` | Fans replicates out across both trees, collects every `run_summary.json`, writes a campaign aggregate; `--collect-only` rebuilds an aggregate without retraining | [A-35](11_code_audit.md#the-study-collector-read-only-one-of-the-two-trees) |
| `scripts/report_study.py` | Study tables, paired *t*, Fisher tests, forward power, shots per alive-second; `--results-dir` and `--compare-to` for re-measurements and ablation arms | § 8.1, § 8.12, § 8.13 |
| `scripts/run_cross_arena.py` | The round-robin: six architectures over all 20 triples with slot rotation; `--exp1-replicate/--exp2-replicate` select a training block, `--campaign <arm>` an ablation set behind the capacity guard | § 8.10, § 8.13 |
| `scripts/version_campaign_checkpoints.py` | Copies the ablation arms into `data/campaign_replicates/`, deriving which seeds each arm covers from its own scratch, and writes the manifest that reads each set's hidden width out of its weights as `.npz`; `--check` re-verifies hashes and bytes | § 8.13, § 9.7 |
| `scripts/convert_torch_checkpoints.py` | The one-time migration the runtime swap needed: walks every archive root in both trees, writes a `.npz` beside each committed `.pt`, and re-reads what it wrote to prove the arrays are identical; `--check` verifies the pairing and writes nothing. Torch is imported here and nowhere else that runs routinely | A-45, § 9.6 |
| `scripts/parity_probe.py` | Prints one fixed observation's logits under the Torch `.pt` (`--kind torch`) and the converted JAX `.npz` (`--kind jax`) so the two runtimes' forward passes can be diffed; the instrument behind A-45's max-&#124;Δ logit&#124; table | A-45, § 9.6 |
| `scripts/benchmark_runtime.py` | Paired throughput measurement of the batched JAX path against the Rust core and the Python fallback, with warm-up steps excluded from the timed window | A-44, A-45, A-46 |
| `native/arena_core/` | The Rust/PyO3 implementation of movement and swept collisions, built with maturin and imported optionally; when it is absent the Python path in `systems/simulation.py` is used, and `tests/test_native_parity.py` is what says the two agree | A-45, § 9.7 |
| `scripts/version_training_replicates.py` | Versions further study blocks into `data/training_replicates/`, resolving each replicate from the git-ignored scratch in whichever tree holds it | § 8.10, § 9.7 |
| `scripts/run_pool_v2_campaign.sh` | Replays the round-robin twice over: the committed checkpoints under the arena-v2 rule, then the `no_dr` arm's checkpoints under the committed rule | § 8.12, § 8.13, § 9.5 |
| `scripts/run_ten_block_campaign.sh` | Queued the four remaining blocks behind the pool campaign and re-pooled all fifty run directories, refusing to merge an incomplete set | § 8.10, § 9.3 |
| `scripts/run_pool_v2_ten_block.sh` | The same extension for the arena-v2 arm, chained behind the readout campaign, so the rule control is measured over ten blocks like the table it is compared against | § 8.12, § 9.3 |
| `scripts/run_capacity_pool_campaign.sh` | Plays the `narrow_64` and `wide_256` arms on the common opponent pool, deriving each arm's `RL_HIDDEN_DIM` from the manifest so the capacity guard cannot be bypassed by a typo | § 8.13, § 9.3, docs/10 § 10.1 |
| `scripts/analyse_traces.py` | Joins the re-trained replicates' KL / entropy / value-loss traces to the published per-replicate reads, at both the cell and the run unit, and records the hash and rate controls the analysis depends on | § 8.1, docs/11 item 4 |
| `scripts/run_traces_campaign.sh` | Re-trains the twenty replicates so the study has an optimiser trace, then correlates KL, entropy and value loss with what the held-out readout measured | § 8.1, docs/11 item 4 |
| `scripts/run_no_dr_extension.sh` | Trains the `no_dr` arm to ten seeds and replays it on the common pool at the headline's replication count | § 8.13, § 9.3 |
| `scripts/run_absolute_ten_block.sh` | Re-measures absolute strength over all ten blocks against the ten-block peer pool, at the cell size the six-set artefact used | § 8.11, § 9.3 |
| `scripts/eval_readout.py` | Re-plays a replicate's checkpoints under the sampled readout at a fixed temperature, or under the published argmax at `--temperature 0`, in the study's own held-out protocol; emits the `per_seed_metrics.csv` schema | § 8.1, § 7.6, § 9.3 |
| `scripts/eval_regimes.py` | Re-plays the study's held-out protocol over the **versioned** replicates, recording one row per team per match including the duration the original runs never wrote — the instrument that closed audit item 8's study half | § 8.1, § 9.3 |
| `scripts/report_regimes.py` | Derives the by-regime win-rate split of § 8.1 from the replayed rows, gated by the published-win-rate control, and writes `results/study/regime_split.json` | § 8.1, § 9.3 |
| `scripts/run_regime_split.sh` | Plays both trees' regime replays, merges the 9,000 rows and runs the report; pins the repository runtime and refuses any other interpreter | § 8.1, § 9.5 |
| `scripts/run_readout_campaign.sh` | Queues the three readout arms over both experiments and merges them for `report_study.py --compare-to` | § 8.1, § 9.3 |
| `scripts/audit_dependencies.py` | Asks OSV about each exact pin of the measured lock and writes `results/dependency_audit.json`; both trees' runtime `requirements.txt` are recorded the same way (`results/dependency_audit_runtime.json`, gated in CI); refuses to write a verdict it could not fetch; `--verify-record` is the offline CI gate | § 9.10, [A-37](11_code_audit.md#the-measured-environment-carries-a-critical-advisory-that-cannot-be-patched-without-invalidating-it), [A-48](11_code_audit.md#the-runtime-that-replaced-the-measured-lock-was-never-dependency-audited) |
| `.github/workflows/tests.yml` | Both suites and coverage; tree parity, documentation links, inventory and round-robin re-derivation, campaign-script syntax, audit coverage | § 9.4 |
| `scripts/combine_cross_arena.py` | Merges round-robin run directories, stamping each row with its block and harness seed and refusing mismatched schemas | § 8.10 |
| `scripts/report_cross_arena.py` | McNemar exact tests, leave-one-block-out, slot and regime controls, both stability tables | § 8.10 |
| `scripts/run_absolute_eval.py` | Absolute strength against a uniform-random pool, with the matched null and the two-scale agreement; `--report-only` re-derives a summary from its own CSV, `--campaign <arm>` plays an ablation set | § 8.11, § 8.13 |
| `scripts/random_baseline.py` | Untrained reference points in greedy and uniform modes; the uniform run supplies the slot-matched null | § 8.9, § 8.11 |
| `scripts/promote_run.py` | Mechanically chooses and copies the shipped replicate (`--seed median`) | § 9.7 |
| `scripts/report_inventory.py` | Regenerates the § 9.7 artefact table from `git ls-files` and live SHA-256 | § 9.7 |
| `scripts/render_trailer.py` | Offscreen Ursina capture of a trained match, with the per-frame evidence JSON beside each clip | § 9.7 |
| `scripts/run_arena_v2_campaign.sh` | Queues the v2 re-measurement behind whatever is already running | § 8.12 |
| `scripts/run_ablation_campaign.sh` | Queues the three one-key ablations behind the v2 campaign | § 8.13 |
| `scripts/run_six_block_campaign.sh` | Replays the round-robin over six blocks, with the two guards that abort a silent no-op | § 9.3 |

## References

Only works cited in this documentation set. ArXiv identifiers are given where the preprint is the
conventionally cited version. The bibliographic details below were written from knowledge of the
literature rather than verified against the publishers during this session; they should be checked
before being quoted in a formal publication.

**Policy optimisation and advantage estimation**

* Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). *Proximal Policy Optimization
  Algorithms*. arXiv:1707.06347.
* Schulman, J., Moritz, P., Levine, S., Jordan, M. I., Abbeel, P. (2016). *High-Dimensional Continuous
  Control Using Generalized Advantage Estimation*. ICLR. arXiv:1506.02438.
* Schulman, J., Levine, S., Abbeel, P., Jordan, M. I., Moritz, P. (2015). *Trust Region Policy
  Optimization*. ICML. arXiv:1502.05477.
* Mnih, V., Badia, A. P., Mirza, M. et al. (2016). *Asynchronous Methods for Deep Reinforcement
  Learning* (A3C). ICML. arXiv:1602.01545.
* Pascanu, R., Mikolov, T., Bengio, Y. (2013). *On the difficulty of training recurrent neural
  networks* — the standard analysis behind gradient-norm clipping. ICML.

**Multi-agent paradigms**

* Lowe, M., Wu, Y., Tamar, A., Harl, J., Abbeel, P., Levine, I. (2017). *Multi-Agent Actor-Critic for
  Mixed Cooperative-Competitive Environments* (MADDPG). NeurIPS. arXiv:1706.02268.
* Yu, C., Velu, A., Vinitsky, E., Gao, J., Wang, Y., Wu, Y. (2022). *The Surprising
  Effectiveness of PPO in Cooperative, Multi-Agent Games* (MAPPO). NeurIPS. arXiv:2103.01955.
* Papoudakis, G., Christianos, F., Albrecht, S. V. (2021). *Cooperative Multi-Agent
  Reinforcement Learning: The Centralized Training with Decentralized Execution Paradigm — A Short
  Survey*. arXiv:2103.04932.
* Bernstein, D. S., Givan, R., Immerman, N., Zilberstein, D. (2002). *The Complexity of Decentralized
  Control of Markov Decision Processes*. Mathematics of Operations Research 27(4), 817–840.
* Oliehoek, F. A., Amato, C. (2016). *A Concise Introduction to Decentralized POMDPs*. Springer.
* Tan, M. (1993). *Multi-Agent Reinforcement Learning: Independent vs. Cooperative Agents*. ICML.
* de Witt, C. S. et al. (2020). *Is Independent Learning
  All You Need in the StarCraft Multi-Agent Challenge?* arXiv:2011.09533.
* Hernandez-Leal, P., Kartal, B., Taylor, M. E. (2019). *A survey and critique of multiagent deep
  reinforcement learning*. Autonomous Agents and Multi-Agent Systems 33. arXiv:1807.05875.

**Value decomposition**

* Sunehag, P., Lever, G., Gruslys, A. et al. (2018). *Value-Decomposition Networks For Cooperative
  Multi-Agent Learning*. AAMAS. arXiv:1706.05296.
* Rashid, T., Samvelyan, M., de Witt, C. S., Farquhar, G., Foerster, J., Whiteson, S. (2018). *QMIX:
  Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning*. ICML.
  arXiv:1803.11485.
* Wang, T., Yuan, J., Ren, X., Lin, W., Zhang, J. (2020). *QTRAN: Learning to Factorize with
  Transformation for Cooperative Multi-Agent Reinforcement Learning*. ICML. arXiv:1902.09405.
* Foerster, J., Farquhar, G., Afouras, T., Nardelli, N., Whiteson, S. (2018). *Counterfactual
  Multi-Agent Policy Gradients* (COMA). AAAI. arXiv:1705.08926.

**Learned communication**

* Sukhbaatar, S., Szlam, A., Fergus, R. (2016). *Learning Multiagent Communication with Backpropagation*
  (CommNet). NeurIPS. arXiv:1605.07736.
* Foerster, J., Assael, I. A., de Freitas, N., Abbeel, D. (2016). *Learning to Communicate with Deep
  Multi-Agent Reinforcement Learning* (DIAL). NeurIPS. arXiv:1605.06607.

**Benchmarks**

* Samvelyan, M., Rashid, T., de Witt, C. S. et al. (2019). *The StarCraft Multi-Agent Challenge*.
  AAMAS. arXiv:1902.09083.

**Domain randomisation**

* Tobin, J., Fong, R., Schneider, J., Zaremba, W. (2017). *Domain randomization for transferring deep
  neural networks from simulation to the real world*. IROS. arXiv:1703.06907.
* Peng, X. B., Andrychowicz, M., Zaremba, W., Abbeel, P. (2018). *Sim-to-Real Transfer of Robotic
  Control with Dynamics Randomization*. ICRA. arXiv:1710.06537.

**Exploration in multi-agent settings**

* Mahajan, A., Rashid, T., Samvelyan, M., Whiteson, S. (2019). *MAVEN: Multi-Agent Variational
  Exploration*. NeurIPS. arXiv:1907.04543.
