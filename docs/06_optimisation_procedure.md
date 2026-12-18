# 6. Optimisation procedure

Source: `src/marl_arena/rl/ppo.py`, `src/marl_arena/rl/buffer.py`,
`src/marl_arena/controllers/rl_controller.py::finish_episode`.

The current implementation evaluates the same PPO objective with JAX and compiles each actor/critic
minibatch update with `jax.jit`; optimizer moments are JAX pytrees and network initialization uses
explicit JAX keys. The controller samples actions with a seeded NumPy generator to avoid small per-agent
JAX dispatches on CPU. The reported study tables were produced by the earlier PyTorch runtime. The current
JAX update path has been smoke-tested for all six paradigms, while the full replication campaign remains
to be measured.

## 6.1 Objective

Each team owns one `PPOTrainer` and one Adam optimizer over the concatenation of its actor and critic
parameters. Per minibatch:

\[
\mathcal{L} = \mathcal{L}^{\text{policy}}_{\text{clip}}
+ c_v\,\mathcal{L}^{\text{value}}
- c_H\,\mathbb{E}[\mathcal{H}[\pi]]
\qquad c_v = 0.5,\ c_H = 0.01
\]

with the standard two-sided PPO surrogate
([Schulman et al., 2017](12_glossary_and_references.md#references)):

\[
\mathcal{L}^{\text{policy}}_{\text{clip}}
= -\,\mathbb{E}\!\left[\min\!\bigl(r_t \hat{A}_t,\ \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\bigr)\right],
\qquad r_t = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{\text{old}}}(a_t \mid o_t)},\ \epsilon = 0.2 .
\]

\(\mathcal{L}^{\text{value}}\) is the plain MSE between the critic output and the GAE return. Gradients
are clipped to a global norm of 0.5 after the backward pass.

## 6.2 Advantage estimation

`RolloutBuffer.compute_returns(gamma, gae_lambda, last_value)` implements GAE
([Schulman et al., 2016](12_glossary_and_references.md#references)) over the flat buffer:

```python
values = [step.value for step in steps] + [last_value]
for t in reversed(range(len(steps))):
    mask  = 1 - done[t]
    delta = reward[t] + gamma * values[t+1] * mask - values[t]
    A[t]  = delta + gamma * gae_lambda * mask * A[t+1]
returns = A + values[:-1]
```

then normalises: \(\hat A \leftarrow (\hat A - \mu)/(\sigma + 10^{-8})\).

\(\gamma = 0.99\), \(\lambda = 0.95\).

### The buffer is not a trajectory

This is the central methodological caveat of the implementation, and it is worth being explicit about.
`RolloutBuffer` accumulates one row per **(decision step, agent)** pair of a single team, in the order
the agents were processed. GAE is then applied along that flat list, so the term
\(\text{values}[t+1]\) used to compute agent \(i\)'s advantage at step \(t\) is the value estimate of
**whichever row happens to follow it** — typically a *different agent* at the same step, or the same
agent one step later.

Measured on one 859-step match of Experiment 1:

| Team | Paradigm | Buffer rows |
|---|---|---:|
| Team 1 | CTE | 1,157 |
| Team 2 | DTE | 122 |
| Team 3 | CTDE | 952 |

Rows are ordered `step-major` (all alive agents of a step, then the next step). With three agents,
roughly two thirds of the \(\delta_t \to A_{t+1}\) links in the recursion cross an agent boundary
rather than a time boundary. The result is not a valid single-agent GAE estimate; it behaves more like
a batch advantage estimator with an arbitrary sequential chaining, and the chaining order is a function
of who was alive.

Two further consequences:

* **Buffer size is proportional to survival.** Team 2's 122 rows against Team 1's 1,157 is not a
  difference in how much it acted — it is a difference in how long its agents lived. The arm that dies
  early receives proportionally fewer gradient updates per match. Since survival is close to the
  outcome being measured, **training signal volume is confounded with performance**, and the
  confound runs in the direction of rewarding whoever is already winning.
* **A single-row buffer is benign.** \(\sigma\) of a one-element advantage array is 0.0, but the
  numerator is also 0, so normalisation yields `[0.]` rather than an overflow. Verified:
  `np.std([0.7]) == 0.0` and `(a - a.mean())/(a.std()+1e-8) == [0.]`.

## 6.3 Update schedule

There is no fixed rollout length. The sequence is:

```
match begins → every step appends rows to each team's buffer
             → step() returns True (terminal)
             → finish_match() → finish_rl_episode(controllers)
             → per controller: bootstrap last_value, run PPO update, clear buffer
             → reset_match()
```

so **one PPO update per match**, over a batch whose size varies by two orders of magnitude between
matches and between teams, followed by `buffer.clear()`. Data is never reused across matches: there is
no replay buffer, so the algorithm is strictly on-policy-within-a-match.

`last_value` for bootstrapping is taken from the **last row of the buffer** — i.e. from the last agent
that acted in the last step — and applied as the terminal value for the whole chain.

`ppo_epochs = 4` passes over the buffer, shuffled with `np.random.shuffle`, minibatch size 256. The
shuffle uses a `numpy.random.Generator` owned by the rollout buffer and seeded from the controller's
seed, so a run is reproducible end to end ([A-8](11_code_audit.md#unseeded-minibatch-shuffle)).

## 6.4 The three update paths

| Path | Actor input | Critic input | Used by |
|---|---|---|---|
| `update_actor_critic` | \(o_i\) (9) | none — the actor's own value head | DTE |
| `update_ctde` | \(o_i\) (9) | \(s\) (45) | CTDE, CTDE-CAC |
| `update_cte` | \([s, \text{slot}]\) (48) | \(s\) (45) | CTE |
| `update_ctde_vd` | — delegates verbatim to `update_ctde` — | | CTDE-VD |
| `update_ctde_comm` | team obs (27) + slot (3) | \(s\) (45) | CTDE-Comm |

Two things follow. First, **`update_ctde_vd` is a one-line alias**:

```python
def update_ctde_vd(self, actor, critic, buffer, last_value, gamma, gae_lambda):
    return self.update_ctde(actor, critic, buffer, last_value, gamma, gae_lambda)
```

so the entire difference between the VD and CAC arms in Experiment 2 is the critic's `forward`
function. That makes Experiment 2's VD-vs-CAC contrast a clean architectural comparison at the level of
the value network — and, given the capacity difference of
[§ 5.4](05_network_architectures.md#valuedecompositioncriticnetwork),
not a clean one at the level of capacity.

Second, `update_ctde_comm` is a near-copy of `update_ctde` with the extra slot tensor. The three paths
share 95 % of their code; the duplication is a maintenance hazard that has already produced a divergence
between the two trees ([§ Code audit](11_code_audit.md#cross-tree-divergence)).

## 6.5 What the implementation does not do

Each of these is a standard PPO ingredient that the naming of the code suggests but the code leaves out.
They are listed because they bound what the results can be read as; two of the nine have since been
closed, and the row says so rather than quietly dropping them.

| Omitted | Where it would matter | Evidence |
|---|---|---|
| **KL early stopping** | With 4 epochs over a variable-size batch and no KL guard, a short match (122 rows → one minibatch) and a long match (1,157 rows → five minibatches) get very different effective step counts | `approx_kl` is now **measured** and logged ([A-14](11_code_audit.md#approx-kl-placeholder)), but nothing acts on it: no epoch breaks early and no update is skipped on a KL spike. That mattered enough to test: one replicate behaves normally during training and fires 3.8 shots per match held out ([§ 8.1](08_results.md#leave-one-out)). The study was re-trained with the trace in place and the answer is that the trace would not have said anything — the collapsed run sits mid-field in its own entropy and KL, and no correlation between the optimiser's statistics and the held-out read survives correction or a change of unit to the run ([§ 8.1](08_results.md#traces-measured)). The guard is still worth having for a different reason: nothing acts on it, so a run that diverges is only discoverable afterwards. |
| **Value-function clipping** | Deviation from MAPPO practice. Measured returns in a typical match span \([-1.50, +2.72]\), so this is not visibly harmful here | the JAX update uses an unclipped squared error between `values` and `returns` |
| **Reward / return normalisation** | MAPPO's reported stability is largely attributed to this; here the mean reward per buffer row is \(+0.012\) for a surviving team against informative events of \(\pm1.5\), so the signal-to-noise ratio of the value target is low | absent |
| **Reporting of training loss** | Without policy/value/entropy curves there is no way to tell a converged policy from a diverged one | **Fixed, re-trained and now answered** — `PPOStats` reaches `training_log.json` per team ([A-15](11_code_audit.md#ppostats-discarded)), and `scripts/run_traces_campaign.sh` re-trained all twenty study replicates with the capture in place: every checkpoint hash matches the versioned set, so the traces belong to the study's own networks. The correlation they were wanted for is negative — no KL or entropy quantity keeps a signal after Bonferroni correction or after the unit changes ([§ 8.1](08_results.md#traces-measured)), and the collapsed seed-6 replicate is mid-field in its own trace. The ablation and arena-v2 replicates still have no trace: they were trained before the logger landed, and re-training them was not needed for any claim |
| **Recurrent or history-conditioned policies** | Agents have no memory, so a partially observed state cannot be disambiguated over time | MLPs only |
| **Learning-rate schedule** | 3 M-step runs at a constant 3e-4 Adam | absent |
| **Optimizer state persistence** | Resuming from a checkpoint resets Adam moments while keeping the weights, so a continued run is not the same optimisation process | Checkpoints hold `{paradigm, actor, critic}` only — [§ 5.7](05_network_architectures.md#57-checkpoint-contents) |

The `PPOStats` row was the one that was *intended* and then nearly lost: the dataclass existed,
`_optimize` filled it, `finish_episode` returned it, `finish_rl_episode` collected it into a dict, and
`simulation.finish_match()` used to discard that dict. It is now stored on `simulation.last_ppo_stats`,
written to `training_log.json` by both training entry points, and recorded per sampled match by the study
runner (the traces behind [§ 8.1](08_results.md#traces-measured)). The paragraph that used to sit here said
the dict was thrown away; that was true before the logger was wired, and is kept only as history.

## 6.6 Exploration

Exploration is a single Categorical entropy bonus with weight \(c_H = 0.01\) over 8 actions. There is
no intrinsic reward, no noise injection, and no annealing of \(c_H\). Given that the action space
collapses to "pick one of four waypoints, maybe shoot"
([§ 4.3](04_mdp_formalisation.md#43-action-space)), the exploration problem is small; the credit
assignment problem is not.

## 6.7 Hyperparameters as trained

Every value below is what the versioned runs used, read from the committed `.env` and confirmed against
the 43 parameters recorded in the MLflow store
([`ctde_arena/data/mlflow_export/mlflow_runs.json`](../ctde_arena/data/mlflow_export/mlflow_runs.json)).

| Group | Parameter | Value |
|---|---|---|
| Optimiser | Adam lr | 3e-4 |
| | clip eps | 0.2 |
| | value coef | 0.5 |
| | entropy coef | 0.01 |
| | max grad norm | 0.5 |
| | PPO epochs | 4 |
| | batch size | 256 |
| Returns | \(\gamma\) | 0.99 |
| | \(\lambda\) | 0.95 |
| Networks | hidden dim | 128 (2 hidden layers, Tanh) |
| Environment | `RANDOM_SEED` | 7 |
| | `SIM_STEP_DT` | 0.1 s |
| | `ARENA_SIZE` | 32 (eval) / 28–36 (train) |
| | `MATCH_DURATION_SECONDS` | 90 (eval) / 60–120 (train) |
| | `DOMAIN_RANDOMIZATION` | true |
| Budget | `RL_TRAIN_TOTAL_STEPS` | 1,000,000 in `.env` and `.env.example` |
| | `RL_SAVE_EVERY_STEPS` | 100,000 |
| | `RL_LOG_EVERY_STEPS` | 50,000 |
| | `RL_METRICS_EVERY_MATCHES` | 10 |
| | device | cpu |

> `RL_TRAIN_TOTAL_STEPS` has had three values in this project's history and the documentation once
> attributed the wrong one to the shipped artefacts ([A-12](11_code_audit.md#configuration-claims)).
> The code default when the variable is absent is 3,000,000; the historical 100 k-step artefacts were
> produced with `.env` set to 100,000; `.env` and `.env.example` have said 1,000,000 since commit `601b9ee`,
> which is the budget of a bare `train_rl.py` run and of nothing published -- the study trains 500,000.
>
> The replicated study does not rely on `.env`: `scripts/run_experiment.py` takes `--steps` and writes
> `RL_TRAIN_TOTAL_STEPS` into the process environment, so a replicate's budget is recorded in its own
> `run_summary.json` rather than inherited from a shared file.

## 6.8 The docs/10 remedies, as switches

Every threat in [§ 10](10_threats_to_validity.md) that a code change can address now has one, behind a
configuration key whose default is the instrument every committed number was measured with. The defaults
were verified the A-34 way: the seeded 4,000-step training probe and a short replicate produce
byte-identical checkpoints and evaluation rows before and after, in both trees
([A-50](11_code_audit.md#the-remedies-landed-as-switches-and-the-defaults-are-byte-identical)). The
`v3` profile of `scripts/run_v3_campaign.sh` turns all of them on at once.

| Key (default) | v3 | What it changes | Threat it answers |
|---|---|---|---|
| `RL_GAE_PER_AGENT` (false) | true | the advantage recursion runs over each agent's own rows; an agent cut off by the match end bootstraps from its own last value | [§ 6.2](#the-buffer-is-not-a-trajectory), [§ 10.1](10_threats_to_validity.md#gae-over-an-interleaved-buffer) |
| `RL_UPDATE_MINIBATCHES` (0) | 16 | every update takes exactly this many minibatches, sampled with replacement, so gradient volume no longer follows survival | [§ 10.1](10_threats_to_validity.md#confounded-training-signal-volume) |
| `RL_TARGET_KL` (0) | 0.02 | an update stops at the first minibatch whose approx KL exceeds 1.5x the target | the KL row of [§ 6.5](#65-what-the-implementation-does-not-do) |
| `RL_PARAM_TARGET` (0) | -1 | each arm's hidden width is chosen so its trainable total is closest to the target; -1 means the largest of the six arms at `RL_HIDDEN_DIM` | [§ 10.1](10_threats_to_validity.md#unmatched-model-capacity) |
| `COMM_ROUNDS` (1) | 2 | CTDE-Comm re-encodes each agent's observation with what it heard, once per extra round | [§ 10.2](10_threats_to_validity.md#ctde-comm-is-one-round-of-mean-pooled-communication) |
| `COMM_MASK_DEAD` (false) | true | the communication mean runs over live teammates only, so a dead ally no longer injects `msg_net(0)` | [§ 10.2](10_threats_to_validity.md#dead-allies-inject-a-constant-message) |
| `VD_LOCAL_CRITIC` (false) | true | CTDE-VD's critic is \(\sum_i V(o_i)\) over each live teammate's *local* observation -- VDN proper | [§ 10.2](10_threats_to_validity.md#ctde-vd-is-not-value-decomposition-over-local-observations) |
| `OBS_OBSTACLE_RAYS` (0) | 8 | that many ray distances to the nearest obstacle or wall are appended to every local observation and, per agent, to the global state | [A-17](11_code_audit.md#observation-encoding) |
| `ARENA_LAYOUT` (legacy) | symmetric | the arena -- in training *and* in the held-out matches -- becomes three-fold symmetric square pillars with spawns 120 degrees apart | [A-32](11_code_audit.md#the-arena-spawn-geometry-is-not-symmetric) |
| `SPAWN_CYCLE_PER_MATCH` (false) | true | each team moves one spawn position along every match, in training *and* in the held-out matches | A-32, whatever residue the layout leaves |
| `RL_OPPONENT_POOL_PROB` (0) | 0.2 | in that share of matches one team plays a frozen past snapshot of itself (taken every `RL_OPPONENT_POOL_EVERY_MATCHES`, last `RL_OPPONENT_POOL_SIZE` kept), samples actions but records nothing | [§ 10.1](10_threats_to_validity.md#non-stationary-opponents) |

Three things the switches do not do. They do not separate the remedies from each other -- `v3` is a bundle,
because its question is whether a corrected instrument ranks the arms at all; single-key arms are the
instrument for "which remedy moves what", and the two run so far ([§ 8.14](08_results.md#which-remedy)) show
that the two slot remedies act through the held-out readout, not through training. They do not add
value clipping, return normalisation or a learning-rate schedule, the remaining rows of § 6.5, which change
the optimiser rather than remove a confound. And they leave the reward and the termination rule alone,
which [§ 4.4.2](04_mdp_formalisation.md#442-the-reward-and-the-termination-rule-are-configurable) already
made configurable and arena v2 already measured.

## 6.9 Off-policy Double Q-learning TD updates (QMIX and VDN)

For value factorization regimes (`src/marl_arena/rl/qmix.py` and `src/marl_arena/rl/vdn.py`), optimization
proceeds off-policy via temporal difference (TD) learning over multi-agent transitions stored in
`MultiAgentReplayBuffer`.

### 6.9.1 Transition Tuple and Target Calculation

Transitions record the joint observations, actions, scalar team reward, and global environment states:
$$(\mathbf{o}_t, \mathbf{a}_t, r_t, \mathbf{o}_{t+1}, s_t, s_{t+1}, d_t, \mathbf{m}_t, \mathbf{m}_{t+1})$$
where $\mathbf{m}_t, \mathbf{m}_{t+1} \in \{0, 1\}^N$ indicate alive agents at steps $t$ and $t+1$ (fixed in
[A-61](11_code_audit.md#qmix-and-vdn-targets-used-the-current-mask-and-treated-timeouts-as-terminal); the committed
item-19 checkpoints predate this fix). At a timeout, the final replay entry still reuses the pre-action
observations, state and alive mask for the next step ([A-64](11_code_audit.md#timeout-bootstrap)).

To prevent overestimation bias, Double Q-learning decouples action selection from action evaluation:
1. **Action Selection** uses the online agent network:
   $$a_i^* = \arg\max_{a' \in \mathcal{A}} Q_i(o'_{i}, a'; \theta_{\text{agent}})$$
2. **Action Evaluation** uses the target agent network $\theta_{\text{agent}}^-$:
   $$Q_i^- = Q_i(o'_i, a_i^*; \theta_{\text{agent}}^-)$$
3. **Joint Target Value** evaluates target mixer $\theta_{\text{mixer}}^-$:
   $$Q_{tot}^- = \text{Mixer}^-( [Q_1^-, \dots, Q_N^-], s'; \theta_{\text{mixer}}^- )$$
4. **TD Target**:
   $$y = r + \gamma (1 - d) Q_{tot}^-$$

### 6.9.2 Loss Function and Target Smoothing

The parameters $\theta = \{\theta_{\text{agent}}, \theta_{\text{mixer}}\}$ are optimized by minimizing the
mean squared Bellman error:

$$\mathcal{L}_{TD}(\theta) = \frac{1}{B} \sum_{b=1}^B \left( Q_{tot}(\mathbf{o}_b, \mathbf{a}_b; s_b; \theta) - y_b \right)^2$$

Target networks are updated via Polyak exponential moving average:
$$\theta^- \leftarrow \tau \theta + (1 - \tau) \theta^- \quad (\tau = 0.01)$$
Gradient vectors are clipped at $\|\nabla \theta\|_2 \le 10.0$ and updated via pure JAX Adam.

---

## 6.10 Structured League Training and Prioritized Fictitious Self-Play

Concurrent multi-agent training suffers from non-stationary dynamics and cyclic intransitivity (docs/10 § 10.1).
The remedy that has been run against it is the past-self opponent pool of
[§ 6.8](#68-the-docs10-remedies-as-switches). `src/marl_arena/rl/league.py` additionally implements the machinery of
a structured league in the style of AlphaStar (Vinyals et al., 2019): roles, a multi-team Elo system, a payoff
matrix with a Nash solver, and PFSP matchmaking.

**That machinery and `scripts/train_league.py` are implemented and unit-tested; no full study-scale league has yet
been trained with them.** The committed `results/league_campaign/` directory holds an earlier mechanics check whose
script rebuilt fresh controllers per block and carried no weights between generations
([§ 8.17](08_results.md#league-benchmark), [A-58](11_code_audit.md#the-league-campaign-trained-nothing-and-its-write-up-said-it-did)).
Those code defects are now fixed ([A-63](11_code_audit.md#league-sampling-and-script-defects)): `train_league.py`
persists and reloads `LeaguePolicy.params` across generations, trains main exploiters against main agents, keeps
historical anchors frozen and rotates spawn slots, while a full-budget league campaign remains open
([docs/11 item 18](11_code_audit.md#open-work-suggested-measurements)).

### 6.10.1 Policy Roles

The league distinguishes four roles:
1. **Main Agent**: Optimizes win rate against all opponents and exploiters, developing generalist robustness.
2. **Main Exploiter**: Trained specifically to discover vulnerabilities and counter-strategies against the active
   Main Agents (`scripts/train_league.py` branches and trains them from the leader).
3. **League Exploiter**: Designed to exploit the entire distribution of historical policies in the league; sampled by
   `LeagueManager` if present, not created by default in `train_league.py`.
4. **Historical Anchor**: Frozen checkpoint storing a deep copy of weights (`LeaguePolicy.params`) with zeroed match
   counters, anchoring performance against historical milestones.

### 6.10.2 Multi-team Elo Rating System

In a 3-team match ($M = 3$), participant $i$'s expected score against the field is the average of its
pairwise Bradley-Terry expected outcomes:

$$E_i = \frac{1}{M - 1} \sum_{j \neq i} \frac{1}{1 + 10^{(R_j - R_i) / 400}}$$

Given match rank placement $r_i \in \{1, 2, 3\}$, the empirical pairwise score is:
$$S_{ij} = \begin{cases} 1.0 & r_i < r_j \\ 0.5 & r_i = r_j \\ 0.0 & r_i > r_j \end{cases}, \quad S_i = \frac{1}{M - 1} \sum_{j \neq i} S_{ij}$$

Elo ratings are updated with sensitivity $K = 32.0$:
$$R_i \leftarrow R_i + K \cdot (S_i - E_i)$$
conserving total Elo points across the competition.

### 6.10.3 Empirical Payoff Matrix and Nash Equilibrium

The league maintains an empirical payoff matrix $M \in [0, 1]^{K \times K}$ recording head-to-head win rates.
To evaluate population robustness, `PayoffMatrix.nash_equilibrium` solves the empirical symmetric zero-sum
game $A = M - M^T$ via Fictitious Play (Brown, 1951; Robinson, 1951). Two fictitious players maintain action
frequencies and iteratively play best responses:

$$i^* = \arg\max_i (A y)_i, \quad j^* = \arg\min_j (x^T A)_j$$

The empirical frequencies converge to the minimax Nash equilibrium mixed strategy $\pi^* \in \Delta(K)$.

### 6.10.4 Prioritized Fictitious Self-Play (PFSP)

When sampling training opponents for a focal agent, uniform random sampling wastes compute on solved
opponents. PFSP weights candidate opponents $j$ proportionally to the focal agent's loss rate:

$$w_j = \left( 1 - M_{\text{focal}, j} \right)^p$$

where $p \ge 1$ concentrates matchmaking on opponents that expose the focal agent's current weaknesses.
