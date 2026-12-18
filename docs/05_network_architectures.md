# 5. Network architectures

Source: `src/marl_arena/rl/networks.py` (both trees), wired by
`src/marl_arena/controllers/rl_controller.py::_build_networks`.

The PPO networks use `_mlp_init` and `_mlp` in the shared JAX engine. Each hidden layer
applies a dense transformation and Tanh. The output layer is linear. The baseline uses two
hidden layers of width 128. The [MAPPO variant](13_followup.md#full-budget-comparisons) uses
the same `ActorNetwork` and `CentralizedCriticNetwork` as CTDE (74,506 parameters in total).
It changes reward aggregation and advantage estimation, leaving the network shapes unchanged.

The layer diagrams below use `_mlp(input, output, hidden)` as shorthand for dimensions.
Parameter counts below were measured by instantiating each module, not derived by hand. They reflect
the 9-component local and 45-component global observation vectors of
[§ 4.1](04_mdp_formalisation.md#41-local-observation-o_i); the pre-A-17 encoding (8 / 36) gave
35,337 / 39,176 / 37,889 / 37,388 for the other four. `ValueDecompositionCriticNetwork` is 17,409 either
way, because it consumes a fixed-width per-agent slice rather than the whole global vector.

## Overview

| Team | Paradigm | Actor | Critic | Actor params | Critic params | Total |
|---|---|---|---|---:|---:|---:|
| 1 (exp. 1) | **CTE** | `CentralizedActorNetwork` | `CentralizedCriticNetwork` | 40,328 | 39,041 | **79,369** |
| 2 (exp. 1) | **DTE** | `ActorNetwork` (integrated value head) | — | 35,465 | 0 | **35,465** |
| 3 (exp. 1) | **CTDE** | `ActorNetwork` | `CentralizedCriticNetwork` | 35,465 | 39,041 | **74,506** |
| 1 (exp. 2) | **CTDE-VD** | `ActorNetwork` | `ValueDecompositionCriticNetwork` | 35,465 | 17,409 | **52,874** |
| 2 (exp. 2) | **CTDE-CAC** | `ActorNetwork` | `CentralizedCriticNetwork` | 35,465 | 39,041 | **74,506** |
| 3 (exp. 2) | **CTDE-Comm** | `CommActorNetwork` | `CentralizedCriticNetwork` | 37,644 | 39,041 | **76,685** |

> **Capacity is not matched across arms.** DTE carries 35 k parameters while CTE carries 79 k — a
> 2.24× difference. Any CTE-vs-DTE reading of Experiment 1 is confounded by model size, and the
> VD-vs-CAC contrast in Experiment 2 is confounded in the opposite direction (VD has less than half
> the critic capacity). See
> [§ Threats to validity](10_threats_to_validity.md#101-internal-validity).

## 5.1 `ActorNetwork` — local actor

Used by DTE, CTDE, CTDE-VD and CTDE-CAC.

```
trunk    : Linear(9,128) → Tanh → Linear(128,128) → Tanh → Linear(128,128) → Tanh
policy   : Linear(128, 8)        → Categorical logits
value    : Linear(128, 1)        → V(o_i)
```

Input is the 9-dim local observation of [§ 4.1](04_mdp_formalisation.md#41-local-observation-o_i).
`act()` returns `(action, log_prob, entropy, value)`; `evaluate()` returns
`(log_prob, entropy, value)`.

For **DTE** the value head *is* the critic: policy and value share a trunk, which is the classic
integrated actor-critic. For **CTDE/VD/CAC** the value head exists but is unused — the critic below
supplies the baseline. Those wasted 129 parameters are harmless, but they mean DTE and CTDE differ in
*two* ways (shared vs separate value function, and 35 k vs 75 k parameters), not one.

## 5.2 `CentralizedActorNetwork` — joint-state actor (CTE)

```
input    : concat(global_obs[45], agent_slot[3]) = 48
trunk    : Linear(48,128) → Tanh → Linear(128,128) → Tanh → Linear(128,128) → Tanh
policy   : Linear(128, 8)
```

`agent_slot` is one-hot over the team's three agents, so a single network parameterises all three
actors and is told which one is acting. Execution reads the **full 45-dim global vector**, which is why
this arm is centralised at *execution* time and is not deployable to independent agents.

## 5.3 `CentralizedCriticNetwork` — joint-state critic <a name="centralizedcriticnetwork"></a>

```
input    : global_obs[45]
trunk    : Linear(45,128) → Tanh → Linear(128,128) → Tanh → Linear(128,128) → Tanh
value    : Linear(128, 1) → V(s)
```

One scalar per team. Note it does not receive the joint *action*, so it estimates \(V^{\pi}(s)\) for the
team's own policy while the other two teams are part of \(s\) — the usual non-stationarity of
concurrent MARL training, unmitigated here.

## 5.4 `ValueDecompositionCriticNetwork` — additive per-agent critic (CTDE-VD) <a name="valuedecompositioncriticnetwork"></a>

```python
self.agent_critic = _mlp(5, 1, hidden_dim)          # ONE shared network
V_tot(s) = Σ_{k∈{0,1,2}} agent_critic(s[5k : 5k+5])
```

with `agent_indices` fixed per team: `[0,1,2]` for Team 1, `[3,4,5]` for Team 2, `[6,7,8]` for Team 3,
selected by an `if/elif` on `self.team_name`.

Each per-agent term consumes the 5-dim slice \([p_x, p_z, \sin\theta, \cos\theta, \mathbb 1_{\text{alive}}]\) of
the **global** vector for one of its own team's agents. Two deviations from VDN are therefore built in:

1. **The summands are functions of global-state slices, not of local observations \(o_i\).** The
   documentation elsewhere writes \(V_{\text{tot}}(s) = \sum_i V_i(o_i)\); what the code computes is
   \(\sum_i V_i(\text{slice}_i(s))\). The slices are drawn from a vector the executing actors never
   see, so the decomposition does **not** yield a decentralisable greedy policy — it is a
   *parameter-sharing and input-sparsity* choice for the critic, not a factorisation that supports
   decentralised action selection.
2. **No \(\sum_i \max_{a_i} Q_i\) consistency term** and no monotonicity constraint, because there is
   no \(Q\) at all — this is a \(V\) decomposition feeding GAE, which is a different use of the
   additive assumption than VDN's.

What it does deliver is a 17,409-parameter critic against CAC's 39,041, and an input that excludes the
opponent agents entirely. Both are plausible reasons for its behaviour in
[§ Results](08_results.md), and both are confounds rather than clean tests of decomposition.

**The VDN the label names is now a switch.** `VD_LOCAL_CRITIC=true` builds
`LocalValueDecompositionCriticNetwork` instead: one shared per-agent MLP over each teammate's *local*
observation, summed over the live ones, \(V_{	ext{tot}} = \sum_i V(o_i)\). The rollout row stores the three
teammates' local observations (27 values, zeros for the dead) as the critic's input, the same row the Comm
actor reads. Default off; on in the v3 campaign
([§ 6.8](06_optimisation_procedure.md#68-the-docs10-remedies-as-switches)).

## 5.5 `CommActorNetwork` — one-round differentiable communication (CTDE-Comm) <a name="commactornetwork"></a>

```
msg_net     : _mlp(9, 4, 128)     → message m_k ∈ R^4 from ally k's local observation
policy_head : _mlp(9+4, 8, 128)   → logits from [o_i , c_i]
```

The forward pass is executed for the **whole team at once** and the acting agent's result is selected
by the one-hot slot vector:

\[
\begin{aligned}
m_k &= \text{msg\_net}(o_k) & k &= 1,2,3\\[2pt]
c_1 &= \tfrac12(m_2 + m_3),\quad c_2 = \tfrac12(m_1 + m_3),\quad c_3 = \tfrac12(m_1 + m_2)\\[2pt]
\tilde{o} &= \textstyle\sum_k s_k o_k,\qquad \tilde{c} = \textstyle\sum_k s_k c_k\\[2pt]
\text{logits} &= \text{policy\_head}([\tilde{o}, \tilde{c}])
\end{aligned}
\]

where \(s\) is `agent_slot`. Self-exclusion from \(c_i\) is correct, and the mean-pooling matches
CommNet. The differences that matter:

* **One round only.** Information cannot travel \(i \to j \to k\).
* **The team observation is assembled by the controller**, sorted by `agent_id`, with dead allies
  replaced by an all-zero 9-vector. A dead ally therefore emits a message \(m = \text{msg\_net}(0)\),
  which is a *non-zero constant* that biases the receiver's channel — CommNet masks absent agents; this
  implementation does not. With 3-agent teams and frequent early deaths, this is a systematic effect on
  the arm that is already last.
* **The buffer stores `team_obs` (27-dim) as the "local" observation** for this team, so its rollout
  tensors have a different shape from every other arm.
* The message is 4-dimensional against a 9-dimensional observation, so the channel is
  lower-dimensional than the private signal it modulates.

**Rounds and masking are switches.** `COMM_ROUNDS=k` adds k - 1 `round_net_*` MLPs (13 -> hidden -> hidden ->
4): in each extra round an agent re-encodes its observation together with the context it heard, and the means
are recomputed. Their initialisation uses a key the one-round network never draws from, so `COMM_ROUNDS=1`
reproduces the measured weights, and the extra layers round-trip through the checkpoint as
`round_net_2.*`, `round_net_3.*`. `COMM_MASK_DEAD=true` takes each mean over the live other teammates only --
a dead row is recognised by its all-zero heading encoding -- so the learned `msg_net(0)` no longer reaches
anyone. Both default off; v3 runs two rounds with masking
([§ 6.8](06_optimisation_procedure.md#68-the-docs10-remedies-as-switches)).

## 5.6 Dead code (removed)

`CTDEActorNetwork` and `CTDECriticNetwork` were `pass` subclasses of `ActorNetwork` and
`CentralizedCriticNetwork`, referenced nowhere. They were removed under
[A-20](11_code_audit.md#dead-classes); a reader searching for "the CTDE network" should look at the live
implementation, which is plain `ActorNetwork` + `CentralizedCriticNetwork` (and, for the communication
arm, `CommActorNetwork`).

## 5.7 Checkpoint contents

The current runtime writes `.npz` files through `save_checkpoint`: parameter arrays use NumPy's
non-pickle format, with a JSON metadata entry for the paradigm. JAX stores dense kernels in
input-by-output order in memory and transposes them at the Torch-compatible state-dictionary boundary,
which lets the converter import the historical layer names and shapes. The checked-in `.pt` files remain
as source artefacts for the old study; `scripts/convert_torch_checkpoints.py` converts them once to the
`.npz` files loaded by the current controllers. PyTorch is needed only when running this one-time
converter or the historical campaign archiver.

The older files listed below were written by the PyTorch runtime:

`save_checkpoint` writes `{"paradigm": str, "actor": state_dict, "critic": state_dict}` and nothing
else, verified by loading the three versioned policies:

```
team_1_ctde-vd.pt   : top-level=['paradigm', 'actor', 'critic'] paradigm=CTDE-VD   actor tensors=10
team_2_ctde-cac.pt  : top-level=['paradigm', 'actor', 'critic'] paradigm=CTDE-CAC  actor tensors=10
team_3_ctde-comm.pt : top-level=['paradigm', 'actor', 'critic'] paradigm=CTDE-Comm actor tensors=12
```

These PPO checkpoints omit optimiser state, step count, seed and configuration. QMIX and VDN store the step counter and epsilon in their own NPZ files. For PPO this has the following consequences.

* training **cannot be resumed** — `train_rl.py` restarts from a fresh Adam state and a step count of
  zero even though `_load_if_exists()` restores the weights;
* a checkpoint does not record how long it was trained for, so provenance depends entirely on the
  accompanying `training_log.json`;
* The one-time legacy converter uses `torch.load(weights_only=True)` to read these trusted historical
  payloads before writing the NPZ format. The training runtime does not load pickle checkpoints.

## 5.8 Value Factorization Networks (VDN and QMIX)

To advance beyond independent policy gradients and centralized baseline critics, the repository provides
first-class JAX implementations of cooperative value factorization algorithms in `src/marl_arena/rl/qmix.py`
and `src/marl_arena/rl/vdn.py`.

### 5.8.1 Agent Utility Network ($Q_i$)

Each agent $i \in \{1, \dots, N\}$ on a team (here $N = 3$) observes a local feature vector
$o_i \in \mathbb{R}^{d_o}$ and predicts action-values across the discrete action space:

$$Q_i(o_i, \cdot): \mathbb{R}^{d_o} \to \mathbb{R}^{|\mathcal{A}|}$$

The network consists of a 2-layer MLP with ReLU activations followed by a linear projection to 8 action Q-values.

### 5.8.2 Additive Factorization: VDN

Value-Decomposition Networks (VDN, Sunehag et al., 2017) decompose the joint action-value function
additively:

$$Q_{tot}(\mathbf{o}, \mathbf{a}) = \sum_{i=1}^N Q_i(o_i, a_i)$$

When an agent is eliminated during combat, its contribution is masked to zero ($m_i = 0$):

$$Q_{tot}(\mathbf{o}, \mathbf{a}) = \sum_{i=1}^N m_i Q_i(o_i, a_i)$$

Monotonicity holds trivially since $\frac{\partial Q_{tot}}{\partial Q_i} = m_i \ge 0$.

### 5.8.3 Monotonic Non-linear Factorization: QMIX

QMIX (Rashid et al., 2018) generalizes additive decomposition to non-linear combinations conditioned on the
centralized global state $s \in \mathbb{R}^{d_s}$. To guarantee the **Individual-Global-Max (IGM)** condition:

$$\arg\max_{\mathbf{a}} Q_{tot}(\mathbf{o}, \mathbf{a}; s) = \begin{pmatrix} \arg\max_{a_1} Q_1(o_i, a_1) \\ \vdots \\ \arg\max_{a_N} Q_N(o_N, a_N) \end{pmatrix}$$

the mixing network enforces non-negative partial derivatives:

$$\frac{\partial Q_{tot}}{\partial Q_i} \ge 0, \quad \forall i \in \{1, \dots, N\}$$

#### Hypernetwork Architecture

1. **First-Layer Weights and Biases**:
   A hypernetwork generates non-negative weights $W_1(s)$ by taking the element-wise absolute value:
   $$W_1(s) = \left| \text{MLP}_{\text{hyper1}}(s) \right| \in \mathbb{R}^{N \times d_{\text{embed}}}$$
   $$b_1(s) = \text{Linear}_{\text{bias1}}(s) \in \mathbb{R}^{1 \times d_{\text{embed}}}$$

   The intermediate hidden representation is formed using the monotonic $\text{ELU}$ activation:
   $$h(s) = \text{ELU}\left( \mathbf{Q}(\mathbf{o}, \mathbf{a}) \cdot W_1(s) + b_1(s) \right)$$
   where $\mathbf{Q}(\mathbf{o}, \mathbf{a}) = [Q_1(o_1, a_1), \dots, Q_N(o_N, a_N)] \in \mathbb{R}^{1 \times N}$.

2. **Second-Layer Weights and Biases**:
   $$W_2(s) = \left| \text{MLP}_{\text{hyper2}}(s) \right| \in \mathbb{R}^{d_{\text{embed}} \times 1}$$
   $$b_2(s) = \text{Linear}_2\left( \text{ReLU}\left( \text{Linear}_1(s) \right) \right) \in \mathbb{R}^{1 \times 1}$$

3. **Joint Action-Value Output**:
   $$Q_{tot}(\mathbf{o}, \mathbf{a}; s) = h(s) \cdot W_2(s) + b_2(s)$$

Since $W_1 \ge 0$, $W_2 \ge 0$, and $\frac{d}{dx} \text{ELU}(x) > 0$ for all $x \in \mathbb{R}$, by the chain rule:

$$\frac{\partial Q_{tot}}{\partial Q_i} = \sum_{j=1}^{d_{\text{embed}}} W_{1, ij}(s) \cdot \text{ELU}'\left( z_j \right) \cdot W_{2, j}(s) \ge 0$$

which guarantees that decentralized greedy action selection $\arg\max_{a_i} Q_i(o_i, a_i)$ maximizes the global joint Q-value.
