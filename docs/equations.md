# MADDPG equations: symbols, origins, and code pointers

Paper: Lowe et al., 2017, *Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments*, §4 (we implement §4.1, the core algorithm; §4.2 "inferring policies of other agents" and §4.3 "policy ensembles" are optional extensions and are **not** implemented).

---

## 0. The problem setting (Part 1: "define states, actions, rewards, objective")

**Environment:** MPE2 `simple_spread_v4`, N = 2 agents (`agent_0`, `agent_1`), 2 landmarks, `continuous_actions=True`, 25 steps per episode. These facts were verified from the installed `mpe2 1.2.0` package.

| Thing | Symbol | In Simple Spread (N=2) |
|---|---|---|
| Local observation of agent i | `o_i` | 12 numbers: own velocity (2), own position (2), relative position of each landmark (2×2), relative position of the other agent (2), communication channel (2, always 0 because agents are silent) |
| Joint observation ("state" given to the critic) | `x = (o_1, o_2)` | 24 numbers (concatenation) |
| Action of agent i | `a_i` | 5 numbers in [0, 1]: `[no_op, left, right, down, up]`. The env turns this into a force `5·(right−left, up−down)` |
| Joint action | `(a_1, a_2)` | 10 numbers |
| Reward of agent i | `r_i` | `0.5·(−Σ_landmarks distance to closest agent) + 0.5·(−1 per collision)`. With N=2 both agents get the **same** reward: the task is fully cooperative |
| Discount | `γ` | 0.95 |
| Episode end | | Always by the 25-step **time limit** (`truncated=True`); `terminated` is never True here |

**Objective of agent i:** maximise its expected discounted return

  `J(θ_i) = E[ Σ_t γ^t r_i,t ]`

by adjusting its policy parameters `θ_i`. Rewards are negative, so "better" means closer to 0.

**Reported metric:** summed episode return `R = Σ_t (r_1,t + r_2,t)` (undiscounted, both agents added), as the assignment asks.

---

## The four networks each agent owns

| Network | Symbol | Input | Output | Code |
|---|---|---|---|---|
| Actor | `μ_i` (params `θ_i`) | **local** `o_i` (12) | `a_i` (5), sigmoid → [0,1] | [networks.py:26-39](../maddpg/networks.py#L26-L39) |
| Critic | `Q_i` (params `φ_i`) | **joint** `x` (24) + **joint** `(a_1, a_2)` (10) = 34 | scalar | [networks.py:42-55](../maddpg/networks.py#L42-L55) |
| Target actor | `μ_i'` (params `θ_i'`) | local `o_i'` | `a_i'` | copy, [agent.py:46](../maddpg/agent.py#L46) |
| Target critic | `Q_i'` (params `φ_i'`) | joint `x'`, joint `a'` | scalar | copy, [agent.py:47](../maddpg/agent.py#L47) |

Joint inputs are built at [agent.py:89-91](../maddpg/agent.py#L89-L91).

---

## EQ 1: Per-agent critic target

  **`y_i = r_i + γ · (1 − d_i) · Q_i'(x', a_1', …, a_N')`, with `a_j' = μ_j'(o_j')`**

| Symbol | Meaning | Sampled / estimated / computed |
|---|---|---|
| `r_i` | reward agent i received at this step | **sampled** from the replay buffer |
| `x' = (o_1', …, o_N')` | next joint observation | **sampled** from the buffer |
| `d_i` | 1 if the episode **terminated** at this step, else 0 | **sampled**; always 0 in Simple Spread |
| `μ_j'` | target actor of agent j (slow copy) | **computed**. Each target actor uses only its own `o_j'` |
| `a_j' = μ_j'(o_j')` | "what agent j would do next" | **computed**, not taken from the buffer |
| `Q_i'` | target critic of agent i | **estimate** of future return |
| `γ` | discount factor (0.95) | hyperparameter |
| `y_i` | the regression target | **estimated** (a bootstrapped TD target) and treated as a constant (no gradient) |

**Where it comes from:** the Bellman equation for action values, `Q(s,a) = E[r + γ Q(s', a')]`, with `a'` chosen by the policy. DQN and DDPG turn that into a TD target. MADDPG's change is that `s` is replaced by the joint observation `x` and `a` by the **joint action**, and the next actions come from **every** agent's target policy. The target networks keep `y_i` from chasing itself (the same stabilising trick as in DQN).

**Why `(1 − d)` uses `terminated`, not `truncated`:** at step 25 the world did not end; we just stopped watching. The true value of that next state is not zero, so we still bootstrap. Treating truncation as "done" would teach the critic that the last step is worth 0. See [train.py:85-88](../train.py#L85-L88).

**Code:** next joint action [agent.py:95-97](../maddpg/agent.py#L95-L97); target [agent.py:106-108](../maddpg/agent.py#L106-L108).

---

## EQ 2: Per-agent critic loss

  **`L(φ_i) = (1/B) Σ_batch ( Q_i(x, a_1, …, a_N) − y_i )²`**

| Symbol | Meaning | Sampled / estimated / optimized |
|---|---|---|
| `x, a_1..a_N` | joint observation and the joint action **actually taken** (with noise) | **sampled** from the buffer |
| `Q_i(·)` | current critic's prediction | **estimated** |
| `y_i` | target from EQ 1 | fixed |
| `φ_i` | critic parameters | **optimized** (Adam, gradient descent) |
| `B` | batch size (1024) | |

**Where it comes from:** a mean-squared TD error, the same as DQN/DDPG regression on the Bellman target. This is the **prediction** step (policy evaluation): learn how good joint actions are under the current policies.

**Why joint inputs make this work:** if `Q_i` saw only `(o_i, a_i)`, the result of agent i's action would depend on what the *other* agent did, and that keeps changing as the other agent learns. From agent i's point of view the environment is **non-stationary**, so the regression target drifts. Given all actions, `P(x' , r | x, a_1, …, a_N)` does not depend on anyone's policy, so the critic's regression problem is stationary.

**Code:** [agent.py:114-120](../maddpg/agent.py#L114-L120) (loss, backward, grad-clip 0.5, Adam step).

---

## EQ 3: Per-agent actor gradient (deterministic policy gradient)

  **`∇_{θ_i} J ≈ (1/B) Σ_batch ∇_{θ_i} μ_i(o_i) · ∇_{a_i} Q_i(x, a_1, …, a_i, …, a_N) |_{a_i = μ_i(o_i)}`**

In code we minimise `actor_loss_i = − mean Q_i(x, a_1, …, μ_i(o_i), …, a_N)`, and autograd applies exactly this chain rule.

| Symbol | Meaning | Sampled / estimated / optimized |
|---|---|---|
| `o_i` | agent i's **local** observation | **sampled** |
| `μ_i(o_i)` | agent i's current action for that observation | **computed** by the actor |
| `a_j, j ≠ i` | other agents' actions | **sampled** from the buffer (not recomputed) |
| `∇_{a_i} Q_i` | "which way should a_i change to raise Q_i?" | **estimated** by the critic |
| `∇_{θ_i} μ_i` | "how do the actor weights change a_i?" | computed by backprop |
| `θ_i` | actor parameters | **optimized** (gradient *ascent* on Q, i.e. descent on −Q) |

**Where it comes from:** the deterministic policy gradient theorem (Silver et al., 2014), used by DDPG. MADDPG applies it per agent with the centralized critic: agent i asks *its own* critic, which knows what the others did, how to nudge *its own* action. Only agent i's slot is replaced by `μ_i(o_i)`. The other slots keep the batch actions, so they describe the context the critic was trained on. Only `θ_i` is stepped. The gradient that reaches the critic during this backward pass is discarded, because the critic optimizer zeroes it before its next step.

This is the **control** step (policy improvement).

**Code:** [agent.py:130-138](../maddpg/agent.py#L130-L138).

---

## EQ 4: Soft target update

  **`θ_i' ← τ θ_i + (1 − τ) θ_i'`,  `φ_i' ← τ φ_i + (1 − τ) φ_i'`,  τ = 0.01**

Target networks move 1% toward the online networks after each update. That makes `y_i` in EQ 1 change slowly and keeps learning stable (DDPG, Lillicrap et al. 2015).
**Code:** [agent.py:147-149](../maddpg/agent.py#L147-L149), helper [agent.py:172-176](../maddpg/agent.py#L172-L176).

---

## Supporting pieces

| Piece | What / why | Code |
|---|---|---|
| Joint replay buffer | Stores `(o_1..o_N, a_1..a_N, r_1..r_N, o'_1..o'_N, d_1..d_N)` in one row; one set of indices samples all agents together. Breaks correlation, reuses data, makes the method **off-policy**. | [buffer.py](../maddpg/buffer.py), sample at [buffer.py:41-45](../maddpg/buffer.py#L41-L45) |
| Exploration noise | `a_i = clip(μ_i(o_i) + σ·ε, 0, 1)`, ε ~ N(0, I). A deterministic policy never explores on its own. σ decays linearly 0.3 → 0.05 over 20k episodes. | [agent.py:57-70](../maddpg/agent.py#L57-L70), schedule [utils.py:32-35](../maddpg/utils.py#L32-L35) |
| Update schedule | Learning starts after 25,600 env steps (= batch × episode length, as in the paper's code); then one update (all agents) every 100 env steps. | [train.py:96-97](../train.py#L96-L97) |
| Decentralized execution | At test time only the actors are used, each with its own `o_i`, no noise, no critic. | [evaluate.py](../evaluate.py) |

---

## One numerical update (Part 1 walk-through)

`python numeric_example.py` runs one complete MADDPG update for agent 1 using tiny linear "networks" (1-number observations and actions, one transition) and prints every intermediate value:

1. **EQ 1:** target actions `a1' = σ(w1·o1' + b1)`, `a2' = σ(w2·o2' + b2)` → `Q_1'(x', a')` → `y_1`.
2. **EQ 2:** `Q_1(x, a)` → TD error → loss → `∂L/∂v = 2(Q−y)·input` → updated critic weights, and a check that Q moved toward y.
3. **EQ 3:** `μ_1(o1)` → `∂Q/∂a1` (from the critic) × `∂a1/∂w1 = σ'(z)·o1` → actor gradient → updated actor, and a check that Q went up.
4. **EQ 4:** target weights move by τ = 1%.
5. **Autograd check:** PyTorch reproduces the hand-computed gradients.

Run it before your talk and copy the printed numbers onto your walk-through slide.
