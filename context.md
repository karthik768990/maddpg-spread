# Master Prompt — Project `maddpg-spread`

> Paste everything below into Claude Code, and attach `RL_Algorithm_Assignment.pdf` alongside it.

---

## Who I am and what this is

I'm Pandu (Karthik), a BTech CSE student. This is my **individual algorithm assignment for a Reinforcement Learning course**. The instructor said it is the most important part of the course grade, and I also have to **present it in class**. The assignment PDF is attached. My row in it is **"Pandu — MADDPG"**.

**Important:** I am **new to reinforcement learning**. I have just learned the basics (states, actions, rewards, return, discount γ, Q-values, the Bellman equation, TD targets, DQN's replay buffer and target networks, DDPG's actor–critic). So:
- Write code that is **clean, well-commented, and easy to explain in a presentation**. Prefer clarity over cleverness.
- Every update equation must be **clearly marked in the code** with a comment like `# === EQ 1: Per-agent critic target ===`, so I can point to it during my talk.
- When you finish each stage, explain to me in plain words what you built and why.

## The assignment (my part)

**Algorithm:** MADDPG — Multi-Agent Deep Deterministic Policy Gradient (Lowe et al., 2017, "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments"; derivation in **§4**).

**Required equations** (to implement and explain):
1. **Per-agent critic target**
   `y_i = r_i + γ · Q_i'(x', a_1', …, a_N')`, where `a_j' = μ_j'(o_j')` (target actors), masked by `(1 − done)`
2. **Per-agent critic loss**
   `L_i = mean( (Q_i(x, a_1, …, a_N) − y_i)² )`
3. **Per-agent actor gradient** (deterministic policy gradient)
   `∇θ_i J ≈ mean( ∇θ_i μ_i(o_i) · ∇a_i Q_i(x, a_1, …, a_i, …, a_N) |_{a_i = μ_i(o_i)} )`
   In code: `actor_loss_i = −Q_i(x, a_1, …, μ_i(o_i), …, a_N).mean()`. Only agent i's action is replaced by its current actor's output; the other agents' actions come from the replay batch.

Plus the supporting pieces: **soft target updates** `θ' ← τθ + (1−τ)θ'`, **exploration noise**, and a **joint replay buffer**.

**Key concept I must show:** *centralized training, decentralized execution*.
- Each **critic Q_i** takes **joint inputs**: all agents' observations `x = (o_1, …, o_N)` plus all agents' actions.
- Each **actor μ_i** takes only its **local observation o_i**.
- Critics are used only during training. At execution time each agent acts from its own observation.

**Environment:** **MPE2 Simple Spread**, `N=2`, `continuous_actions=True`, using the **PettingZoo Parallel API**.
- 2 agents, 2 landmarks. The agents must cover the landmarks without colliding. The reward is mostly shared and negative (based on distances, with collision penalties), so closer to 0 is better.

**Demo requirements:**
- Train **before class** and save the checkpoints.
- Show a **joint rollout** (both trained agents acting together), saved as a GIF/MP4.
- **Plot summed episode returns** (agent_0 return + agent_1 return) over training.

**Submission requirements** (from the PDF):
- Slides, code, plot, and a **README with dependencies, run commands, seed, and sources**.
- Later, a shared **five-row comparison table** across SAC, DDPG, PPO, C51 and MADDPG. It covers what each learns, its target or objective, how it uses data, prediction vs. control steps, on-policy vs. off-policy, and single- vs. multi-agent. Please draft the MADDPG row, and a first pass of the others if you can.

## Technical requirements

- **Python + PyTorch** (NumPy where convenient). CPU must be enough.
- **Verify the environment API yourself; don't assume it.** Install MPE2 (Farama's `mpe2` package; older code used `pettingzoo.mpe`), then actually inspect `env.observation_space(agent)`, `env.action_space(agent)`, the agent names, `max_cycles`, and the render modes before writing the networks. Report what you find to me.
  - Expected but **to be confirmed**: the continuous action space is `Box(0, 1, (5,))` per agent. If so, the actor output should be squashed to `[0, 1]` (e.g. sigmoid), and noisy actions clipped to the action bounds.
- **Fixed seed** everywhere (Python, NumPy, torch, env reset). Make the seed a CLI argument with a sensible default, and record it in the README.
- Starting hyperparameters (from the MADDPG paper; tune if needed and tell me what you changed): Adam with lr ≈ 1e-2 (lower, e.g. 1e-3, if unstable), γ = 0.95, τ = 0.01, batch size 1024, 2-layer MLPs with 64 units and ReLU, episode length 25, replay buffer ~1e6, and an update every ~100 env steps once the buffer is warm. Use Gaussian exploration noise that decays over training.
- Log the per-episode summed return to CSV, and save checkpoints periodically.

## Suggested project structure

```
maddpg-spread/
├── README.md              # deps, install, run commands, seed, sources, results
├── requirements.txt
├── maddpg/
│   ├── networks.py        # Actor (local obs → action), Critic (joint obs+actions → Q)
│   ├── buffer.py          # joint replay buffer
│   ├── agent.py           # MADDPG update: EQ 1, EQ 2, EQ 3, soft update (clearly marked)
│   └── utils.py           # seeding, noise, helpers
├── train.py               # training loop → checkpoints + returns.csv
├── evaluate.py            # load checkpoint → joint rollout GIF/MP4 + mean eval return
├── plot_returns.py        # summed episode return curve (raw + moving average) → PNG
├── numeric_example.py     # one MADDPG update on a tiny hand-made batch, printing every intermediate number
├── results/               # returns.csv, returns.png, rollout.gif, checkpoints/
└── docs/
    ├── equations.md       # each equation, every symbol defined, sampled vs estimated vs optimized, and the file:line that implements it
    ├── slides_outline.md  # slide-by-slide outline for my presentation
    └── comparison_table.md
```

## What to do, in order

1. **Read the attached PDF** and confirm back to me, briefly, what my part requires.
2. **Set up the environment**: create a venv, install dependencies, inspect the env spaces as described above, and report them.
3. **Implement MADDPG**, with each equation clearly marked in the code.
4. **Sanity check**: run a short training session (a few hundred episodes) to make sure losses are finite and nothing crashes.
5. **Full training run**, until the summed return clearly improves and plateaus. Tell me roughly how long it takes on CPU. Run it in the background if needed, and save the checkpoints.
6. **Plot** the summed episode returns, with a moving average and labelled axes.
7. **Evaluate and record a joint rollout** GIF of the trained agents. If possible, also record a random-policy rollout for a before/after comparison.
8. **`numeric_example.py`**: one fully worked numerical update with tiny networks or hand-set numbers. Print the critic target, the critic loss, the actor loss, and the gradient direction step by step. This is for the "walk through one numerical update" part of Part 1.
9. **Docs**: `equations.md` (each symbol defined, where each equation comes from, what is sampled, estimated or optimized, and a code pointer), `slides_outline.md`, and a draft `comparison_table.md`.
10. **README**: dependencies, exact run commands, seed, results (plot + GIF), and sources (the MADDPG paper, the MPE2 Simple Spread docs, the PettingZoo Parallel API docs, the DDPG paper by Lillicrap et al. 2015).

## Ground rules

- Don't invent API details. Check the installed package and its docs.
- If something in the PDF conflicts with this prompt, **the PDF wins**. Tell me about the conflict.
- Keep the code simple enough that I can explain every line in class.
- After each numbered step, give me a short status update in plain language.