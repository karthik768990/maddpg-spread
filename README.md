# MADDPG on MPE2 Simple Spread (N=2, continuous actions)

Individual algorithm assignment, Reinforcement Learning course: **Pandu, MADDPG**.

This is a from-scratch PyTorch implementation of **Multi-Agent Deep Deterministic Policy Gradient** (Lowe et al., 2017, §4). Two agents learn to cover two landmarks without colliding. Each agent has a **centralized critic** (sees both agents' observations and actions) and a **decentralized actor** (sees only its own observation).

| Where to look | What it is |
|---|---|
| [`maddpg/agent.py`](maddpg/agent.py) | The algorithm. Search for `=== EQ 1` … `=== EQ 4` |
| [`docs/equations.md`](docs/equations.md) | Every equation: symbols, origin, sampled/estimated/optimized, and the code line |
| [`docs/study_guide.md`](docs/study_guide.md) | **Read this to prepare the talk.** Builds the understanding step by step, with likely questions |
| [`docs/slides_outline.md`](docs/slides_outline.md) | Slide-by-slide outline |
| [`docs/comparison_table.md`](docs/comparison_table.md) | Draft five-row SAC / DDPG / PPO / C51 / MADDPG table |

---

## 1. Setup

Tested on Linux, Python 3.12, CPU only (no GPU needed).

```bash
cd maddpg-spread
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Dependencies (pinned in `requirements.txt`):** torch 2.15.0 (CPU), mpe2 1.2.0, pettingzoo 1.28.0, gymnasium 1.4.0, pygame-ce 2.5.8, numpy 2.5.5, pandas 3.1.1, matplotlib 3.11.2, imageio 2.38.2.

> **Note:** in `mpe2 1.2.0` the environment is **`simple_spread_v4`**. `simple_spread_v3` does not exist, and older tutorials use `pettingzoo.mpe`, which has moved.

## 2. Environment facts (verified from the installed package)

| | |
|---|---|
| Constructor | `mpe2.simple_spread_v4.parallel_env(N=2, max_cycles=25, continuous_actions=True)`, PettingZoo **Parallel API** |
| Agents | `agent_0`, `agent_1` |
| Observation (per agent) | `Box(-inf, inf, (12,))`: self vel (2), self pos (2), landmark relative positions (4), other agent relative position (2), comm (2, always 0) |
| Action (per agent) | `Box(0.0, 1.0, (5,))` = `[no_op, left, right, down, up]`; force = 5·(right−left, up−down) |
| Reward (per agent) | `0.5·(−Σ_landmarks min agent distance) + 0.5·(−1 per collision)`; identical for both agents when N=2 |
| Episode | 25 steps; ends by **truncation** (time limit), never termination |
| Render modes | `human`, `rgb_array` (700×700) |

## 3. Run commands (in order)

All commands run from the project root with the venv active. **Seed: `0`** (the default for training; change it with `--seed`).

```bash
# (a) Worked numerical example of one MADDPG update (Part 1 walk-through). Takes seconds.
python numeric_example.py

# (b) Quick sanity check: about 1000 episodes, ~15 s on CPU. Checks that losses are finite and nothing crashes.
python train.py --episodes 1000 --warmup-steps 2500 --out-dir results/sanity

# (c) Full training run (seed 0, 30,000 episodes = 750k env steps).
#     Measured speed: ~12 s per 1000 episodes on one CPU core → roughly 6–8 minutes.
python train.py --seed 0
#     or in the background with a log:
nohup python train.py --seed 0 > results/train_log.txt 2>&1 &

# (d) Noise-free evaluation: trained MADDPG vs random on the SAME 100 episodes (seeds 1000-1099)
#     -> results/eval_episodes.csv, results/eval_summary.json, results/eval_comparison.png
python evaluate.py --episodes 100 --seed-start 1000 --compare-random

# (e) Rollout GIFs: "before" (random) and "after" (trained), first 3 eval episodes
python evaluate.py --random --gif results/rollout_random.gif
python evaluate.py --checkpoint results/checkpoints/final.pt --gif results/rollout.gif

# (f) Plot summed episode return; the random baseline is read from results/eval_summary.json
python plot_returns.py
```

Copy the code blocks without the `#` comment lines if your shell complains. Every command is complete as written, with no placeholders to fill in.

**If learning is unstable** (the moving average collapses or the losses blow up), retry with the lower learning rates the assignment brief suggests:
```bash
python train.py --seed 0 --lr-actor 1e-3 --lr-critic 1e-3 --out-dir results_lr1e-3
```

**Optional: compare settings across seeds** (runs in parallel; each run uses one CPU core):
```bash
for s in 0 1 2; do for lr in 1e-2 1e-3; do
  nohup python train.py --seed $s --lr-actor $lr --lr-critic $lr --out-dir sweep/lr${lr}_s$s > /dev/null 2>&1 &
done; done
```

### Outputs

| File | Produced by |
|---|---|
| `results/returns.csv` (episode, env_steps, return per agent, **summed_return**, noise_std, critic_loss, actor_loss) | `train.py` |
| `results/config.json` (exact hyperparameters + seed) | `train.py` |
| `results/checkpoints/ep_*.pt`, `final.pt` | `train.py` (every 2,500 episodes + end) |
| `results/returns.png` | `plot_returns.py` |
| `results/rollout.gif`, `results/rollout_random.gif` | `evaluate.py` |
| `results/eval_episodes.csv` (one row per policy × episode: returns, collisions, final distances, coverage) | `evaluate.py --compare-random` |
| `results/eval_summary.json` (mean/std/median/min/max/95% CI, improvement over random, training comparison) | `evaluate.py --compare-random` |
| `results/eval_comparison.png` (random vs trained vs training distribution) | `evaluate.py --compare-random` |
| `results/eval_random.json`, `results/eval_trained.json` (mean/std summed return) | `evaluate.py` single-policy mode |

## 4. Hyperparameters

The values follow the MADDPG paper and its reference code.

| | Value | Note |
|---|---|---|
| Networks | 2 hidden layers × 64, ReLU | actor output: sigmoid → [0,1] |
| Optimizer | Adam, lr 1e-2 (actor and critic) | paper value; 1e-3 is the fallback |
| γ | 0.95 | |
| τ (soft update) | 0.01 | |
| Batch size | 1024 | |
| Replay buffer | 1,000,000 transitions | |
| Episode length | 25 | |
| Warm-up | 25,600 steps (= batch × episode length) before the first update | as in the paper's code |
| Update frequency | every 100 env steps (all agents) | |
| Exploration | Gaussian, σ 0.3 → 0.05 linearly over 20k episodes, then clipped to [0,1] | the paper used Gumbel-softmax for discrete actions; continuous actions need additive noise |
| Gradient clipping | global norm 0.5 | as in the paper's reference code |
| Episodes | 30,000 | |

**Seeding:** `--seed` fixes Python `random`, NumPy and PyTorch. Episode `k` resets the env with `seed + k`. Evaluation resets episode `k` with seed `1000 + k` (`--seed-start`). Training used env seeds `0 + k` for k = 0…29,999, so the eval layouts are separate draws from the same distribution. The random policy uses `numpy.random.default_rng(episode_seed)`, so every number is reproducible.

## 5. Results

Run: seed 0, default hyperparameters, 30,000 episodes (750k env steps), **371 s on CPU**.

First quick evaluation (an earlier version of `evaluate.py`, seeds 12345–12444): random −39.28 ± 13.94, trained −13.07 ± 4.05. **Superseded by Section 5b**. The earlier random baseline also had a flaw: both agents received identical random actions.

**Training curve (500-episode average of the summed return, from the training log):**
- Episodes 0–1,000 are pure warm-up: random-ish noisy actions, about −40. The first update happens at 25,600 steps.
- Learning begins around episode 1,000. The dip to about −58 around episodes 1,500–2,000 is the untrained actors being worse than the warm-up actions.
- The return rises fast to about −17 by episode 5,000 and −15 by episode 7,000.
- It **plateaus at about −14 to −15** from roughly episode 10,000 onward, ending at −14.1.
- The critic loss stayed finite and small (0.02–0.10) throughout.


![Summed episode return](results/returns.png)

| Random policy | Trained MADDPG |
|---|---|
| ![random](results/rollout_random.gif) | ![trained](results/rollout.gif) |

**What to look for:** the moving average should rise above the random-policy line and then plateau. In the trained GIF each agent should go to a *different* landmark and avoid the other. That coordination comes from training with a centralized critic, even though each actor only sees its own observation.

## 5b. Evaluation (noise-free, trained vs random)

```bash
python evaluate.py --episodes 100 --seed-start 1000 --compare-random
```

**Protocol**
- **Checkpoint:** `results/checkpoints/final.pt`, the same one used for `rollout.gif`. No retraining.
- **Episodes:** 100, with env reset seeds **1000–1099**. The **same seeds are used for both policies**, so both face identical starting layouts. The code asserts this.
- **Env:** same settings as training: `simple_spread_v4`, N=2, `continuous_actions=True`, `max_cycles=25`, Parallel API. `benchmark_data=True` only adds diagnostics to the info dict and does not change dynamics or rewards.
- **Trained policy:** `a_i = μ_i(o_i)`, deterministic. **No exploration noise** is added, and the critics are not used. Each actor gets only its own observation.
- **Random policy:** `a_i ~ Uniform(Box(0,1,(5,)))`, drawn independently for each agent.
- **Per-episode metrics:**
  - summed return and each agent's return;
  - collision steps (steps where the two agents overlap, from the env's `benchmark_data`);
  - final distance from each landmark to its nearest agent;
  - landmarks covered at the final step, using the env's own radius 0.1 and also the agent size 0.15.

**Results** (from `results/eval_summary.json`):

| Policy (100 episodes, seeds 1000–1099) | Mean ± std | Median | 95% CI of mean |
|---|---|---|---|
| Random | *run (d)* | | |
| MADDPG, no noise | *run (d)* | | |
| MADDPG during training, last 500 ep (with noise) | *run (d)* | | |

![Random vs trained](results/eval_comparison.png)

## 6. Project structure

```
maddpg-spread/
├── README.md
├── requirements.txt
├── maddpg/
│   ├── networks.py      # Actor (local o_i → a_i), Critic (joint x + joint a → Q)
│   ├── buffer.py        # joint replay buffer
│   ├── agent.py         # MADDPG update: EQ 1–4 (clearly marked)
│   └── utils.py         # seeding, env factory, noise schedule
├── train.py             # training loop → returns.csv, checkpoints
├── evaluate.py          # rollout GIF + mean eval return (trained or --random)
├── plot_returns.py      # summed return curve (raw + moving average)
├── numeric_example.py   # one update worked by hand, checked with autograd
├── results/
└── docs/ (equations.md, study_guide.md, slides_outline.md, comparison_table.md)
```

## 7. Sources

1. R. Lowe, Y. Wu, A. Tamar, J. Harb, P. Abbeel, I. Mordatch. *Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments.* NeurIPS 2017. https://arxiv.org/abs/1706.02275 (algorithm in §4)
2. T. Lillicrap et al. *Continuous control with deep reinforcement learning* (DDPG). ICLR 2016. https://arxiv.org/abs/1509.02971
3. D. Silver et al. *Deterministic Policy Gradient Algorithms.* ICML 2014.
4. MPE2 Simple Spread documentation: https://mpe2.farama.org/mpe2/simple_spread/
5. PettingZoo Parallel API: https://pettingzoo.farama.org/api/parallel/
6. OpenAI reference implementation of MADDPG (for the default hyperparameters): https://github.com/openai/maddpg
