"""
Evaluate trained MADDPG agents WITHOUT exploration noise, and compare with a random policy.

    # Main use: trained vs random on the SAME 100 episodes (seeds 1000..1099)
    python evaluate.py --episodes 100 --seed-start 1000 --compare-random

    # Rollout GIFs (one policy at a time)
    python evaluate.py --gif results/rollout.gif
    python evaluate.py --random --gif results/rollout_random.gif

At evaluation there is NO critic and NO noise: each agent computes a_i = mu_i(o_i)
from its own observation only. This is the "decentralized execution" half of MADDPG.

Compare mode writes:
    results/eval_episodes.csv    one row per (policy, episode)
    results/eval_summary.json    summary statistics + improvement over random + training comparison
    results/eval_comparison.png  distribution of summed return: random vs trained (vs training)
"""
import argparse
import csv
import json
import math
import os

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import torch

from maddpg import MADDPG, make_env, set_seed

COVER_RADIUS_ENV = 0.1   # mpe2 simple_spread CAPTURE_RADIUS, also used by its benchmark_data
# (agent.size = 0.15 in the scenario; we also report coverage at that radius)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="results/checkpoints/final.pt")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=1000,
                   help="episode k is reset with seed seed_start + k (training used seeds 0..29999)")
    p.add_argument("--compare-random", action="store_true",
                   help="evaluate trained AND random policy on the same seeds, save csv/json/png")
    p.add_argument("--random", action="store_true", help="single-policy mode: random actions")
    p.add_argument("--gif", type=str, default=None, help="save a rollout GIF (single-policy mode)")
    p.add_argument("--gif-episodes", type=int, default=3)
    p.add_argument("--train-csv", type=str, default="results/returns.csv")
    p.add_argument("--out-dir", type=str, default="results")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Policies                                                                     #
# --------------------------------------------------------------------------- #
def trained_policy(maddpg, agents):
    """Deterministic decentralized policy: a_i = mu_i(o_i). NO exploration noise is added."""
    def act(obs, episode_seed):
        with torch.no_grad():
            return {a: maddpg.actors[i](torch.as_tensor(obs[a], dtype=torch.float32)).numpy()
                    for i, a in enumerate(agents)}
    return act


def random_policy(env, agents):
    """Uniform random actions from each agent's Box(0, 1, (5,)) action space.

    Reproducible: a fresh generator per episode, seeded from the episode seed. Both agents
    draw from the same generator one after the other, so their actions are independent.
    """
    spaces = {a: env.action_space(a) for a in agents}
    state = {}

    def act(obs, episode_seed):
        if state.get("seed") != episode_seed:          # new episode -> new generator
            state["seed"], state["rng"] = episode_seed, np.random.default_rng(episode_seed)
        rng = state["rng"]
        return {a: rng.uniform(spaces[a].low, spaces[a].high).astype(np.float32) for a in agents}
    return act


# --------------------------------------------------------------------------- #
# One episode                                                                   #
# --------------------------------------------------------------------------- #
def run_episode(env, agents, policy, seed, record=False):
    obs, _ = env.reset(seed=seed)
    returns = {a: 0.0 for a in agents}
    collision_steps = 0
    frames = [env.render()] if record else []
    last_info = None
    while env.agents:
        obs, rewards, _, _, infos = env.step(policy(obs, seed))
        for a in agents:
            returns[a] += rewards[a]
        if infos[agents[0]]:                      # benchmark_data present
            last_info = infos[agents[0]]["benchmark_data"]
            # collisions counted from agent_0's view = 1 if the two agents overlap this step
            collision_steps += int(last_info[1] > 0)
        if record:
            frames.append(env.render())

    # Final-step distances, computed from the world state with the scenario's own formula.
    world = env.unwrapped.world
    final_d = [min(float(np.linalg.norm(ag.state.p_pos - lm.state.p_pos)) for ag in world.agents)
               for lm in world.landmarks]
    row = {f"return_{a}": round(returns[a], 4) for a in agents}
    row["summed_return"] = round(sum(returns.values()), 4)
    row["collision_steps"] = collision_steps
    for k, d in enumerate(final_d):
        row[f"final_dist_landmark_{k}"] = round(d, 4)
    row["final_sum_min_dist"] = round(sum(final_d), 4)
    row["covered_env_0.1"] = int(last_info[3]) if last_info is not None else ""
    row["covered_agent_size_0.15"] = sum(d < 0.15 for d in final_d)
    return row, frames


def evaluate(env, agents, policy, seeds, gif_episodes=0):
    rows, frames = [], []
    for k, s in enumerate(seeds):
        row, f = run_episode(env, agents, policy, s, record=k < gif_episodes)
        rows.append({"episode": k, "seed": s, **row})
        frames += f
    return rows, frames


# --------------------------------------------------------------------------- #
# Statistics                                                                    #
# --------------------------------------------------------------------------- #
def t_crit_975(df):
    """97.5% Student-t quantile via the Cornish-Fisher expansion (accurate to ~1e-4 for df>=30;
    df=99 -> 1.9842). Avoids a scipy dependency."""
    z = 1.959964
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def summarize(x):
    x = np.asarray(x, dtype=float)
    n, mean, sd = len(x), float(x.mean()), float(x.std(ddof=1))
    half = t_crit_975(n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": round(mean, 4), "std": round(sd, 4), "median": round(float(np.median(x)), 4),
            "min": round(float(x.min()), 4), "max": round(float(x.max()), 4),
            "ci95_low": round(mean - half, 4), "ci95_high": round(mean + half, 4)}


def policy_summary(rows):
    col = lambda k: [r[k] for r in rows]
    return {
        "summed_return": summarize(col("summed_return")),
        "return_agent_0_mean": round(float(np.mean(col("return_agent_0"))), 4),
        "return_agent_1_mean": round(float(np.mean(col("return_agent_1"))), 4),
        "collision_steps_mean": round(float(np.mean(col("collision_steps"))), 4),
        "episodes_with_any_collision": int(sum(c > 0 for c in col("collision_steps"))),
        "final_sum_min_dist_mean": round(float(np.mean(col("final_sum_min_dist"))), 4),
        "covered_env_0.1_mean": round(float(np.mean(col("covered_env_0.1"))), 4),
        "episodes_all_covered_env_0.1": int(sum(c == 2 for c in col("covered_env_0.1"))),
        "covered_agent_size_0.15_mean": round(float(np.mean(col("covered_agent_size_0.15"))), 4),
    }


# --------------------------------------------------------------------------- #
# Modes                                                                         #
# --------------------------------------------------------------------------- #
def compare_mode(args, env, agents, maddpg):
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    trained_rows, _ = evaluate(env, agents, trained_policy(maddpg, agents), seeds)
    random_rows, _ = evaluate(env, agents, random_policy(env, agents), seeds)
    assert [r["seed"] for r in trained_rows] == [r["seed"] for r in random_rows] == seeds

    # ---- per-episode CSV ----
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "eval_episodes.csv")
    fields = ["policy"] + list(trained_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for name, rows in (("random", random_rows), ("maddpg", trained_rows)):
            for r in rows:
                w.writerow({"policy": name, **r})

    # ---- summary ----
    S_t, S_r = policy_summary(trained_rows), policy_summary(random_rows)
    mt, mr = S_t["summed_return"]["mean"], S_r["summed_return"]["mean"]
    paired = np.array([t["summed_return"] - r["summed_return"] for t, r in zip(trained_rows, random_rows)])
    summary = {
        "checkpoint": args.checkpoint,
        "episodes": args.episodes,
        "seeds": f"{seeds[0]}..{seeds[-1]} (identical for both policies)",
        "env": "mpe2 simple_spread_v4, N=2, continuous_actions=True, max_cycles=25, Parallel API",
        "trained_policy": "a_i = mu_i(o_i), deterministic, no exploration noise, critics unused",
        "random_policy": "a_i ~ Uniform(Box(0,1,(5,))), independent per agent, rng seeded per episode",
        "maddpg": S_t,
        "random": S_r,
        "improvement_over_random": {
            "absolute_mean_difference": round(mt - mr, 4),
            "penalty_reduction_percent": round(100 * (abs(mr) - abs(mt)) / abs(mr), 2),
            "paired_mean_difference": summarize(paired),
            "episodes_trained_better": int((paired > 0).sum()),
        },
    }
    if os.path.exists(args.train_csv):
        tr = pd.read_csv(args.train_csv)["summed_return"].to_numpy()
        summary["training_last_500_episodes"] = {
            "note": "episodes during training, WITH exploration noise (sigma=0.05 at the end), training seeds",
            **summarize(tr[-500:]),
        }
    json_path = os.path.join(args.out_dir, "eval_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # ---- figure ----
    fig_path = os.path.join(args.out_dir, "eval_comparison.png")
    train_last = tr[-500:] if os.path.exists(args.train_csv) else None
    plot_comparison([r["summed_return"] for r in random_rows],
                    [r["summed_return"] for r in trained_rows], train_last, args.episodes, fig_path)

    # ---- print ----
    print(f"Seeds {seeds[0]}..{seeds[-1]} used for BOTH policies; trained policy has NO noise.\n")
    print(f"{'policy':<28}{'mean ± std':>18}{'median':>10}{'min':>10}{'max':>10}{'95% CI of mean':>22}")
    def line(name, s):
        print(f"{name:<28}{s['mean']:>9.2f} ± {s['std']:<6.2f}{s['median']:>10.2f}{s['min']:>10.2f}"
              f"{s['max']:>10.2f}   [{s['ci95_low']:.2f}, {s['ci95_high']:.2f}]")
    line("random", S_r["summed_return"])
    line("MADDPG (no noise)", S_t["summed_return"])
    if "training_last_500_episodes" in summary:
        line("training, last 500 (noise)", summary["training_last_500_episodes"])
    imp = summary["improvement_over_random"]
    print(f"\nimprovement: +{imp['absolute_mean_difference']:.2f} return, "
          f"{imp['penalty_reduction_percent']:.1f}% less penalty; trained better in "
          f"{imp['episodes_trained_better']}/{args.episodes} paired episodes")
    for name, s in (("random", S_r), ("MADDPG", S_t)):
        print(f"{name:>7}: collision steps/ep {s['collision_steps_mean']:.2f} "
              f"({s['episodes_with_any_collision']} eps with any), final sum of min dist "
              f"{s['final_sum_min_dist_mean']:.3f}, landmarks covered (<0.1) {s['covered_env_0.1_mean']:.2f}/2 "
              f"(all covered in {s['episodes_all_covered_env_0.1']} eps), (<0.15) "
              f"{s['covered_agent_size_0.15_mean']:.2f}/2")
    print(f"\nsaved {csv_path}, {json_path}, {fig_path}")


def plot_comparison(random_ret, trained_ret, train_last, n_eval, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [("Random policy\n(eval, no learning)", random_ret, "#9c9c9c"),
              ("MADDPG\n(eval, no noise)", trained_ret, "#257de0")]
    if train_last is not None:
        groups.append(("MADDPG during training\n(last 500 ep, with noise)", train_last, "#84b9f3"))

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    rng = np.random.default_rng(0)  # jitter only, fixed for a reproducible figure
    for k, (label, vals, color) in enumerate(groups):
        vals = np.asarray(vals)
        ax.boxplot(vals, positions=[k], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="white", edgecolor=color, lw=1.5),
                   medianprops=dict(color=color, lw=2), whiskerprops=dict(color=color),
                   capprops=dict(color=color))
        ax.scatter(k + rng.uniform(-0.18, 0.18, len(vals)), vals, s=8, color=color, alpha=0.45, lw=0)
        ax.text(k + 0.3, vals.mean(), f"mean {vals.mean():.1f}", va="center", fontsize=9, color="#191919")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.2)
    ax.set_ylabel("Summed episode return (agent_0 + agent_1)\nhigher is better (0 = perfect)",
                  color="#666666")
    ax.set_title(f"Simple Spread (N=2): random vs trained MADDPG, {n_eval} eval episodes (same seeds)",
                 loc="left", fontsize=11, color="#191919")
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#666666")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def single_mode(args, env, agents, maddpg):
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    policy = random_policy(env, agents) if args.random else trained_policy(maddpg, agents)
    rows, frames = evaluate(env, agents, policy, seeds, gif_episodes=args.gif_episodes if args.gif else 0)
    s = summarize([r["summed_return"] for r in rows])
    label = "random policy" if args.random else args.checkpoint
    print(f"[{label}] summed return over seeds {seeds[0]}..{seeds[-1]}: mean {s['mean']:.2f}  std {s['std']:.2f}")
    out_json = os.path.join(args.out_dir, "eval_random.json" if args.random else "eval_trained.json")
    with open(out_json, "w") as f:
        json.dump({"policy": label, "seeds": f"{seeds[0]}..{seeds[-1]}",
                   "mean_summed_return": s["mean"], "std_summed_return": s["std"]}, f, indent=2)
    print(f"saved {out_json}")
    if args.gif:
        # Downscale 700x700 -> 350x350 to keep the GIF small; 10 fps = env's render_fps.
        imageio.mimsave(args.gif, [f[::2, ::2] for f in frames], duration=100, loop=0)
        print(f"saved {len(frames)} frames to {args.gif}")


def main():
    args = parse_args()
    set_seed(args.seed_start)
    torch.set_num_threads(1)
    env = make_env(render_mode="rgb_array" if args.gif else None, benchmark_data=True)
    agents = env.possible_agents
    obs_dim = env.observation_space(agents[0]).shape[0]
    act_dim = env.action_space(agents[0]).shape[0]

    maddpg = None
    if args.compare_random or not args.random:
        maddpg = MADDPG(len(agents), obs_dim, act_dim)
        maddpg.load(args.checkpoint)

    if args.compare_random:
        compare_mode(args, env, agents, maddpg)
    else:
        single_mode(args, env, agents, maddpg)
    env.close()


if __name__ == "__main__":
    main()
