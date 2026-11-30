"""
Train MADDPG on MPE2 Simple Spread (N=2, continuous actions).

    python train.py                       # full run, default seed 0
    python train.py --episodes 300        # quick sanity check

Outputs (in --out-dir, default results/):
    returns.csv             one row per episode: per-agent and SUMMED return, noise, losses
    checkpoints/ep_*.pt     periodic checkpoints;  checkpoints/final.pt at the end
    config.json             the exact arguments used
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from maddpg import MADDPG, JointReplayBuffer, make_env, set_seed, noise_std_at


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=30000)
    p.add_argument("--max-cycles", type=int, default=25)        # episode length
    p.add_argument("--lr-actor", type=float, default=1e-2)
    p.add_argument("--lr-critic", type=float, default=1e-2)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--tau", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--buffer-size", type=int, default=1_000_000)
    p.add_argument("--update-every", type=int, default=100)     # env steps between updates
    p.add_argument("--warmup-steps", type=int, default=25_600)  # = batch_size * max_cycles (as in the paper's code)
    p.add_argument("--noise-start", type=float, default=0.3)
    p.add_argument("--noise-end", type=float, default=0.05)
    p.add_argument("--noise-decay-episodes", type=int, default=20000)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--out-dir", type=str, default="results")
    return p.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    torch.set_num_threads(1)        # tiny networks: one thread is fastest on CPU
    os.makedirs(os.path.join(args.out_dir, "checkpoints"), exist_ok=True)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    env = make_env(max_cycles=args.max_cycles)
    agents = env.possible_agents                     # ['agent_0', 'agent_1']
    n = len(agents)
    obs_dim = env.observation_space(agents[0]).shape[0]   # 12
    act_dim = env.action_space(agents[0]).shape[0]        # 5

    maddpg = MADDPG(n, obs_dim, act_dim, lr_actor=args.lr_actor, lr_critic=args.lr_critic,
                    gamma=args.gamma, tau=args.tau)
    buffer = JointReplayBuffer(args.buffer_size, n, obs_dim, act_dim)

    log_f = open(os.path.join(args.out_dir, "returns.csv"), "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["episode", "env_steps"] + [f"return_{a}" for a in agents]
                 + ["summed_return", "noise_std", "critic_loss", "actor_loss"])

    total_steps, last_info, t0 = 0, {}, time.time()
    summed_returns = []
    for ep in range(args.episodes):
        # Each episode gets its own deterministic seed derived from --seed.
        obs, _ = env.reset(seed=args.seed + ep)
        noise_std = noise_std_at(ep, args.noise_start, args.noise_end, args.noise_decay_episodes)
        ep_return = np.zeros(n)

        while env.agents:   # Parallel API: env.agents becomes empty when the episode ends
            # --- decentralized acting: agent i only gets obs[agent_i] ---
            obs_arr = np.stack([obs[a] for a in agents])
            actions = maddpg.act(obs_arr, noise_std)
            next_obs, rewards, terms, truncs, _ = env.step(
                {a: actions[i] for i, a in enumerate(agents)})

            # --- store ONE joint transition ---
            next_obs_arr = np.stack([next_obs[a] for a in agents])
            rew_arr = np.array([rewards[a] for a in agents], dtype=np.float32)
            # Only true TERMINATION stops bootstrapping. Hitting the 25-step time
            # limit is TRUNCATION: the world did not end, so we still bootstrap.
            done_arr = np.array([terms[a] for a in agents], dtype=np.float32)
            buffer.add(obs_arr, np.stack(actions), rew_arr, next_obs_arr, done_arr)

            ep_return += rew_arr
            obs = next_obs
            total_steps += 1

            # --- centralized learning every `update_every` steps once warm ---
            if total_steps >= args.warmup_steps and total_steps % args.update_every == 0:
                last_info = maddpg.update(buffer.sample(args.batch_size))

        c_loss = np.mean([v for k, v in last_info.items() if k.startswith("critic")]) if last_info else ""
        a_loss = np.mean([v for k, v in last_info.items() if k.startswith("actor")]) if last_info else ""
        log.writerow([ep, total_steps] + list(np.round(ep_return, 4))
                     + [round(float(ep_return.sum()), 4), round(noise_std, 4), c_loss, a_loss])

        summed_returns.append(ep_return.sum())
        if (ep + 1) % 500 == 0:
            log_f.flush()
            print(f"ep {ep+1:6d} | steps {total_steps:8d} | summed return (last 500) "
                  f"{np.mean(summed_returns[-500:]):8.2f} | noise {noise_std:.3f} | "
                  f"critic loss {c_loss if c_loss == '' else f'{c_loss:.4f}'} | "
                  f"{time.time()-t0:6.0f}s", flush=True)
            if c_loss != "" and not np.isfinite(c_loss):
                raise RuntimeError("critic loss is not finite")
        if (ep + 1) % args.save_every == 0:
            maddpg.save(os.path.join(args.out_dir, "checkpoints", f"ep_{ep+1}.pt"))

    maddpg.save(os.path.join(args.out_dir, "checkpoints", "final.pt"))
    log_f.close()
    env.close()
    print(f"done in {time.time()-t0:.0f}s, {total_steps} env steps")


if __name__ == "__main__":
    main()
