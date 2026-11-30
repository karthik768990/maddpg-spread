"""
Joint replay buffer for MADDPG.

Each stored row is ONE joint transition of ALL agents at the same time step:
    (o_1..o_N,  a_1..a_N,  r_1..r_N,  o'_1..o'_N,  done_1..done_N)

Why joint? The critic Q_i needs every agent's observation and action from the
SAME moment. So we sample one set of row indices and read all agents' data at
those rows together.

Why replay at all? (same idea as DQN / DDPG)
  - consecutive steps are highly correlated; sampling random old steps breaks that;
  - each transition can be reused for many updates (sample efficiency);
  - it makes MADDPG OFF-POLICY: the data was produced by older, noisier policies.
"""
import numpy as np
import torch


class JointReplayBuffer:
    def __init__(self, capacity, n_agents, obs_dim, act_dim):
        self.capacity = capacity
        self.n = n_agents
        # Shape [capacity, n_agents, dim]: row t holds every agent's data at step t.
        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, n_agents, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, n_agents), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.done = np.zeros((capacity, n_agents), dtype=np.float32)
        self.ptr = 0      # where the next row is written (circular)
        self.size = 0     # how many rows are filled

    def add(self, obs, act, rew, next_obs, done):
        """obs/next_obs: [n_agents, obs_dim], act: [n_agents, act_dim], rew/done: [n_agents]"""
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i] = next_obs, done
        self.ptr = (self.ptr + 1) % self.capacity    # overwrite the oldest when full
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """Uniformly sample a mini-batch. The SAME indices are used for all agents."""
        idx = np.random.randint(0, self.size, size=batch_size)
        t = lambda arr: torch.as_tensor(arr[idx])
        return t(self.obs), t(self.act), t(self.rew), t(self.next_obs), t(self.done)

    def __len__(self):
        return self.size
