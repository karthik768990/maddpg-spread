"""
Neural networks for MADDPG.

    Actor  mu_i(o_i)               : LOCAL observation of agent i  -> action of agent i
    Critic Q_i(x, a_1, ..., a_N)   : JOINT observations + JOINT actions -> one number (Q-value)

This asymmetry IS "centralized training, decentralized execution":
  - the critic sees everything, but is only used during training;
  - the actor sees only its own observation, so it can run on its own at test time.

Both are 2-hidden-layer MLPs with 64 ReLU units (as in the MADDPG paper).
"""
import torch
import torch.nn as nn


def mlp(in_dim, out_dim, hidden=64):
    """in_dim -> 64 -> ReLU -> 64 -> ReLU -> out_dim"""
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


class Actor(nn.Module):
    """Deterministic policy mu_i: o_i -> a_i.

    Input : o_i, the agent's own 12-dim observation (LOCAL input).
    Output: a_i, a 5-dim action. The env's action space is Box(0, 1, (5,)),
            so we squash the output into [0, 1] with a sigmoid.
    """

    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.net = mlp(obs_dim, act_dim, hidden)

    def forward(self, obs):
        return torch.sigmoid(self.net(obs))


class Critic(nn.Module):
    """Centralized action-value function Q_i(x, a_1, ..., a_N).

    Input : x = (o_1, ..., o_N) concatenated, plus (a_1, ..., a_N) concatenated
            -> 2*12 + 2*5 = 34 numbers for our N=2 setting (JOINT input).
    Output: a single scalar, the estimated return for agent i.
    """

    def __init__(self, joint_obs_dim, joint_act_dim, hidden=64):
        super().__init__()
        self.net = mlp(joint_obs_dim + joint_act_dim, 1, hidden)

    def forward(self, joint_obs, joint_act):
        return self.net(torch.cat([joint_obs, joint_act], dim=-1))
