"""
MADDPG: Multi-Agent Deep Deterministic Policy Gradient
(Lowe et al., 2017, "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive
Environments", Section 4).

Every agent i owns FOUR networks:
    actor        mu_i     (local obs o_i -> action a_i)
    critic       Q_i      (joint obs x + joint actions -> scalar)
    target actor mu_i'    (slow-moving copy of mu_i, used only in EQ 1)
    target critic Q_i'    (slow-moving copy of Q_i,  used only in EQ 1)

The update for each agent is DDPG's update, except that the critic is given
the observations and actions of ALL agents. That makes the critic's learning
problem stationary: if you know what everyone did, the environment no longer
looks like it is "changing" just because the other agents' policies change.

Equation map (search for these markers):
    EQ 1  per-agent critic target   y_i
    EQ 2  per-agent critic loss     L_i
    EQ 3  per-agent actor gradient  (deterministic policy gradient)
    EQ 4  soft target update        theta' <- tau*theta + (1-tau)*theta'
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .networks import Actor, Critic


class MADDPG:
    def __init__(self, n_agents, obs_dim, act_dim, lr_actor=1e-2, lr_critic=1e-2,
                 gamma=0.95, tau=0.01, hidden=64, grad_clip=0.5):
        self.n = n_agents
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.gamma, self.tau, self.grad_clip = gamma, tau, grad_clip

        joint_obs_dim = n_agents * obs_dim     # x = (o_1, ..., o_N)       -> 24
        joint_act_dim = n_agents * act_dim     # (a_1, ..., a_N)           -> 10

        # One actor + one critic PER AGENT (no parameter sharing).
        self.actors = [Actor(obs_dim, act_dim, hidden) for _ in range(n_agents)]
        self.critics = [Critic(joint_obs_dim, joint_act_dim, hidden) for _ in range(n_agents)]

        # Target networks start as exact copies.
        self.target_actors = [copy.deepcopy(a) for a in self.actors]
        self.target_critics = [copy.deepcopy(c) for c in self.critics]

        self.actor_opts = [torch.optim.Adam(a.parameters(), lr=lr_actor) for a in self.actors]
        self.critic_opts = [torch.optim.Adam(c.parameters(), lr=lr_critic) for c in self.critics]

    # ------------------------------------------------------------------ #
    # Acting (DECENTRALIZED EXECUTION): each actor uses only its own o_i #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def act(self, obs_list, noise_std=0.0):
        """obs_list[i] is agent i's local observation. Returns a list of actions.

        Exploration: add Gaussian noise N(0, noise_std^2) to the deterministic
        action, then clip back into the action bounds [0, 1].
        """
        actions = []
        for i, actor in enumerate(self.actors):
            o_i = torch.as_tensor(obs_list[i], dtype=torch.float32)
            a_i = actor(o_i).numpy()                                   # mu_i(o_i)
            if noise_std > 0:
                a_i = a_i + noise_std * np.random.randn(self.act_dim)  # + exploration noise
            actions.append(np.clip(a_i, 0.0, 1.0).astype(np.float32))  # stay in Box(0,1)
        return actions

    # ------------------------------------------------------------------ #
    # Learning (CENTRALIZED TRAINING): critics see all obs and actions   #
    # ------------------------------------------------------------------ #
    def update(self, batch):
        """One MADDPG update for every agent from one sampled mini-batch.

        batch tensors (B = batch size):
            obs      [B, N, obs_dim]   o_1..o_N
            act      [B, N, act_dim]   a_1..a_N   (the actions actually taken, incl. noise)
            rew      [B, N]            r_1..r_N
            next_obs [B, N, obs_dim]   o'_1..o'_N
            done     [B, N]            1 if the episode truly TERMINATED (not time-limit)
        """
        obs, act, rew, next_obs, done = batch
        B = obs.shape[0]

        # Joint inputs for the critics: flatten the agent dimension.
        x = obs.reshape(B, -1)            # x  = (o_1, ..., o_N)          [B, 24]
        x_next = next_obs.reshape(B, -1)  # x' = (o'_1, ..., o'_N)        [B, 24]
        a_joint = act.reshape(B, -1)      # (a_1, ..., a_N) from buffer   [B, 10]

        # Next joint action from the TARGET actors: a'_j = mu'_j(o'_j).
        # Each target actor still only looks at its own next observation.
        with torch.no_grad():
            a_next_joint = torch.cat(
                [self.target_actors[j](next_obs[:, j]) for j in range(self.n)], dim=-1)

        info = {}
        for i in range(self.n):
            # ========================================================== #
            # === EQ 1: Per-agent critic target ===                      #
            #   y_i = r_i + gamma * (1 - done) * Q_i'(x', a'_1, ..., a'_N)
            #   with a'_j = mu_j'(o'_j)   (target actors, target critic) #
            # ========================================================== #
            with torch.no_grad():   # y_i is a fixed regression target: no gradient through it
                q_next = self.target_critics[i](x_next, a_next_joint).squeeze(-1)
                y_i = rew[:, i] + self.gamma * (1.0 - done[:, i]) * q_next

            # ========================================================== #
            # === EQ 2: Per-agent critic loss ===                        #
            #   L_i = mean_over_batch( (Q_i(x, a_1, ..., a_N) - y_i)^2 ) #
            # ========================================================== #
            q_i = self.critics[i](x, a_joint).squeeze(-1)
            critic_loss = F.mse_loss(q_i, y_i)

            self.critic_opts[i].zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critics[i].parameters(), self.grad_clip)
            self.critic_opts[i].step()

            # ========================================================== #
            # === EQ 3: Per-agent actor gradient (deterministic PG) ===  #
            #   grad J(theta_i) ~ mean( grad_theta mu_i(o_i) *           #
            #                     grad_{a_i} Q_i(x, a_1..a_N) |a_i=mu_i(o_i) )
            #   In code: minimise  -Q_i(x, a_1, ..., mu_i(o_i), ..., a_N)
            #   ONLY agent i's action is replaced by its current actor;  #
            #   the other agents' actions come from the replay batch.    #
            # ========================================================== #
            a_i_new = self.actors[i](obs[:, i])                  # mu_i(o_i): LOCAL input only
            a_list = [act[:, j] for j in range(self.n)]           # a_j from the buffer ...
            a_list[i] = a_i_new                                   # ... except agent i
            actor_loss = -self.critics[i](x, torch.cat(a_list, dim=-1)).mean()

            self.actor_opts[i].zero_grad()
            actor_loss.backward()   # autograd does the chain rule: dQ/da_i * da_i/dtheta_i
            torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), self.grad_clip)
            self.actor_opts[i].step()   # only actor i's parameters move (critic grads are discarded)

            info[f"critic_loss_{i}"] = critic_loss.item()
            info[f"actor_loss_{i}"] = actor_loss.item()

        # ============================================================== #
        # === EQ 4: Soft target update (Polyak averaging) ===            #
        #   theta' <- tau * theta + (1 - tau) * theta'                   #
        # ============================================================== #
        for i in range(self.n):
            soft_update(self.target_actors[i], self.actors[i], self.tau)
            soft_update(self.target_critics[i], self.critics[i], self.tau)

        return info

    # ------------------------------------------------------------------ #
    def save(self, path):
        torch.save({
            "actors": [a.state_dict() for a in self.actors],
            "critics": [c.state_dict() for c in self.critics],
            "target_actors": [a.state_dict() for a in self.target_actors],
            "target_critics": [c.state_dict() for c in self.target_critics],
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location="cpu")
        for i in range(self.n):
            self.actors[i].load_state_dict(ckpt["actors"][i])
            self.critics[i].load_state_dict(ckpt["critics"][i])
            self.target_actors[i].load_state_dict(ckpt["target_actors"][i])
            self.target_critics[i].load_state_dict(ckpt["target_critics"][i])


@torch.no_grad()
def soft_update(target, source, tau):
    """EQ 4 helper: theta' <- tau * theta + (1 - tau) * theta'"""
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.mul_(1.0 - tau).add_(tau * sp)
