"""Small helpers: seeding, environment creation, exploration-noise schedule."""
import random

import numpy as np
import torch
from mpe2 import simple_spread_v4   # verified: mpe2 1.2.0 ships simple_spread_v4 (no v3)


def set_seed(seed):
    """Fix every random number generator we use, so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # (the environment is seeded separately, via env.reset(seed=...))


def make_env(render_mode=None, n_agents=2, max_cycles=25, benchmark_data=False):
    """MPE2 Simple Spread, PettingZoo Parallel API, N=2, continuous actions.

    Verified spaces (per agent):
        observation_space = Box(-inf, inf, (12,))
        action_space      = Box(0.0, 1.0, (5,))   -> [no_op, left, right, down, up]

    benchmark_data=True only adds diagnostics to the info dict (dynamics and rewards
    are unchanged): infos[agent]["benchmark_data"] =
        (reward, collisions, sum of min landmark distances, landmarks covered within 0.1)
    """
    return simple_spread_v4.parallel_env(
        N=n_agents,
        max_cycles=max_cycles,
        continuous_actions=True,
        render_mode=render_mode,
        benchmark_data=benchmark_data,
    )


def noise_std_at(episode, start, end, decay_episodes):
    """Gaussian exploration std, decayed linearly from `start` to `end`."""
    frac = min(1.0, episode / max(1, decay_episodes))
    return start + frac * (end - start)
