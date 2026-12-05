"""
Finity RL - collecting one rollout (numpy; network is passed in as 2 functions)

Separate from train_ppo.py so the bookkeeping that is easiest to get wrong, the
move-cap bootstrap and the episode accounting, can be tested against the real
environment without PyTorch.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from ppo_core import EpisodeLog, RolloutBuffer

# act_fn(obs, masks)  -> (actions int64 (n,), logprobs (n,), values (n,))
ActFn = Callable[[np.ndarray, np.ndarray], tuple]
# value_fn(obs) -> values (n,)
ValueFn = Callable[[np.ndarray], np.ndarray]


def collect_rollout(
    env,
    buf: RolloutBuffer,
    episodes: EpisodeLog,
    act_fn: ActFn,
    value_fn: ValueFn,
    obs: np.ndarray,
    masks: np.ndarray,
    gamma: float
):
    """
    Fill `buf` with buf.n_steps decisions from every environment;
    returns the (obs, masks) to continue from.
    """
    for t in range(buf.n_steps):
        actions, logps, values = act_fn(obs, masks)
        (
            next_obs,
            env_rewards,
            terminated,
            truncated,
            next_masks,
            infos,
        ) = env.step(actions)
        done = terminated | truncated

        # A move-cap cut is a harness limit, not an ending of the game: the
        # learner is credited with the discounted value of the position
        # where play stopped. The chain is still cut (done = 1) below.
        rewards = env_rewards.copy()
        cut = truncated & ~terminated
        if cut.any():
            final = next_obs.copy()
            for i in np.flatnonzero(cut):
                final[i] = infos[i]["final_obs"]
            rewards[cut] += gamma * value_fn(final)[cut]

        buf.add(
            t,
            obs,
            masks,
            actions,
            logps,
            rewards,
            done.astype(np.float32),
            values
        )
        episodes.step(env_rewards, done, infos)
        obs, masks = next_obs, next_masks
    return obs, masks
