"""
Collect masked learner decisions and bootstrap move-cap truncations before
storing a PPO rollout.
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
    Fill a rollout and log unadjusted environment rewards separately from
    bootstrapped training rewards.
    Args:
        env: Vector environment with automatic episode reset.
        buf: Rollout buffer to fill in place.
        episodes: Episode statistics to update.
        act_fn: Policy returning actions, log probabilities and values.
        value_fn: Critic returning one estimate per observation.
        obs: Initial batch of NumPy observations.
        masks: Initial legal action masks.
        gamma: Discount for bootstrapping truncated games.
    Returns:
        Observations and masks from which to continue collecting.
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
