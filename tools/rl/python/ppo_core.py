"""
Finity RL - the PPO pieces that need no PyTorch.

Kept in plain numpy on purpose: the arithmetic that is easiest to get subtly
wrong (advantages, episode bookkeeping) is tested without a GPU stack, and the
torch code in train_ppo.py stays thin.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generalised advantage estimation over a (T, N) rollout.

    rewards[t], values[t]: reward received after acting at step t, and V of the
        observation acted on.
    dones[t]: 1 if the episode ENDED with step t (nothing follows it), else 0.
        A time-limit cut must be bootstrapped into rewards[t] beforehand
        (reward + gamma * V(final observation)) and then marked done here.
    last_values: V of the observation after the final step, shape (N,).

    Returns (advantages, returns), each (T, N); returns = advantages + values.
    """
    steps = rewards.shape[0]
    advantages = np.zeros_like(rewards, dtype=np.float32)
    running = np.zeros_like(last_values, dtype=np.float32)
    for t in reversed(range(steps)):
        next_values = last_values if t == steps - 1 else values[t + 1]
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * alive - values[t]
        running = delta + gamma * lam * alive * running
        advantages[t] = running
    return advantages, advantages + values


def explained_variance(predicted: np.ndarray, target: np.ndarray) -> float:
    """
    1 means the value function explains the returns perfectly,
    0 means no better than a constant.
    """
    var = np.var(target)
    if var == 0:
        return float("nan")
    return float(1.0 - np.var(target - predicted) / var)


class RolloutBuffer:
    """
    Fixed-size storage for one iteration: n_steps decisions from each of
    n_envs environments.
    """

    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        obs_dim: int,
        action_count: int
    ):
        self.n_steps, self.n_envs = n_steps, n_envs
        self.obs = np.zeros((n_steps, n_envs, obs_dim), dtype=np.float32)
        self.masks = np.zeros((n_steps, n_envs, action_count), dtype=bool)
        self.actions = np.zeros((n_steps, n_envs), dtype=np.int64)
        self.logprobs = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.rewards = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.dones = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.values = np.zeros((n_steps, n_envs), dtype=np.float32)

    def add(
        self, t, obs, masks, actions, logprobs, rewards, dones, values
    ) -> None:
        self.obs[t], self.masks[t], self.actions[t] = obs, masks, actions
        (
            self.logprobs[t],
            self.rewards[t],
            self.dones[t],
            self.values[t],
        ) = logprobs, rewards, dones, values

    @property
    def size(self) -> int:
        return self.n_steps * self.n_envs

    def flat(self, name: str) -> np.ndarray:
        """One array over all n_steps * n_envs decisions (time-major)."""
        a = getattr(self, name)
        return a.reshape((self.size,) + a.shape[2:])


@dataclass
class EpisodeRecord:
    outcome: str            # win | loss | draw, from the learner's side
    end_reason: str
    plies: int              # moves by both sides
    learner_steps: int      # decisions the learner made
    episode_return: float   # sum of rewards the learner received (inc shaping)
    shaping_return: float   # the part of return that came from reward shaping
    opponent: str
    seat: str


class EpisodeLog:
    """
    Tracks returns and lengths per environment and keeps the
    last `window` finished episodes.
    """

    def __init__(self, n_envs: int, window: int = 200):
        self._ret = np.zeros(n_envs, dtype=np.float64)
        self._len = np.zeros(n_envs, dtype=np.int64)
        self._shape = np.zeros(n_envs, dtype=np.float64)
        self.recent: deque[EpisodeRecord] = deque(maxlen=window)
        self.total = 0

    def step(
        self,
        rewards: np.ndarray,
        done: np.ndarray,
        infos: list[dict]
    ) -> int:
        """
        Record one batch step; returns how many episodes finished in it.
        """
        self._ret += rewards
        self._len += 1
        self._shape += np.array([info.get("shaping", 0.0) for info in infos])
        finished = 0
        for i in np.flatnonzero(done):
            info = infos[i]
            self.recent.append(EpisodeRecord(
                outcome=str(info["outcome"]),
                end_reason=str(info["endReason"]),
                plies=int(info["plies"]),
                learner_steps=int(self._len[i]),
                episode_return=float(self._ret[i]),
                shaping_return=float(self._shape[i]),
                opponent=str(info["opponent"]),
                seat=str(info["seat"]),
            ))
            self._ret[i] = 0.0
            self._len[i] = 0
            self._shape[i] = 0.0
            finished += 1
        self.total += finished
        return finished

    def summary(self) -> dict:
        n = len(self.recent)
        if n == 0:
            return {"episodes_window": 0}

        def count(f):
            return sum(1 for r in self.recent if f(r)) / n

        return {
            "episodes_window": n,
            "win_rate": count(lambda r: r.outcome == "win"),
            "loss_rate": count(lambda r: r.outcome == "loss"),
            "draw_rate": count(lambda r: r.outcome == "draw"),
            "repetition_rate": count(lambda r: r.end_reason == "repetition"),
            "capped_rate": count(lambda r: r.end_reason == "move_cap"),
            "mean_learner_steps": float(
                np.mean([r.learner_steps for r in self.recent])),
            "mean_return": float(
                np.mean([r.episode_return for r in self.recent])),
            "mean_shaping_return": float(
                np.mean([r.shaping_return for r in self.recent])),
        }


def ci95_halfwidth(score: float, games: int) -> float | None:
    """
    Normal-approximation half-width, the same kind of interval
    selfplay.ts prints.
    """
    if games == 0:
        return None
    return float(
        1.96 * np.sqrt(max(score * (1 - score), 0.0) / games)
    )
