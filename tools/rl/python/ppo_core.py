"""
Compute PPO advantages in NumPy, store time-major rollouts and
summarize recently completed episodes.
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
    Accumulate generalized advantages backward while cutting traces at episode
    boundaries.
    Args:
        rewards: Reward matrix by step and environment, including any
        truncation bootstrap.
        values: Pre-action critic estimates with the same shape.
        dones: Boundary indicators after each action.
        last_values: Bootstrap values after the last step, one per environment.
        gamma: Reward discount.
        lam: GAE trace decay.
    Returns:
        Advantages and corresponding return targets, each shaped like rewards.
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
    Measure how much target variance the predictions explain.
    Args:
        predicted: Predicted critic values.
        target: Corresponding return targets.
    Returns:
        One minus residual-to-target variance, or NaN for constant targets.
    """
    var = np.var(target)
    if var == 0:
        return float("nan")
    return float(1.0 - np.var(target - predicted) / var)


class RolloutBuffer:
    """
    Store a fixed number of synchronized learner decisions for
    each environment.
    """

    def __init__(
        self, n_steps: int, n_envs: int,
        obs_dim: int, action_count: int
    ):
        """
        Allocate time-major observation, action, reward and value arrays.
        Args:
            n_steps: Rollout length per environment.
            n_envs: Number of environments.
            obs_dim: Number of features per observation.
            action_count: Number of action IDs before masking.
        Returns:
            None.
        """
        self.n_steps, self.n_envs = n_steps, n_envs
        self.obs = np.zeros((n_steps, n_envs, obs_dim), dtype=np.float32)
        self.masks = np.zeros((n_steps, n_envs, action_count), dtype=bool)
        self.actions = np.zeros((n_steps, n_envs), dtype=np.int64)
        self.logprobs = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.rewards = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.dones = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.values = np.zeros((n_steps, n_envs), dtype=np.float32)

    def add(
        self,
        t, obs,
        masks, actions,
        logprobs, rewards,
        dones, values
    ) -> None:
        """
        Write one synchronized environment batch at a time index.
        Args:
            t: Zero-based time index.
            obs: NumPy observation matrix with one row per environment.
            masks: Boolean mask of legal action IDs per environment.
            actions: Chosen action IDs.
            logprobs: Log probabilities at collection time.
            rewards: Training rewards including any truncation adjustment.
            dones: Episode boundaries after these actions.
            values: Pre-action critic estimates.
        Returns:
            None.
        """
        self.obs[t], self.masks[t], self.actions[t] = obs, masks, actions
        (
            self.logprobs[t],
            self.rewards[t],
            self.dones[t],
            self.values[t],
        ) = (
            logprobs,
            rewards,
            dones,
            values,
        )

    @property
    def size(self) -> int:
        """
        Count all decision slots in a rollout.
        Returns:
            Steps times environment count.
        """
        return self.n_steps * self.n_envs

    def flat(self, name: str) -> np.ndarray:
        """
        Combine the time and environment axes in time-major order.
        Args:
            name: Name of a stored array.
        Returns:
            Reshaped field retaining any feature dimensions.
        """
        a = getattr(self, name)
        return a.reshape((self.size,) + a.shape[2:])


@dataclass
class EpisodeRecord:
    """
    Capture one completed learner episode's result, length,
    return and opponent details.
    """
    outcome: str  # win | loss | draw, from the learner's side
    end_reason: str
    plies: int  # moves by both sides
    learner_steps: int  # decisions the learner made
    episode_return: float  # sum of rewards the learner received (inc shaping)
    shaping_return: float  # the part of return that came from reward shaping
    opponent: str
    seat: str


class EpisodeLog:
    """
    Accumulate per-environment totals and retain a moving window of
    completed episodes.
    """

    def __init__(self, n_envs: int, window: int = 200):
        """
        Create independent counters for each environment.
        Args:
            n_envs: Number of simultaneous environment streams.
            window: Maximum number of finished episodes retained.
        Returns:
            None.
        """
        self._ret = np.zeros(n_envs, dtype=np.float64)
        self._len = np.zeros(n_envs, dtype=np.int64)
        self._shape = np.zeros(n_envs, dtype=np.float64)
        self.recent: deque[EpisodeRecord] = deque(maxlen=window)
        self.total = 0

    def step(
        self, rewards: np.ndarray,
        done: np.ndarray, infos: list[dict]
    ) -> int:
        """
        Accumulate a step and reset counters for completed episodes.
        Args:
            rewards: Raw environment rewards before value bootstrapping.
            done: Boolean completion indicators.
            infos: One metadata dictionary per environment.
        Returns:
            Count of episodes ending on this step.
        """
        self._ret += rewards
        self._len += 1
        self._shape += np.array([info.get("shaping", 0.0) for info in infos])
        finished = 0
        for i in np.flatnonzero(done):
            info = infos[i]
            self.recent.append(
                EpisodeRecord(
                    outcome=str(info["outcome"]),
                    end_reason=str(info["endReason"]),
                    plies=int(info["plies"]),
                    learner_steps=int(self._len[i]),
                    episode_return=float(self._ret[i]),
                    shaping_return=float(self._shape[i]),
                    opponent=str(info["opponent"]),
                    seat=str(info["seat"]),
                )
            )
            self._ret[i] = 0.0
            self._len[i] = 0
            self._shape[i] = 0.0
            finished += 1
        self.total += finished
        return finished

    def summary(self) -> dict:
        """
        Compute rolling outcome, length and return metrics.
        Returns:
            Metric dictionary with the number of episodes in the window.
        """
        n = len(self.recent)
        if n == 0:
            return {"episodes_window": 0}

        def count(f):
            """
            Measure how often a property occurs in the current window.
            Args:
                f: Predicate applied to a completed episode record.
            Returns:
                Fraction of recent records satisfying the predicate.
            """
            return sum(1 for r in self.recent if f(r)) / n

        return {
            "episodes_window": n,
            "win_rate": count(lambda r: r.outcome == "win"),
            "loss_rate": count(lambda r: r.outcome == "loss"),
            "draw_rate": count(lambda r: r.outcome == "draw"),
            "repetition_rate": count(lambda r: r.end_reason == "repetition"),
            "capped_rate": count(lambda r: r.end_reason == "move_cap"),
            "mean_learner_steps": float(
                np.mean([r.learner_steps for r in self.recent])
            ),
            "mean_return": float(np.mean(
                [r.episode_return for r in self.recent])),
            "mean_shaping_return": float(
                np.mean([r.shaping_return for r in self.recent])
            ),
        }


def ci95_halfwidth(score: float, games: int) -> float | None:
    """
    Estimate a normal-approximation interval around a game score.
    Args:
        score: Mean points per game on the unit interval.
        games: Number of games contributing to the score.
    Returns:
        Half-width of the approximate 95 percent interval, or None
        when unavailable.
    """
    if games == 0:
        return None
    return float(1.96 * np.sqrt(max(score * (1 - score), 0.0) / games))
