"""
Measure policy performance in matched-seed games with each learner seat and
report outcome counts and uncertainty.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from ppo_core import ci95_halfwidth
from vec_env import FinityVecEnv

ActFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def evaluate_paired(
    vec_env: FinityVecEnv,
    act_fn: ActFn,
    opponent: str,
    pairs: int,
    seed0: int = 10_000,
    max_batches: int = 100_000,
) -> dict:
    """
    Run each seed from both seats. Draws, repetitions and move caps earn
    half a point.
    Args:
        vec_env: Vector environment used to schedule active games.
        act_fn: Policy mapping padded observations and masks to action IDs.
        opponent: Environment opponent profile.
        pairs: Number of seeds, each used twice.
        seed0: First seed in the consecutive evaluation range.
        max_batches: Maximum action batches allowed before stopping.
    Returns:
        Outcome counts, seat scores, aggregate score, interval estimate
        and game lengths.
    Raises:
        RuntimeError: The batch limit expires before the requested
        evaluation finishes.
    """
    jobs = [
        (seed0 + p, seat) for p in range(pairs) for seat in ("cyan", "yellow")
    ]
    n = vec_env.n
    obs = np.zeros((n, vec_env.obs_dim), dtype=np.float32)
    pad = np.zeros(vec_env.action_count, dtype=bool)
    pad[0] = True
    masks = np.tile(pad, (n, 1))
    active = [False] * n
    tally = {"wins": 0, "losses": 0, "draws": 0, "repetition": 0, "capped": 0}
    by_seat = {"cyan": [0, 0], "yellow": [0, 0]}  # [score sum, games]
    plies: list[int] = []

    def record(info: dict, truncated: bool) -> None:
        """
        Accumulate an episode's result, seat score and length.
        Args:
            info: Final environment metadata.
            truncated: Whether only the move cap ended the episode.
        Returns:
            None.
        """
        outcome, reason = info["outcome"], info["endReason"]
        if reason == "repetition":
            tally["repetition"] += 1
            points = 0.5
        elif truncated:
            tally["capped"] += 1
            points = 0.5
        elif outcome == "win":
            tally["wins"] += 1
            points = 1.0
        elif outcome == "loss":
            tally["losses"] += 1
            points = 0.0
        else:
            tally["draws"] += 1
            points = 0.5
        by_seat[info["seat"]][0] += points
        by_seat[info["seat"]][1] += 1
        plies.append(int(info["plies"]))

    for _ in range(max_batches):
        idle = [i for i in range(n) if not active[i]]
        take = idle[: len(jobs)]
        if take:
            batch = [jobs.pop(0) for _ in take]
            results = vec_env.reset_envs(
                take,
                seeds=[s for s, _ in batch],
                seats=[seat for _, seat in batch],
                opponents=[opponent] * len(take),
            )
            for i, (o, info) in zip(take, results):
                obs[i], masks[i], active[i] = o, info["action_mask"], True
        live = [i for i in range(n) if active[i]]
        if not live:
            break

        actions = np.asarray(act_fn(obs, masks))
        steps = vec_env.step_envs(live, actions[live])
        for i, (o, _r, terminated, truncated, info) in zip(live, steps):
            if terminated or truncated:
                record(info, truncated and not terminated)
                active[i], obs[i], masks[i] = False, 0.0, pad
            else:
                obs[i], masks[i] = o, info["action_mask"]
    else:
        raise RuntimeError("evaluate_paired did not finish within max_batches")

    games = sum(tally.values())
    points = sum(s for s, _ in by_seat.values())
    score = points / games if games else float("nan")
    return {
        "opponent": opponent,
        "pairs": pairs,
        "games": games,
        **tally,
        "score": score,
        "ci95": ci95_halfwidth(score, games),
        "score_cyan": (
            by_seat["cyan"][0] / by_seat["cyan"][1]
            if by_seat["cyan"][1]
            else float("nan")
        ),
        "score_yellow": (
            by_seat["yellow"][0] / by_seat["yellow"][1]
            if by_seat["yellow"][1]
            else float("nan")
        ),
        "mean_plies": float(np.mean(plies)) if plies else float("nan"),
    }
