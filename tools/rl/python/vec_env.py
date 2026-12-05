"""
Finity RL - several environments in parallel.

One FinityEnvClient is one Node process. FinityVecEnv owns N of them and
steps them together: it writes every request first, then reads every reply,
so the Node processes (and their Easy/Medium opponents) run at the same time
on different cores. Two ways to drive it:

    - training: reset() and step(actions). A finished episode is replaced at
        once by the next one, so the batch always has N rows (fixed shapes,
        which matters on MPS). The finished episode's last observation is kept
        in infos[i]["final_obs"].
    - evaluation: reset_envs() and step_envs() address chosen environments by
        index and never auto-reset, so a caller can hand out its own
        seeds and seats.

Each environment gets its own seed stream (base_seed + i), so the
N environments play different games while the whole set stays reproducible
from base_seed.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from finity_env import DEFAULT_CMD, FinityEnvClient

logger = logging.getLogger(__name__)


class FinityVecEnv:
    def __init__(
        self,
        n_envs: int,
        command: str = DEFAULT_CMD,
        config: dict | None = None,
        base_seed: int = 0,
        cwd: str | None = None,
    ):
        self.n = n_envs
        base = dict(config or {})

        def make(i: int) -> FinityEnvClient:
            cfg = dict(base)
            cfg["seed"] = int(base_seed) + i
            return FinityEnvClient(command, cfg, cwd)

        # Node processes take a second or two to start; start them together.
        self.clients: list[FinityEnvClient] = []
        with ThreadPoolExecutor(max_workers=n_envs) as pool:
            futures = [pool.submit(make, i) for i in range(n_envs)]
            errors = []
            for f in futures:
                error = f.exception()
                if error is None:
                    self.clients.append(f.result())
                else:
                    errors.append(error)
        if errors:
            self.close()
            raise errors[0]
        self.obs_dim = self.clients[0].obs_dim
        self.action_count = self.clients[0].action_count
        self.spec = self.clients[0].spec

    # ---- addressed by index (evaluation, and the building blocks) -------- #
    def reset_envs(
        self,
        indices: Sequence[int],
        seeds: Sequence[int | None] | None = None,
        seats: Sequence[str | None] | None = None,
        opponents: Sequence[str | None] | None = None,
    ):
        """
        Reset the chosen environments; returns [(obs, info), ...] in the
        same order.
        """
        for k, i in enumerate(indices):
            self.clients[i].send_reset(
                None if seeds is None else seeds[k],
                None if seats is None else seats[k],
                None if opponents is None else opponents[k],
            )
        return [self.clients[i].recv_reset() for i in indices]

    def step_envs(self, indices: Sequence[int], actions: Sequence[int]):
        """
        Step the chosen environments;
        returns [(obs, reward, terminated, truncated, info), ...].
        No auto-reset.
        """
        for i, a in zip(indices, actions):
            self.clients[i].send_step(int(a))
        return [self.clients[i].recv_step() for i in indices]

    # ----------------- all environments (training) ------------------------- #
    def reset(self):
        """
        Reset every environment from its own stream.
        Returns obs (n, obs_dim), masks (n, actions).
        """
        results = self.reset_envs(range(self.n))
        obs = np.stack([r[0] for r in results]).astype(np.float32, copy=False)
        masks = np.stack([r[1]["action_mask"] for r in results])
        return obs, masks

    def step(self, actions: Sequence[int]):
        """
        Step every environment once and auto-reset the finished ones.

        Returns obs, rewards, terminated, truncated, masks, infos. For a
        finished environment, obs and masks already belong to its NEXT episode,
        and infos[i]["final_obs"] holds the observation the finished episode
        ended on.
        """
        results = self.step_envs(range(self.n), actions)
        obs = np.empty((self.n, self.obs_dim), dtype=np.float32)
        masks = np.empty((self.n, self.action_count), dtype=bool)
        rewards = np.empty(self.n, dtype=np.float32)
        terminated = np.empty(self.n, dtype=bool)
        truncated = np.empty(self.n, dtype=bool)
        infos: list[dict] = []
        done: list[int] = []
        for i, (o, r, te, tr, info) in enumerate(results):
            obs[i] = o
            masks[i] = info["action_mask"]
            rewards[i] = r
            terminated[i], truncated[i] = te, tr
            infos.append(info)
            if te or tr:
                info["final_obs"] = o
                done.append(i)
        if done:
            for i, (o, info2) in zip(done, self.reset_envs(done)):
                obs[i] = o
                masks[i] = info2["action_mask"]
                infos[i]["next_info"] = info2
        return obs, rewards, terminated, truncated, masks, infos

    def close(self) -> None:
        for c in self.clients:
            try:
                c.close()
            except Exception:
                logger.exception(
                    "Error while closing Finity environment client"
                )
        self.clients = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
