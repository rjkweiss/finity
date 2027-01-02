"""
Batch requests across independent Node processes with explicit evaluation
resets and automatic training resets.
Training steps replace completed rows immediately. Read final_obs from the
corresponding info entry before bootstrapping a truncation.
Evaluation steps leave resets to the caller.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from finity_env import DEFAULT_CMD, FinityEnvClient

logger = logging.getLogger(__name__)


class FinityVecEnv:
    """
    Manage multiple duel clients and preserve environment order
    across batched requests.
    """
    def __init__(
        self,
        n_envs: int,
        command: str = DEFAULT_CMD,
        config: dict | None = None,
        base_seed: int = 0,
        cwd: str | None = None,
    ):
        """
        Launch independent environment processes and cache shared dimensions.
        Args:
            n_envs: Number of clients to start.
            command: Node environment server command.
            config: Environment settings copied for each client.
            base_seed: Starting seed for independent streams.
            cwd: Working directory for subprocesses.
        Returns:
            None.
        """
        self.n = n_envs
        base = dict(config or {})

        def make(i: int) -> FinityEnvClient:
            """
            Start an individually seeded client.
            Args:
                i: Zero-based environment index.
            Returns:
                Initialized FinityEnvClient.
            """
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
        Send all selected resets before reading their replies.
        Args:
            indices: Client indices to reset.
            seeds: Optional seeds aligned with indices.
            seats: Optional learner seats aligned with indices.
            opponents: Optional opponent profiles aligned with indices.
        Returns:
            Observation and metadata pairs in the requested order.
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
        Advance selected clients without automatic resets.
        Args:
            indices: Client indices to step.
            actions: One legal action ID per supplied index.
        Returns:
            Observation, reward, termination, truncation and metadata
            tuples in request order.
        """
        for i, a in zip(indices, actions):
            self.clients[i].send_step(int(a))
        return [self.clients[i].recv_step() for i in indices]

    # ----------------- all environments (training) ------------------------- #
    def reset(self):
        """
        Start a new episode in every client.
        Returns:
            Batched observations and Boolean legal masks.
        """
        results = self.reset_envs(range(self.n))
        obs = np.stack([r[0] for r in results]).astype(np.float32, copy=False)
        masks = np.stack([r[1]["action_mask"] for r in results])
        return obs, masks

    def step(self, actions: Sequence[int]):
        """
        Advance every environment and replace terminal rows with fresh episode
        inputs.
        Args:
            actions: One action ID per client in environment order.
        Returns:
            Observations, rewards, two end flags, masks and metadata.
            Completed rows retain
            final_obs and next_info.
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
        """
        Attempt to shut down every client even if one fails.
        Returns:
            None.
        """
        for c in self.clients:
            try:
                c.close()
            except Exception:
                logger.exception(
                    "Error while closing Finity environment client"
                )
        self.clients = []

    def __enter__(self):
        """
        Enter a managed group of environment processes.
        Returns:
            This vector environment.
        """
        return self

    def __exit__(self, *exc):
        """
        Close all clients on context exit.
        Args:
            *exc: Exception type, value and traceback, or three None values.
        Returns:
            None, allowing any exception to propagate.
        """
        self.close()
