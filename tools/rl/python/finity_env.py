"""
Control one headless TypeScript duel over a JSON-lines subprocess protocol
and expose NumPy observations and masks.

Use one client per Node process. reset and step block for the matching reply.
The split send and receive methods let a vector environment overlap requests.
"""

from __future__ import annotations

import argparse
import json
import random
import shlex
import subprocess
import sys
import time
from typing import Any

import numpy as np

DEFAULT_CMD = "npx tsx tools/rl/env-server.ts"


class EnvError(RuntimeError):
    """
    Report a protocol or environment error with its server-provided category.
    """

    def __init__(self, message: str, kind: str):
        """
        Store a readable error and its machine-readable category.
        Args:
            message: Diagnostic text.
            kind: Protocol error kind.
        Returns:
            None.
        """
        super().__init__(f"{kind}: {message}")
        self.kind = kind


class FinityEnvClient:
    """
    Manage one Node environment with blocking and split send and
    receive operations.
    """

    def __init__(
        self,
        command: str = DEFAULT_CMD,
        config: dict | None = None,
        cwd: str | None = None,
    ):
        """
        Start the server, check its greeting and request the environment
        specification.
        Args:
            command: Command to split into the server process arguments.
            config: Optional init settings for opponents, seed, reward
            and limits.
            cwd: Working directory for the Node process.
        Returns:
            None.
        Raises:
            EnvError: The server sends an invalid greeting or rejects
            initialization.
        """
        self._proc = subprocess.Popen(
            shlex.split(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,  # diagnostics -> visible, protocol -> clean
            text=True,
            bufsize=1,
            cwd=cwd,
        )
        ready = self._read()
        if not ready.get("ready"):
            raise EnvError(f"unexpected first line: {ready}", "protocol")
        reply = self._call({"cmd": "init", "config": config or {}})
        self.spec: dict[str, Any] = reply["spec"]
        self.obs_dim: int = self.spec["obsDim"]
        self.action_count: int = self.spec["actionCount"]
        self._mask = np.zeros(self.action_count, dtype=bool)

    # --------------------------- protocol ------------------------------- #
    def _read(self) -> dict:
        """
        Read and decode the next response line.
        Returns:
            Decoded JSON response.
        Raises:
            EnvError: The server closes its output before replying.
        """
        line = self._proc.stdout.readline()
        if not line:
            raise EnvError(
                "env server closed its output (did it crash? see stderr)",
                "closed"
            )
        return json.loads(line)

    def _write(self, request: dict) -> None:
        """
        Write a single request and flush the input pipe.
        Args:
            request: JSON-compatible command dictionary.
        Returns:
            None.
        """
        self._proc.stdin.write(json.dumps(request) + "\n")
        self._proc.stdin.flush()

    @staticmethod
    def _check(reply: dict) -> dict:
        """
        Translate a server error payload into a Python exception.
        Args:
            reply: Decoded server reply.
        Returns:
            Original successful response.
        Raises:
            EnvError: The response includes an error.
        """
        if "error" in reply:
            raise EnvError(reply["error"], reply.get("kind", "unknown"))
        return reply

    def _call(self, request: dict) -> dict:
        """
        Perform one blocking request and check the response.
        Args:
            request: Command and arguments for the server.
        Returns:
            Successful JSON response.
        """
        self._write(request)
        return self._check(self._read())

    def _unpack(self, reply: dict) -> np.ndarray:
        """
        Rebuild the legal mask and attach a copy to the response metadata.
        Args:
            reply: Successful step or reset response with legal IDs.
        Returns:
            Float32 observation vector.
        """
        self._mask[:] = False
        self._mask[reply["legal"]] = True
        info = reply["info"]
        info["action_mask"] = self._mask.copy()
        return np.asarray(reply["obs"], dtype=np.float32)

    # ----------- environment API: send / receive halves ---------------- #
    def send_reset(
        self,
        seed: int | None = None,
        seat: str | None = None,
        opponent: str | None = None,
    ) -> None:
        """
        Request a new episode without waiting for its reply.
        Args:
            seed: Optional episode seed.
            seat: Optional learner seat, cyan or yellow.
            opponent: Optional opponent profile for this episode.
        Returns:
            None.
        """
        request: dict[str, Any] = {"cmd": "reset"}
        if seed is not None:
            request["seed"] = int(seed)
        if seat is not None:
            request["seat"] = seat
        if opponent is not None:
            request["opponent"] = opponent
        self._write(request)

    def recv_reset(self):
        """
        Receive the outstanding reset and refresh the action mask.
        Returns:
            Observation and episode metadata containing the mask.
        """
        reply = self._check(self._read())
        return self._unpack(reply), reply["info"]

    def send_step(self, action: int) -> None:
        """
        Submit a learner decision without waiting for the opponent.
        Args:
            action: Flat action ID from the current legal mask.
        Returns:
            None.
        """
        self._write({"cmd": "step", "action": int(action)})

    def recv_step(self):
        """
        Receive the outstanding transition and update the action mask.
        Returns:
            Observation, reward, termination flag, truncation flag
            and metadata.
        """
        reply = self._check(self._read())
        obs = self._unpack(reply)
        return (
            obs,
            float(reply["reward"]),
            bool(reply["terminated"]),
            bool(reply["truncated"]),
            reply["info"],
        )

    # --------------- environment API: blocking -------------------- #
    def reset(
        self,
        seed: int | None = None,
        seat: str | None = None,
        opponent: str | None = None,
    ):
        """
        Start a new duel and wait for the first learner decision.
        Args:
            seed: Optional episode seed.
            seat: Optional learner seat, cyan or yellow.
            opponent: Optional opponent profile for this episode.
        Returns:
            Initial observation and metadata including the legal mask.
        """
        self.send_reset(seed, seat, opponent)
        return self.recv_reset()

    def step(self, action: int):
        """
        Submit one learner action and wait for the resulting transition.
        Args:
            action: Flat action ID valid for the current observation.
        Returns:
            Observation, reward, termination flag, truncation flag
            and metadata.
        Raises:
            EnvError: The environment rejects the action or episode state.
        """
        self.send_step(action)
        return self.recv_step()

    def action_masks(self) -> np.ndarray:
        """
        Read the legal choices from the latest response.
        Returns:
            Independent Boolean mask indexed by action ID.
        """
        return self._mask.copy()

    def close(self) -> None:
        """
        Request shutdown and stop a process that fails to exit after the
        acknowledgement.
        Returns:
            None.
        """
        if self._proc.poll() is None:
            try:
                self._call({"cmd": "close"})
            except (EnvError, BrokenPipeError, ValueError):
                pass
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def __enter__(self):
        """
        Enter a managed session.
        Returns:
            This initialized environment client.
        """
        return self

    def __exit__(self, *exc):
        """
        Close the environment when the context ends.
        Args:
            *exc: Exception type, value and traceback, or three None values.
        Returns:
            None, allowing any exception to propagate.
        """
        self.close()


def _smoke(args: argparse.Namespace) -> None:
    """
    Exercise complete episodes through the subprocess API and print
    their outcomes.
    Args:
        args: Parsed smoke-test command options.
    Returns:
        None.
    """
    rng = random.Random(args.seed)
    config = {
        "opponents": [{"kind": args.opponent}],
        "seed": args.seed,
        "maxMoves": args.max_moves,
    }
    outcomes: dict[str, int] = {}
    reasons: dict[str, int] = {}
    steps = 0
    started = time.perf_counter()
    with FinityEnvClient(args.command, config) as env:
        print(f"obs_dim={env.obs_dim} action_count={env.action_count}")
        for _ in range(args.episodes):
            _obs, info = env.reset()
            done = False
            while not done:
                legal = np.flatnonzero(env.action_masks())
                _obs, _reward, terminated, truncated, info = env.step(
                    int(rng.choice(legal))
                )
                steps += 1
                done = terminated or truncated
            outcomes[str(info["outcome"])] = outcomes.get(
                str(info["outcome"]), 0) + 1
            reasons[str(info["endReason"])] = reasons.get(
                str(info["endReason"]), 0) + 1
    secs = time.perf_counter() - started
    print(f"episodes={args.episodes} steps={steps} {steps / secs:.1f} steps/s")
    print(f"outcomes={outcomes} end_reasons={reasons}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument(
        "--opponent",
        default="easy",
        choices=["random", "weighted", "easy", "medium"]
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-moves", type=int, default=300)
    p.add_argument("--command", default=DEFAULT_CMD)
    _smoke(p.parse_args())
