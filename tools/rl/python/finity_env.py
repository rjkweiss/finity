"""
Finity RL - Python client for the headless environment.

Talks to tools/rl/env-server.ts over a pipe (one JSON object per line). One
client = one Node process = one environment. For several environments in
parallel use FinityVecEnv (vec_env.py), which drives many clients at once.

Follows the Gymnasium return shapes (reset -> obs, info; step -> obs, reward,
terminated, truncated, info) without importing gymnasium. The legal-action mask
is `action_masks()` (the name sb3-contrib's MaskablePPO looks for) and also
`info["action_mask"]`.

Every call has a send half and a receive half (`send_step` / `recv_step`, and
the same for reset). The blocking `step` and `reset` are just the two halves
back to back. Splitting them lets a caller write requests to many Node
processes first and read the replies after, so the environments run
in parallel.

Smoke test:
    python tools/rl/python/finity_env.py --episodes 20 --opponent easy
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
    """The server answered with an error line."""

    def __init__(self, message: str, kind: str):
        super().__init__(f"{kind}: {message}")
        self.kind = kind


class FinityEnvClient:
    def __init__(
        self, command: str = DEFAULT_CMD,
        config: dict | None = None,
        cwd: str | None = None
    ):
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
        line = self._proc.stdout.readline()
        if not line:
            raise EnvError(
                "env server closed its output (did it crash? see stderr)",
                "closed"
            )
        return json.loads(line)

    def _write(self, request: dict) -> None:
        self._proc.stdin.write(json.dumps(request) + "\n")
        self._proc.stdin.flush()

    @staticmethod
    def _check(reply: dict) -> dict:
        if "error" in reply:
            raise EnvError(reply["error"], reply.get("kind", "unknown"))
        return reply

    def _call(self, request: dict) -> dict:
        self._write(request)
        return self._check(self._read())

    def _unpack(self, reply: dict) -> np.ndarray:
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
        opponent: str | None = None
    ) -> None:
        request: dict[str, Any] = {"cmd": "reset"}
        if seed is not None:
            request["seed"] = int(seed)
        if seat is not None:
            request["seat"] = seat
        if opponent is not None:
            request["opponent"] = opponent
        self._write(request)

    def recv_reset(self):
        reply = self._check(self._read())
        return self._unpack(reply), reply["info"]

    def send_step(self, action: int) -> None:
        self._write({"cmd": "step", "action": int(action)})

    def recv_step(self):
        reply = self._check(self._read())
        obs = self._unpack(reply)
        return (
            obs,
            float(reply["reward"]),
            bool(reply["terminated"]),
            bool(reply["truncated"]),
            reply["info"]
        )

    # --------------- environment API: blocking -------------------- #
    def reset(
        self,
        seed: int | None = None,
        seat: str | None = None,
        opponent: str | None = None
    ):
        self.send_reset(seed, seat, opponent)
        return self.recv_reset()

    def step(self, action: int):
        self.send_step(action)
        return self.recv_step()

    def action_masks(self) -> np.ndarray:
        return self._mask.copy()

    def close(self) -> None:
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
        return self

    def __exit__(self, *exc):
        self.close()


def _smoke(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    config = {
        "opponents": [{"kind": args.opponent}],
        "seed": args.seed,
        "maxMoves": args.max_moves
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
