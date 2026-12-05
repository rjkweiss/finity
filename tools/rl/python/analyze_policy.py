"""
Finity RL - what does a trained policy actually do?

    python tools/rl/python/analyze_policy.py runs/baseline-easy-s1/ckpt_20.pt
        runs/baseline-easy-s1/final.pt

For each checkpoint it plays paired-seat games with the greedy policy against
random and Easy, and counts the learner's moves by type: how many rings,
bridges, reversals, removals and blocker moves per game. Compare with Easy's
own mix from the ladder (rings 43%, bridges 51%). Needs the Node server like
the tests (run from the repo root).
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from evaluation import evaluate_paired
from finity_env import DEFAULT_CMD
from policy import MaskedActorCritic, pick_device
from train_ppo import make_act_fn
from vec_env import FinityVecEnv

BLOCKS = (
    "ring", "basePost", "arrow", "reverse", "arrowRemove",
    "blockerRemove", "blockerMove"
)


def block_starts(spec: dict) -> np.ndarray:
    """
    First action index of each move type, in BLOCKS order
    (the layout comes from the server, not from here).
    """
    offsets = spec["actionBlocks"]
    return np.array([offsets[name] for name in BLOCKS])


def count_by_block(actions: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """
    How many of `actions` fall in each move type's index range.
    """
    which = np.searchsorted(starts, actions, side="right") - 1
    return np.bincount(which, minlength=len(starts))


def counting(act_fn, starts: np.ndarray, counts: np.ndarray):
    """
    Wrap a policy so every move the learner makes is tallied by
    type into `counts`.
    """

    def wrapped(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        actions = act_fn(obs, masks)
        live = obs.any(axis=1)
        counts[:] += count_by_block(actions[live], starts)
        return actions

    return wrapped


def load(path: str, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = MaskedActorCritic(
        ckpt["obs_dim"],
        ckpt["action_count"],
        ckpt["config"]["hidden"]
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["iteration"], ckpt["env_steps"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--opponents", nargs="+", default=["random", "easy"])
    p.add_argument("--pairs", type=int, default=25)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--device", default="mps")
    p.add_argument("--env-cmd", default=DEFAULT_CMD)
    args = p.parse_args()

    device = pick_device(args.device)
    header = (
        f"{'checkpoint':<12}{'vs':<8}{'score':>6}{'W':>4}{'L':>4}{'D':>4}"
        f"{'moves/game':>11}  "
        + "".join(f"{b[:9]:>10}" for b in BLOCKS)
    )
    print(header)
    with FinityVecEnv(
        args.envs,
        args.env_cmd,
        {"opponents": [{"kind": "easy"}], "maxMoves": 300},
        base_seed=424_242
    ) as env:
        starts = block_starts(env.spec)
        for path in args.checkpoints:
            model, iteration, _env_steps = load(path, device)
            base = make_act_fn(model, device)
            for opponent in args.opponents:
                counts = np.zeros(len(BLOCKS), dtype=np.int64)

                counts = np.zeros(len(BLOCKS), dtype=np.int64)
                r = evaluate_paired(
                    env,
                    counting(base, starts, counts),
                    opponent,
                    args.pairs,
                    seed0=10_000
                )
                total = counts.sum()
                shares = (
                    "".join(f"{100 * c / total:>9.1f}%" for c in counts)
                    if total
                    else ""
                )
                print(
                    f"{'it ' + str(iteration):<12}{opponent:<8}"
                    f"{r['score']:>6.3f}{r['wins']:>4}{r['losses']:>4}"
                    f"{r['draws']:>4}{total / max(r['games'], 1):>11.1f}  "
                    f"{shares}"
                )


if __name__ == "__main__":
    main()
