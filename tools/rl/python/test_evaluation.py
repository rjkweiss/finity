"""
Tests for evaluation.py with a stand-in policy (no PyTorch). Needs the Node
env server like test_vec_env.py.
"""
import os

import numpy as np
from evaluation import evaluate_paired
from finity_env import DEFAULT_CMD
from vec_env import FinityVecEnv

CMD = os.environ.get("FINITY_ENV_CMD", DEFAULT_CMD)


def run(pairs=6, n_envs=4, opponent="random"):
    seen_shapes = set()

    def act_fn(obs, masks):
        seen_shapes.add((obs.shape, masks.shape))
        return np.array([int(np.flatnonzero(m)[0]) for m in masks])

    with FinityVecEnv(
        n_envs,
        CMD,
        {"opponents": [{"kind": "random"}]},
        base_seed=3
    ) as env:
        result = evaluate_paired(env, act_fn, opponent, pairs)
        return result, seen_shapes, env


def test_plays_every_pair_from_both_seats_and_the_tally_adds_up():
    result, _, _ = run()
    assert result["games"] == 12
    assert (
        result["wins"]
        + result["losses"]
        + result["draws"]
        + result["repetition"]
        + result["capped"]
        == 12
    )
    assert 0.0 <= result["score"] <= 1.0
    assert result["pairs"] == 6 and result["opponent"] == "random"


def test_the_policy_always_sees_a_full_batch():
    _, shapes, env = run(pairs=5, n_envs=4)
    assert shapes == {((4, env.obs_dim), (4, env.action_count))}


def test_same_seeds_give_the_same_result():
    a, _, _ = run()
    b, _, _ = run()
    assert a == b


if __name__ == "__main__":
    tests = [
        (k, v)
        for k, v in sorted(globals().items()) if k.startswith("test_")
    ]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")
