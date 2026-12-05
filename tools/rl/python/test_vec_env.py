"""
Tests for vec_env.py. They start real Node env servers.

Run from the repo root:   python tools/rl/python/test_vec_env.py   (or pytest)
Set FINITY_ENV_CMD to change the server command
(default: npx tsx tools/rl/env-server.ts).
"""
import os

import numpy as np
from finity_env import DEFAULT_CMD
from vec_env import FinityVecEnv

CMD = os.environ.get("FINITY_ENV_CMD", DEFAULT_CMD)


def make(n, opponent="random", seed=0, max_moves=300):
    return FinityVecEnv(
        n,
        CMD,
        {"opponents": [{"kind": opponent}], "maxMoves": max_moves},
        base_seed=seed
    )


def first_legal(masks):
    return np.array([int(np.flatnonzero(m)[0]) for m in masks])


def test_reset_shapes_and_masks():
    with make(3) as env:
        obs, masks = env.reset()
        assert obs.shape == (3, env.obs_dim) and obs.dtype == np.float32
        assert masks.shape == (3, env.action_count) and masks.dtype == bool
        assert masks.any(axis=1).all()


def test_environments_play_different_games():
    with make(3) as env:
        obs, _ = env.reset()
        assert not (obs[0] == obs[1]).all() or not (obs[1] == obs[2]).all()


def test_step_autoresets_finished_episodes_and_keeps_the_final_observation():
    rng = np.random.default_rng(0)
    finished = 0
    with make(3) as env:
        obs, masks = env.reset()
        for _ in range(200):
            actions = np.array([rng.choice(np.flatnonzero(m)) for m in masks])
            obs, rewards, term, trunc, masks, infos = env.step(actions)
            assert obs.shape == (3, env.obs_dim) and masks.any(axis=1).all()
            for i in np.flatnonzero(term | trunc):
                finished += 1
                assert infos[i]["final_obs"].shape == (env.obs_dim,)
                assert infos[i]["outcome"] in ("win", "loss", "draw")
                assert "next_info" in infos[i]
            assert (np.abs(rewards) <= 1).all()
    assert finished >= 3


def test_same_base_seed_replays_the_same_batches():
    def trace():
        out = []
        with make(2, seed=7) as env:
            obs, masks = env.reset()
            out.append(obs.sum())
            for _ in range(60):
                obs, _r, _te, _tr, masks, _i = env.step(first_legal(masks))
                out.append(round(float(obs.sum()), 4))
        return out
    assert trace() == trace()


def test_explicit_seed_gives_the_same_pattern_from_both_seats():
    with make(2) as env:
        (a, _), (b, _) = env.reset_envs(
            [0, 1],
            seeds=[5, 5],
            seats=["cyan", "yellow"],
            opponents=["random", "random"]
        )
        g = env.spec["globals"]["offset"]
        names = env.spec["globalFeatureNames"]
        pattern = slice(
            g + names.index("pattern_0_black"),
            g + names.index("pattern_7_black") + 1
        )
        assert (a[pattern] == b[pattern]).all()
        seat = g + names.index("first_seat")
        assert (a[seat], b[seat]) == (1.0, 0.0)


if __name__ == "__main__":
    tests = [
        (k, v)
        for k, v in sorted(globals().items()) if k.startswith("test_")
    ]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")
