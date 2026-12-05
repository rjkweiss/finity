"""
Tests for rollout.py against the real Node environment, with a numpy
stand-in for the network.
"""
import os

import numpy as np
from finity_env import DEFAULT_CMD
from ppo_core import EpisodeLog, RolloutBuffer
from rollout import collect_rollout
from vec_env import FinityVecEnv

CMD = os.environ.get("FINITY_ENV_CMD", DEFAULT_CMD)
GAMMA, CONSTANT_VALUE = 0.9, 0.5


def make_policy(seed):
    rng = np.random.default_rng(seed)

    def act_fn(obs, masks):
        actions = np.array(
            [rng.choice(np.flatnonzero(m)) for m in masks],
            dtype=np.int64
        )
        return (
            actions,
            np.full(len(actions), -1.0, np.float32),
            np.full(len(actions), CONSTANT_VALUE, np.float32)
        )

    return act_fn, (lambda o: np.full(len(o), CONSTANT_VALUE, np.float32))


def run(max_moves, steps=24, n=2):
    act_fn, value_fn = make_policy(0)
    with FinityVecEnv(
        n,
        CMD,
        {"opponents": [{"kind": "random"}], "maxMoves": max_moves},
        base_seed=5
    ) as env:
        buf = RolloutBuffer(steps, n, env.obs_dim, env.action_count)
        log = EpisodeLog(n)
        obs, masks = env.reset()
        obs, masks = collect_rollout(
            env, buf, log, act_fn, value_fn, obs, masks, GAMMA)
    return buf, log, obs, masks


def test_every_stored_action_was_legal_and_the_buffer_is_full():
    buf, _, obs, masks = run(max_moves=300)
    for t in range(buf.n_steps):
        for e in range(buf.n_envs):
            assert buf.masks[t, e, buf.actions[t, e]]
    assert obs.shape == (2, buf.obs.shape[2]) and masks.any(axis=1).all()


def test_a_move_cap_cut_is_bootstrapped_and_marks_the_end_of_the_chain():
    # 6 plies is too short for anyone to win, so every episode
    # here ends at the cap.
    buf, log, _, _ = run(max_moves=6)
    cut_steps = int(((buf.dones == 1) & np.isclose(
        buf.rewards, GAMMA * CONSTANT_VALUE)).sum())
    assert cut_steps >= 2
    move_cap_episodes = sum(
        1 for r in log.recent if r.end_reason == "move_cap"
    )
    assert cut_steps == move_cap_episodes == int(buf.dones.sum())
    assert np.isclose(buf.rewards[buf.dones == 0], 0.0).all()
    assert all(r.episode_return == 0.0 for r in log.recent)


def test_a_real_ending_is_not_bootstrapped():
    buf, log, _, _ = run(max_moves=300, steps=40)
    ended = buf.dones == 1
    assert ended.any()
    assert np.isclose(buf.rewards[ended], 0.0).all()
    assert all(
        r.end_reason in ("forced_draw", "path_complete", "repetition")
        for r in log.recent
    )


if __name__ == "__main__":
    tests = [
        (k, v)
        for k, v in sorted(globals().items()) if k.startswith("test_")
    ]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")
