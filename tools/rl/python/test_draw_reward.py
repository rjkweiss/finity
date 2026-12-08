"""
Tests for the draw reward through the Node bridge
(needs the Node server like test_vec_env.py).
"""
import os

import numpy as np
from finity_env import DEFAULT_CMD, EnvError, FinityEnvClient
from vec_env import FinityVecEnv

CMD = os.environ.get("FINITY_ENV_CMD", DEFAULT_CMD)


def terminal_rewards(config, episodes=4):
    """
    (outcome, reward) at the end of each finished episode, random learner.
    """
    rng = np.random.default_rng(0)
    out = []
    with FinityVecEnv(2, CMD, config, base_seed=7) as env:
        _, masks = env.reset()
        while len(out) < episodes:
            actions = np.array([rng.choice(np.flatnonzero(m)) for m in masks])
            _, r, term, _, masks, infos = env.step(actions)
            for i in range(env.n):
                if term[i]:
                    out.append((infos[i]["outcome"], float(r[i])))
    return out


def test_a_draw_is_worth_what_draw_reward_says():
    plain = [
        r
        for o, r in terminal_rewards({"opponents": [{"kind": "random"}]})
        if o == "draw"
    ]
    harsh = [
        r
        for o, r in terminal_rewards(
            {"opponents": [{"kind": "random"}], "drawReward": -1}
        )
        if o == "draw"
    ]
    assert plain and harsh
    assert all(r == 0.0 for r in plain) and all(r == -1.0 for r in harsh)


def test_the_server_refuses_a_draw_reward_out_of_range():
    try:
        FinityEnvClient(CMD, {"drawReward": 5})
    except EnvError as err:
        assert err.kind == "bad_request"
        return
    raise AssertionError("accepted drawReward 5")


def test_the_learner_refuses_a_draw_reward_out_of_range():
    from train_ppo import (
        PPOConfig,
    )

    for bad in (-1.5, 2.0):
        try:
            PPOConfig(draw_reward=bad).validate()
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    tests = [
        (k, v)
        for k, v in sorted(globals().items()) if k.startswith("test_")
    ]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")
