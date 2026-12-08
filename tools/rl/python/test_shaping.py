"""
Tests for H1 reward shaping through the Node bridge
(needs the Node server like test_vec_env.py).
"""
import os

import numpy as np
from finity_env import DEFAULT_CMD, EnvError, FinityEnvClient
from vec_env import FinityVecEnv

CMD = os.environ.get("FINITY_ENV_CMD", DEFAULT_CMD)


def shaping(variant="full", gamma=0.99, **extra):
    return {
        "kind": "race",
        "variant": variant,
        "scale": 100,
        "gamma": gamma, **extra
    }


def run_episodes(config, episodes=4):
    """
    Random learner against Easy; returns (rewards, bonuses)
    lists per finished episode.
    """
    rng = np.random.default_rng(0)
    done_eps = []
    with FinityVecEnv(2, CMD, config, base_seed=3) as env:
        _obs, masks = env.reset()
        rewards = [[] for _ in range(env.n)]
        bonuses = [[] for _ in range(env.n)]
        while len(done_eps) < episodes:
            actions = np.array([rng.choice(np.flatnonzero(m)) for m in masks])
            _obs, r, term, trunc, masks, infos = env.step(actions)
            for i in range(env.n):
                rewards[i].append(float(r[i]))
                bonuses[i].append(float(infos[i]["shaping"]))
                if term[i] or trunc[i]:
                    done_eps.append((rewards[i], bonuses[i]))
                    rewards[i], bonuses[i] = [], []
    return done_eps


def test_without_shaping_every_bonus_is_zero():
    config = {"opponents": [{"kind": "easy"}]}
    for rewards, bonuses in run_episodes(config, episodes=2):
        assert all(b == 0.0 for b in bonuses)
        assert all(r in (-1.0, 0.0, 1.0) for r in rewards)


def test_with_shaping_reward_is_terminal_plus_bonus_and_the_bonus_is_not_zero(
):
    config = {"opponents": [{"kind": "easy"}], "shaping": shaping()}
    nonzero = 0
    for rewards, bonuses in run_episodes(config, episodes=3):
        for r, b in zip(rewards, bonuses):
            terminal_reward = min(
                abs(r - b - v) for v in (-1.0, 0.0, 1.0)
            )
            assert terminal_reward < 1e-5  # rewards come back as float32
            nonzero += abs(b) > 1e-9
    assert nonzero > 10


def test_every_variant_is_accepted_and_weights_can_be_overridden():
    for variant in ("full", "race-urgency", "own"):
        config = {
            "opponents": [{"kind": "random"}],
            "shaping": shaping(variant),
        }
        run_episodes(config, episodes=1)
    run_episodes(
        {
            "opponents": [{"kind": "random"}],
            "shaping": shaping("full", weights={"urgency": 0}),
        },
        episodes=1,
    )


def test_a_bad_shaping_spec_is_refused_with_a_clear_message():
    for bad in (
        shaping("nope"),
        shaping(gamma=2.0),
        {"kind": "other", "variant": "full", "gamma": 0.9},
        shaping(weights={"tempo": 1}),
    ):
        try:
            FinityEnvClient(CMD, {"shaping": bad})
        except EnvError as err:
            assert err.kind == "bad_request"
            continue
        raise AssertionError(f"accepted {bad}")


def test_the_server_reports_the_shaping_variants_it_knows():
    with FinityEnvClient(CMD, {}) as env:
        assert env.spec["shapingVariants"] == ["full", "race-urgency", "own"]


if __name__ == "__main__":
    tests = [
        (k, v)
        for k, v in sorted(globals().items())
        if k.startswith("test_")
    ]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")
