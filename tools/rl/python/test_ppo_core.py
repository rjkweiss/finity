"""
Tests for ppo_core.py (numpy only).
    Run: python tools/rl/python/test_ppo_core.py  (or pytest).
"""
import numpy as np
from ppo_core import (
    EpisodeLog,
    RolloutBuffer,
    ci95_halfwidth,
    compute_gae,
    explained_variance,
)


def reference_gae(rewards, values, dones, last_values, gamma, lam):
    """
    Straight from the definition: A_t = sum_l (gamma*lam)^l * delta_{t+l},
    chain cut where an episode ended.
    """
    steps, n = rewards.shape
    adv = np.zeros((steps, n))
    for e in range(n):
        for t in range(steps):
            total, discount = 0.0, 1.0
            for k in range(t, steps):
                nxt = last_values[e] if k == steps - 1 else values[k + 1, e]
                alive = 1.0 - dones[k, e]
                delta = rewards[k, e] + gamma * nxt * alive - values[k, e]
                total += discount * delta
                discount *= gamma * lam * alive
                if alive == 0:
                    break
            adv[t, e] = total
    return adv


def random_rollout(seed, steps=9, n=3):
    rng = np.random.default_rng(seed)
    rewards = rng.normal(size=(steps, n)).astype(np.float32)
    values = rng.normal(size=(steps, n)).astype(np.float32)
    dones = (rng.random((steps, n)) < 0.25).astype(np.float32)
    last = rng.normal(size=n).astype(np.float32)
    return rewards, values, dones, last


def test_gae_matches_the_definition():
    for seed in range(5):
        r, v, d, last = random_rollout(seed)
        for gamma, lam in [(0.99, 0.95), (1.0, 1.0), (0.9, 0.0)]:
            adv, ret = compute_gae(r, v, d, last, gamma, lam)
            expected_adv = reference_gae(r, v, d, last, gamma, lam)
            np.testing.assert_allclose(adv, expected_adv, atol=1e-5)
            np.testing.assert_allclose(ret, adv + v, atol=1e-6)


def test_lambda_one_without_dones_is_the_discounted_return():
    steps, gamma = 6, 0.9
    r = np.arange(1, steps + 1, dtype=np.float32).reshape(steps, 1)
    v = np.zeros((steps, 1), dtype=np.float32)
    last = np.array([2.0], dtype=np.float32)
    _, ret = compute_gae(r, v, np.zeros_like(r), last, gamma, 1.0)
    expected = [
        sum(gamma ** k * r[t + k, 0] for k in range(steps - t))
        + gamma ** (steps - t) * 2.0
        for t in range(steps)
    ]
    np.testing.assert_allclose(ret[:, 0], expected, rtol=1e-5)


def test_a_finished_episode_does_not_bootstrap_and_cuts_the_chain():
    r = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    v = np.array([[0.5], [0.25], [0.75]], dtype=np.float32)
    d = np.array([[0.0], [1.0], [0.0]], dtype=np.float32)
    adv, _ = compute_gae(
        r, v, d, np.array([10.0], dtype=np.float32), 0.99, 0.95
    )
    assert abs(adv[1, 0] - (2.0 - 0.25)) < 1e-6
    adv_changed, _ = compute_gae(
        r, v, d,
        np.array([-50.0], dtype=np.float32),
        0.99, 0.95
    )
    adv_changed, _ = compute_gae(
        r, v, d,
        np.array([-50.0], dtype=np.float32),
        0.99, 0.95
    )
    assert abs(adv_changed[0, 0] - adv[0, 0]) < 1e-6


def test_buffer_flat_shapes_and_order():
    buf = RolloutBuffer(n_steps=4, n_envs=3, obs_dim=5, action_count=7)
    for t in range(4):
        buf.add(
            t,
            np.full((3, 5), t, np.float32),
            np.ones((3, 7), bool),
            np.arange(3) + 10 * t,
            np.zeros(3),
            np.zeros(3),
            np.zeros(3),
            np.zeros(3)
        )
    assert buf.size == 12
    assert buf.flat("obs").shape == (12, 5)
    assert buf.flat("actions").shape == (12,)
    assert (
        list(buf.flat("actions")[:3]) == [0, 1, 2] and
        list(buf.flat("actions")[3:6]) == [10, 11, 12]
    )


def info(outcome, reason="path_complete"):
    return {
        "outcome": outcome,
        "endReason": reason,
        "plies": 40,
        "opponent": "easy",
        "seat": "cyan"
    }


def test_episode_log_tracks_per_environment_returns_and_lengths():
    log = EpisodeLog(n_envs=2, window=10)
    assert log.step(
        np.array([0.0, 0.0]), np.array([False, False]), [{}, {}]
    ) == 0
    assert log.step(
        np.array([1.0, 0.0]),
        np.array([True, False]),
        [info("win"), {}],
    ) == 1
    assert log.step(
        np.array([0.0, -1.0]),
        np.array([False, True]),
        [{}, info("loss")]
    ) == 1
    first, second = log.recent
    assert (first.learner_steps, first.episode_return) == (2, 1.0)
    assert (second.learner_steps, second.episode_return) == (3, -1.0)
    s = log.summary()
    assert (
        s["win_rate"] == 0.5 and
        s["loss_rate"] == 0.5 and
        s["episodes_window"] == 2
    )
    assert log.step(
        np.array([0.5, 0.0]),
        np.array([False, False]),
        [{}, {}]
    ) == 0   # counters restarted after a finish


def test_episode_log_keeps_the_shaping_part_of_the_return_apart():
    log = EpisodeLog(n_envs=1, window=10)
    log.step(np.array([0.2]), np.array([False]), [{"shaping": 0.2}])
    log.step(
        np.array([-1.3]),
        np.array([True]),
        [{**info("loss"), "shaping": -0.3}],
    )
    (rec,) = log.recent
    assert abs(rec.episode_return - (-1.1)) < 1e-9
    assert abs(rec.shaping_return - (-0.1)) < 1e-9
    assert abs(log.summary()["mean_shaping_return"] - (-0.1)) < 1e-9
    log.step(np.array([0.0]), np.array([True]), [info("draw")])
    assert log.recent[-1].shaping_return == 0.0


def test_explained_variance_and_interval():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert explained_variance(y, y) == 1.0
    assert abs(explained_variance(np.full(4, y.mean()), y)) < 1e-9
    assert (
        ci95_halfwidth(0.5, 100) is not None and
        abs(ci95_halfwidth(0.5, 100) - 0.098) < 0.001
    )   # the +-0.10 in the design plan


if __name__ == "__main__":
    tests = [
        (k, v)
        for k, v in sorted(globals().items()) if k.startswith("test_")
    ]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")
