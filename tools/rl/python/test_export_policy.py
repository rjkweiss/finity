"""
Tests for the packing half of export_policy.py (numpy only).
    Run: python tools/rl/python/test_export_policy.py (or pytest).
"""
import json

import numpy as np
from export_policy import (
    ENCODING_VERSION,
    FORMAT,
    decode_layers,
    fixtures_from,
    numpy_forward,
    pack_mlp,
)


def random_layers(dims, seed=0):
    rng = np.random.default_rng(seed)
    return [
        (
            rng.normal(size=(dims[i + 1], dims[i])).astype(np.float32)
            * 0.3,
            rng.normal(size=dims[i + 1]).astype(np.float32) * 0.1,
        )
        for i in range(len(dims) - 1)
    ]


def pack(layers, dims, fixtures=None):
    return pack_mlp(
        layers,
        obs_dim=dims[0],
        action_count=dims[-1],
        max_moves=300,
        meta={"run": "t"},
        fixtures=fixtures or []
    )


def test_round_trip_is_exact_and_json_serialisable():
    dims = [431, 8, 8, 448]
    layers = random_layers(dims)
    packed = json.loads(json.dumps(pack(layers, dims)))
    assert packed["format"] == FORMAT
    assert packed["encodingVersion"] == ENCODING_VERSION
    for (w, b), (w2, b2) in zip(layers, decode_layers(packed)):
        assert np.array_equal(w, w2) and np.array_equal(b, b2)


def test_forward_is_unchanged_by_packing_and_gives_one_logit_per_action():
    dims = [431, 8, 8, 448]
    layers = random_layers(dims)
    x = np.random.default_rng(1).random((5, 431), dtype=np.float32)
    out = numpy_forward(layers, x)
    assert out.shape == (5, 448)
    decoded = decode_layers(pack(layers, dims))
    assert np.array_equal(out, numpy_forward(decoded, x))


def test_hidden_layers_are_tanh_and_the_last_is_linear():
    layers = [
        (np.array([[10.0]], np.float32), np.array([0.0], np.float32)),
        (np.array([[1.0]], np.float32), np.array([0.0], np.float32)),
    ]
    expected = np.tanh(10.0)
    actual = float(numpy_forward(layers, np.array([1.0], np.float32))[0])
    assert abs(actual - expected) < 1e-6  # tanh squashed the hidden value
    layers[1] = (np.array([[5.0]], np.float32), np.array([0.0], np.float32))
    actual = float(numpy_forward(layers, np.array([1.0], np.float32))[0])
    assert abs(actual - 5 * np.tanh(10.0)) < 1e-5  # output is not squashed


def test_packing_refuses_shapes_that_do_not_chain():
    layers = random_layers([431, 8, 8, 448])
    for bad in ({"obs_dim": 430}, {"action_count": 447}):
        kwargs = {
            "obs_dim": 431,
            "action_count": 448,
            "max_moves": 300,
            "meta": {},
            "fixtures": [],
        } | bad
        try:
            pack_mlp(layers, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_fixtures_record_the_networks_own_answers():
    dims = [431, 8, 8, 448]
    layers = random_layers(dims)
    obs = np.random.default_rng(2).random((2, 431), dtype=np.float32)
    fx = fixtures_from(layers, obs)
    assert (
        len(fx) == 2
        and len(fx[0]["obs"]) == 431
        and len(fx[0]["logits"]) == 448
    )
    assert np.allclose(
        fx[1]["logits"], numpy_forward(layers, obs)[1], atol=1e-6
    )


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
