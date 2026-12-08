"""
Tests for train_bc.py
Needs PyTorch; no Node needed, strength evaluation is off.

Run: python tools/rl/python/test_train_bc.py (or pytest)
"""
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from export_policy import load_actor
from imitation_data import write_dataset
from policy import MaskedActorCritic
from train_bc import BCConfig, train
from train_ppo import load_init

DEVICE = os.environ.get("FINITY_TEST_DEVICE", "mps")


def teacher_dataset(path, n=3000, games=300, seed=0):
    """
    A teacher whose move is readable from three input bits, and whose
    outcome is readable from a fourth.
    """
    rng = np.random.default_rng(seed)
    binary = np.zeros((n, 408), dtype=np.uint8)
    k = rng.integers(0, 8, size=n)
    for b in range(3):
        binary[:, b] = (k >> b) & 1
    won = rng.integers(0, 2, size=n)
    binary[:, 50] = won
    action = 100 + 10 * k
    masks = rng.random((n, 448)) < 0.05
    masks[np.arange(n), action] = True
    game = np.repeat(np.arange(games), n // games)
    write_dataset(
        path,
        binary,
        np.zeros((n, 23), dtype=np.float32),
        masks,
        action,
        np.where(won == 1, 1, -1),
        np.ones(n),
        game,
        np.arange(n) % 10,
        {"teacher": "synthetic"}
    )


def config(tmp, **overrides):
    settings = {
        "name": "bc-test",
        "data": [str(Path(tmp) / "data")],
        "hidden": 64,
        "epochs": 8,
        "batch_size": 128,
        "lr": 3e-3,
        "eval_pairs": 0,
        "out_dir": str(Path(tmp) / "runs"),
        "device": DEVICE,
    }
    settings.update(overrides)
    return BCConfig(**settings)


def test_bc_learns_a_simple_teacher_and_writes_its_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        teacher_dataset(Path(tmp) / "data")
        run = Path(train(config(tmp)))
        with open(run / "metrics.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 8
        assert float(rows[-1]["val_acc"]) > 0.9, rows[-1]
        assert float(rows[-1]["val_value_mse"]) < 0.5, rows[-1]
        for name in ("config.json", "eval.csv", "final.pt", "best.pt"):
            assert (run / name).exists(), name
        record = json.loads((run / "config.json").read_text())
        assert record["teachers"] == ["synthetic"]
        assert record["val_examples"] > 0


def test_bc_checkpoint_plugs_into_ppo_and_into_the_exporter():
    with tempfile.TemporaryDirectory() as tmp:
        teacher_dataset(Path(tmp) / "data", n=600, games=60)
        run = Path(train(config(tmp, epochs=1)))
        meta = load_init(
            MaskedActorCritic(431, 448, hidden=64),
            str(run / "final.pt"), 431, 448, 64
        )
        assert meta["run"] == "bc-test" and meta["env_steps"] == 0
        layers, ckpt = load_actor(str(run / "final.pt"))
        assert [w.shape for w, _ in layers] == [(64, 431), (64, 64), (448, 64)]
        assert ckpt["config"]["opponents"] == ["imitation:synthetic"]
        assert ckpt["config"]["max_moves"] == 300


def test_bc_refuses_bad_settings():
    for bad in (
        {"data": []},
        {"data": ["x"], "arch": "graph"},
        {"data": ["x"], "epochs": 0},
    ):
        try:
            BCConfig(**bad).validate()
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
