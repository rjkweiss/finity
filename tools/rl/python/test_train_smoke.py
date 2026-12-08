"""
A tiny end-to-end training run (PyTorch + the Node server). Run on the Mac:

    python tools/rl/python/test_train_smoke.py        (or pytest)

Takes well under a minute. FINITY_TEST_DEVICE=cpu runs it on the CPU;
FINITY_ENV_CMD sets the server command.
"""
import csv
import json
import math
import os
import tempfile
from pathlib import Path

from finity_env import DEFAULT_CMD
from train_ppo import PPOConfig, train


def test_a_tiny_run_trains_evaluates_and_writes_everything():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = PPOConfig(
            name="smoke",
            env_cmd=os.environ.get("FINITY_ENV_CMD", DEFAULT_CMD),
            opponents=["random"],
            n_envs=2,
            n_steps=16,
            total_steps=64,
            minibatches=2,
            epochs=1,
            eval_pairs=2,
            eval_opponents=["random"],
            eval_envs=2,
            eval_every=1,
            checkpoint_every=1,
            out_dir=tmp,
            device=os.environ.get("FINITY_TEST_DEVICE", "mps"),
        )
        run = Path(train(cfg))
        assert {"config.json", "metrics.csv", "eval.csv", "final.pt"} <= {
            p.name for p in run.iterdir()
        }

        with open(run / "metrics.csv", newline="") as f:
            metrics = list(csv.DictReader(f))
        assert len(metrics) == 2
        for row in metrics:
            for key in ("policy_loss", "value_loss", "entropy", "approx_kl"):
                assert math.isfinite(float(row[key]))
            assert int(row["env_steps"]) in (32, 64)

        with open(run / "eval.csv", newline="") as f:
            evals = list(csv.DictReader(f))
        assert len(evals) == 2
        assert all(
            int(r["games"]) == 4 and 0.0 <= float(r["score"]) <= 1.0
            for r in evals
        )


def test_a_tiny_shaped_run_logs_the_shaping_return():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = PPOConfig(
            name="smoke-shaped",
            env_cmd=os.environ.get("FINITY_ENV_CMD", DEFAULT_CMD),
            opponents=["random"],
            shaping="full",
            n_envs=2,
            n_steps=16,
            total_steps=64,
            minibatches=2,
            epochs=1,
            eval_pairs=2,
            eval_opponents=["random"],
            eval_envs=2,
            eval_every=0,
            checkpoint_every=0,
            out_dir=tmp,
            device=os.environ.get("FINITY_TEST_DEVICE", "mps"),
        )
        run = Path(train(cfg))
        with open(run / "metrics.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert math.isfinite(float(rows[-1]["mean_shaping_return"]))
        assert (
            json.loads((run / "config.json").read_text())["shaping"] == "full"
        )


def test_a_run_can_continue_from_a_checkpoint_and_records_where_from():
    with tempfile.TemporaryDirectory() as tmp:
        common = {
            "env_cmd": os.environ.get("FINITY_ENV_CMD", DEFAULT_CMD),
            "opponents": ["random"],
            "n_envs": 2,
            "n_steps": 16,
            "total_steps": 64,
            "minibatches": 2,
            "epochs": 1,
            "eval_pairs": 2,
            "eval_opponents": ["random"],
            "eval_envs": 2,
            "eval_every": 0,
            "checkpoint_every": 0,
            "out_dir": tmp,
            "device": os.environ.get("FINITY_TEST_DEVICE", "mps"),
        }
        first = Path(train(PPOConfig(name="first", **common)))
        second = Path(
            train(PPOConfig(
                name="second",
                init_from=str(first / "final.pt"),
                **common,
            ))
        )
        record = json.loads((second / "config.json").read_text())
        assert (
            record["init"]["run"] == "first"
            and record["init"]["env_steps"] == 64
        )
        assert (second / "final.pt").exists()
        assert "init" not in json.loads((first / "config.json").read_text())


if __name__ == "__main__":
    test_a_tiny_run_trains_evaluates_and_writes_everything()
    print("ok   test_a_tiny_run_trains_evaluates_and_writes_everything")
    test_a_tiny_shaped_run_logs_the_shaping_return()
    print("ok   test_a_tiny_shaped_run_logs_the_shaping_return")
    test_a_run_can_continue_from_a_checkpoint_and_records_where_from()
    print(
        "ok   test_a_run_can_continue_from_a_checkpoint_and_records_where_from"
    )
