"""
A tiny end-to-end training run (PyTorch + the Node server). Run on the Mac:

    python tools/rl/python/test_train_smoke.py        (or pytest)

Takes well under a minute. FINITY_TEST_DEVICE=cpu runs it on the CPU;
FINITY_ENV_CMD sets the server command.
"""
import csv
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


if __name__ == "__main__":
    test_a_tiny_run_trains_evaluates_and_writes_everything()
    print("ok   test_a_tiny_run_trains_evaluates_and_writes_everything")
