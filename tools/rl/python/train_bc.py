"""
Train and validate a masked policy by behavior cloning from exported two-player
decisions. The learnable network is compatible with train_ppo.py --init-from.
Evaluation uses whole held-out games for prediction metrics and paired engine
matches for play.
"""


from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from evaluation import evaluate_paired
from finity_env import DEFAULT_CMD
from imitation_data import ImitationData, batches, check, load, split_by_game
from policy import MaskedActorCritic, pick_device
from train_ppo import EVAL_FIELDS, git_stamp, make_act_fn
from vec_env import FinityVecEnv

ARCHS = ("mlp",)  # "graph" is the next step


@dataclass
class BCConfig:
    """
    Collect dataset, network, optimization and evaluation settings
    for a cloning run.
    """
    name: str = "bc"
    data: list = field(default_factory=list)
    seed: int = 1
    device: str = "mps"
    env_cmd: str = DEFAULT_CMD
    arch: str = "mlp"
    hidden: int = 256
    epochs: int = 10
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    val_frac: float = 0.1
    max_moves: int = 300
    eval_every: int = 5
    eval_pairs: int = 50
    eval_opponents: list = field(
        default_factory=lambda: ["random", "easy", "medium"]
    )
    eval_envs: int = 8
    eval_seed: int = 10_000
    out_dir: str = "runs"

    def validate(self) -> None:
        """
        Check input data, architecture and positive training dimensions.

        Returns:
            None.
        Raises:
            ValueError: Required datasets or valid settings are missing.
        """
        if not self.data:
            raise ValueError("give at least one --data directory")
        if self.arch not in ARCHS:
            raise ValueError(
                f"arch must be one of {ARCHS} "
                "(the graph network is the next step)"
            )
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be at least 1")


METRIC_FIELDS = [
    "epoch", "examples_seen", "seconds", "lr", "train_policy_loss",
    "train_value_loss", "train_acc", "val_policy_loss", "val_acc",
    "val_top3", "val_value_mse", "chance_acc", "device",
]


def tensors(data: ImitationData, idx: np.ndarray, device):
    """
    Move selected examples and labels to the training device.

    Args:
        data: Loaded imitation dataset.
        idx: Row indices to read in order.
        device: PyTorch device for this computation.

    Returns:
        Observation, mask, action, outcome and value-weight tensors.
    """
    return (
        torch.as_tensor(data.obs(idx), device=device),
        torch.as_tensor(data.masks(idx), device=device),
        torch.as_tensor(data.action[idx], device=device),
        torch.as_tensor(data.outcome[idx], device=device),
        torch.as_tensor(data.value_weight[idx], device=device),
    )


def losses(model, obs, mask, action, outcome, weight):
    """
    Compute teacher cross-entropy and a weighted value regression objective.

    Args:
        model: Masked actor-critic network.
        obs: Batch of observation tensors, one row per decision.
        mask: Boolean tensor with true at legal action IDs.
        action: Teacher action IDs.
        outcome: Outcome labels per example.
        weight: Value supervision weights.

    Returns:
        Masked logits, policy loss and weighted value loss.
    """
    logits = model.masked_logits(obs, mask)
    policy_loss = F.cross_entropy(logits, action)
    value = model.value(obs)
    value_loss = (
        (weight * (value - outcome) ** 2).sum()
        / weight.sum().clamp(min=1.0)
    )
    return logits, policy_loss, value_loss


@torch.no_grad()
def validate(
    model,
    data: ImitationData,
    idx: np.ndarray,
    device,
    batch: int = 4096
) -> dict:
    """
    Evaluate held-out decisions in batches without gradients.

    Args:
        model: Masked actor-critic network.
        data: Loaded imitation dataset.
        idx: Validation row indices.
        device: PyTorch device for this computation.
        batch: Maximum validation batch size.

    Returns:
        Policy loss, top-one and top-three accuracy and weighted value error,
        with NaNs for an empty split.
    """
    model.eval()
    n, pl, top1, top3, vse, vw = 0, 0.0, 0, 0, 0.0, 0.0
    for start in range(0, len(idx), batch):
        b = idx[start: start + batch]
        obs, mask, action, outcome, weight = tensors(data, b, device)
        logits, policy_loss, _ = losses(
            model, obs, mask, action, outcome, weight
        )
        pl += float(policy_loss) * len(b)
        top1 += int((logits.argmax(dim=1) == action).sum())
        top3 += int(
            (logits.topk(3, dim=1).indices == action[:, None])
            .any(dim=1)
            .sum()
        )
        v = model.value(obs)
        vse += float((weight * (v - outcome) ** 2).sum())
        vw += float(weight.sum())
        n += len(b)
    model.train()
    if n == 0:
        return {
            "val_policy_loss": float("nan"),
            "val_acc": float("nan"),
            "val_top3": float("nan"),
            "val_value_mse": float("nan"),
        }
    return {
        "val_policy_loss": pl / n,
        "val_acc": top1 / n,
        "val_top3": top3 / n,
        "val_value_mse": vse / max(vw, 1.0),
    }


def train(cfg: BCConfig) -> Path:
    """
    Fit the policy, save checkpoints and optionally evaluate through
    the engine.

    Args:
        cfg: Cloning run configuration.

    Returns:
        Directory containing run settings, metrics and checkpoints.

    Raises:
        ValueError: Dataset normalization and configured move cap differ.
    """
    cfg.validate()
    device = pick_device(cfg.device)
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)

    data = load(cfg.data)
    if data.max_moves != cfg.max_moves:
        raise ValueError(
            f"the data was encoded with max_moves {data.max_moves}; "
            f"this run says {cfg.max_moves}"
        )
    summary = check(data)
    teachers = sorted({str(m.get("teacher")) for m in data.metas})
    train_idx, val_idx = split_by_game(data, cfg.val_frac, cfg.seed)
    record = {
        **dataclasses.asdict(cfg),
        "git": git_stamp(),
        "torch": torch.__version__,
        "data_summary": summary,
        "teachers": teachers,
        "train_examples": len(train_idx),
        "val_examples": len(val_idx),
    }
    (run_dir / "config.json").write_text(json.dumps(record, indent=2))
    print(
        f"[bc] {cfg.name}: device={device}, "
        f"{summary['examples']:,} examples from {summary['games']:,} games "
        f"({len(train_idx):,} train, {len(val_idx):,} validation); "
        f"teacher {', '.join(teachers)}; chance accuracy "
        f"{summary['chance accuracy (mean of 1/legal)']:.3f}"
    )

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = MaskedActorCritic(
        data.obs_dim, data.action_count, cfg.hidden
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    total_steps = cfg.epochs * math.ceil(len(train_idx) / cfg.batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps), eta_min=cfg.lr * 0.05
    )

    # Checkpoints use the PPO learner's layout so --init-from and
    # export_policy.py read them unchanged.
    ckpt_config = {
        **dataclasses.asdict(cfg),
        "opponents": [f"imitation:{t}" for t in teachers],
    }

    def save(path: Path, epoch: int) -> None:
        """
        Write model weights and training metadata for reuse by PPO.

        Args:
            path: Destination checkpoint file.
            epoch: Completed training epoch.

        Returns:
            None.
        """
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "iteration": epoch,
                "env_steps": 0,
                "examples_seen": examples_seen,
                "config": ckpt_config,
                "obs_dim": data.obs_dim,
                "action_count": data.action_count,
            },
            path,
        )

    eval_env = None
    started = time.perf_counter()
    examples_seen = 0
    best_acc = -1.0
    with (
        open(run_dir / "metrics.csv", "w", newline="") as mf,
        open(run_dir / "eval.csv", "w", newline="") as ef,
    ):
        metrics = csv.DictWriter(mf, fieldnames=METRIC_FIELDS)
        metrics.writeheader()
        evals = csv.DictWriter(ef, fieldnames=EVAL_FIELDS)
        evals.writeheader()

        def evaluate(epoch: int) -> None:
            """
            Log paired games against configured opponents when evaluation
            is enabled.

            Args:
                epoch: Epoch associated with these scores.

            Returns:
                None.
            """
            nonlocal eval_env
            if cfg.eval_pairs <= 0:
                return
            if eval_env is None:
                eval_env = FinityVecEnv(
                    cfg.eval_envs,
                    cfg.env_cmd,
                    {
                        "opponents": [{"kind": "easy"}],
                        "maxMoves": cfg.max_moves,
                    },
                    base_seed=900_000 + cfg.seed * 100,
                )
            model.eval()
            act_fn = make_act_fn(model, device)
            for opponent in cfg.eval_opponents:
                t0 = time.perf_counter()
                r = evaluate_paired(
                    eval_env,
                    act_fn,
                    opponent,
                    cfg.eval_pairs,
                    seed0=cfg.eval_seed,
                )
                evals.writerow({
                    "iteration": epoch,
                    "env_steps": examples_seen,
                    "seconds": round(time.perf_counter() - started, 1),
                    **{k: r[k] for k in EVAL_FIELDS if k in r},
                })
                ef.flush()
                print(
                    f"[eval] epoch {epoch} vs {opponent}: "
                    f"score {r['score']:.3f} +- {(r['ci95'] or 0):.3f} "
                    f"(W{r['wins']} L{r['losses']} D{r['draws']} "
                    f"rep{r['repetition']} cap{r['capped']}) "
                    f"in {time.perf_counter() - t0:.0f}s"
                )
            model.train()

        try:
            for epoch in range(1, cfg.epochs + 1):
                pl_sum = vl_sum = 0.0
                correct = seen = 0
                for idx in batches(train_idx, cfg.batch_size, rng):
                    obs, mask, action, outcome, weight = tensors(
                        data, idx, device
                    )
                    logits, policy_loss, value_loss = losses(
                        model, obs, mask, action, outcome, weight
                    )
                    loss = policy_loss + cfg.value_coef * value_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), cfg.max_grad_norm
                    )
                    optimizer.step()
                    schedule.step()
                    pl_sum += policy_loss.item() * len(idx)
                    vl_sum += value_loss.item() * len(idx)
                    correct += int((logits.argmax(dim=1) == action).sum())
                    seen += len(idx)
                examples_seen += seen
                val = validate(model, data, val_idx, device)
                row = {
                    "epoch": epoch,
                    "examples_seen": examples_seen,
                    "seconds": round(time.perf_counter() - started, 1),
                    "lr": optimizer.param_groups[0]["lr"],
                    "train_policy_loss": pl_sum / seen,
                    "train_value_loss": vl_sum / seen,
                    "train_acc": correct / seen,
                    **val,
                    "chance_acc": summary[
                        "chance accuracy (mean of 1/legal)"
                    ],
                    "device": str(device),
                }
                metrics.writerow(row)
                mf.flush()
                print(
                    f"[bc] epoch {epoch}/{cfg.epochs}: "
                    f"train acc {row['train_acc']:.3f} "
                    f"loss {row['train_policy_loss']:.3f} | "
                    f"val acc {val['val_acc']:.3f} "
                    f"top-3 {val['val_top3']:.3f} "
                    f"loss {val['val_policy_loss']:.3f} "
                    f"value mse {val['val_value_mse']:.3f} | "
                    f"{row['seconds']:.0f}s"
                )
                if val["val_acc"] > best_acc:
                    best_acc = val["val_acc"]
                    save(run_dir / "best.pt", epoch)
                if (
                    cfg.eval_every
                    and epoch % cfg.eval_every == 0
                    and epoch != cfg.epochs
                ):
                    evaluate(epoch)
            save(run_dir / "final.pt", cfg.epochs)
            evaluate(cfg.epochs)
        finally:
            if eval_env is not None:
                eval_env.close()
    print(f"[bc] done in {time.perf_counter() - started:.0f}s: {run_dir}")
    return run_dir


def parse_args(argv=None) -> BCConfig:
    """
    Parse command-line settings for behavior cloning.

    Args:
        argv: Optional argument list, defaulting to the process arguments.

    Returns:
        BCConfig populated from arguments and defaults.
    """
    parser = argparse.ArgumentParser(
        description="Behaviour cloning for Finity: copy a teacher's moves."
    )
    defaults = BCConfig()
    for f in dataclasses.fields(BCConfig):
        flag = "--" + f.name.replace("_", "-")
        default = getattr(defaults, f.name)
        if isinstance(default, bool):
            parser.add_argument(
                flag,
                action=argparse.BooleanOptionalAction,
                default=default,
            )
        elif isinstance(default, list):
            parser.add_argument(flag, nargs="+", default=default)
        else:
            parser.add_argument(flag, type=type(default), default=default)
    return BCConfig(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    train(parse_args())
