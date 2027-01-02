"""
Fit station graph values and action predictions from offline game returns
and search recommendations.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from network import Batch, StationNet, dataset


def objective(model, b, coefficient, targets=None):
    """
    Combine end-weighted seat prediction loss and supervised move loss.
    Args:
        model: Trainable station network.
        b: Decoded training batch.
        coefficient: Multiplier for the policy term.
        targets: Optional per-position value targets and action weights.
    Returns:
        Scalar differentiable training objective.
    """
    value, logits = model(b)
    ce = F.cross_entropy(
        value,
        b.returns if targets is None else targets[:, :4],
        reduction="none"
    )
    # Full terminal return. Reduce the variance contributed by very long games
    # and early guesses without ever using the remaining length as a network
    # feature.
    weight = 0.2 + 0.8 * torch.exp(-b.remaining / (18 * b.size))
    value_loss = (weight * ce).sum() / weight.sum()
    target_loss = F.cross_entropy(
        logits + b.adjustment,
        b.index,
        reduction="none"
    )
    # Exploration can alter the *played* opening, never the search target.
    eligible = b.policy if targets is None else b.policy * targets[:, 4]
    policy_loss = (target_loss * eligible).sum() / eligible.sum().clamp_min(1)
    return value_loss + coefficient * policy_loss


@torch.no_grad()
def evaluate(model, dev, batch):
    """
    Compare development predictions with race and uniform baselines.
    Args:
        model: Network switched to evaluation mode.
        dev: Development feature matrix.
        batch: Rows per forward pass.
    Returns:
        Value and action metrics by board size and across selected subsets.
    """
    model.eval()
    measurements = []
    for lo in range(0, len(dev), batch):
        b = Batch(torch.from_numpy(dev[lo: lo + batch]))
        values, logits = model(b)
        static = (
            (20 * b.context[..., 27] + 0.46 * b.context[..., 4]) / 2.45
        ).masked_fill(~b.active, -1e8)
        policy = F.cross_entropy(
            logits + b.adjustment, b.index, reduction="none"
        )
        top = logits.masked_fill(~b.valid, -1e8).argmax(1)
        measurements.append(
            torch.stack(
                [
                    b.size,
                    b.policy,
                    b.winner >= 0,
                    b.remaining,
                    F.cross_entropy(values, b.returns, reduction="none"),
                    F.cross_entropy(static, b.returns, reduction="none"),
                    b.size.float().log(),
                    (values.softmax(-1) - b.returns).square().sum(1),
                    values.argmax(1) == b.winner,
                    static.argmax(1) == b.winner,
                    policy,
                    top == b.index,
                    b.index == 0,
                ],
                dim=-1,
            )
        )
    x = torch.cat(measurements).numpy()

    def avg(y):
        """
        Aggregate prediction errors and legal-action accuracy.
        Args:
            y: Per-position measurements for the selected subset.
        Returns:
            Subset metrics including row count.
        """
        p, f = y[y[:, 1] > 0], y[y[:, 2] > 0]

        def mean(a):
            """
            Average available measurements.
            Args:
                a: One metric's values.
            Returns:
                Numeric mean or None when the selection is empty.
            """
            return float(a.mean()) if len(a) else None

        return {
            "rows": len(y),
            "value": mean(y[:, 4]),
            "race": mean(y[:, 5]),
            "uniform": mean(y[:, 6]),
            "brier": mean(y[:, 7]),
            "accuracy": mean(f[:, 8]),
            "raceAccuracy": mean(f[:, 9]),
            "policyRows": len(p),
            "policy": mean(p[:, 10]),
            "agreement": mean(p[:, 11]),
            "rank0": mean(p[:, 12]),
        }

    return {
        **{
            str(i): avg(x[x[:, 0] == i])
            for i in [2, 3, 4]
            if (x[:, 0] == i).any()
        },
        "all": avg(x),
        "lastRound": avg(x[x[:, 3] <= x[:, 0]]),
    }


@torch.no_grad()
def reinforce(model, x, a):
    """
    Compute fixed-parent temporal-difference targets and clip
    advantage-based policy weights.
    Args:
        model: Reference network in evaluation mode.
        x: Training examples ordered by episode and move number.
        a: Batch, advantage and per-round trace parameters.
    Returns:
        Four seat targets and one action weight per row.
    """
    model.eval()
    targets = torch.zeros((len(x), 5))
    parent = torch.zeros((len(x), 4))
    for i in range(0, len(x), a.batch):
        chunk = torch.from_numpy(x[i:i + a.batch])
        b = Batch(chunk)
        probabilities = model(b)[0].softmax(-1)
        parent[i: i + len(b.size)] = probabilities
        targets[i: i + len(b.size), :4] = b.returns
        gain = (b.returns - probabilities)[b.rows, b.actor]
        # Upweight a successful surprise. Never assign credit for an action we
        # did not play.
        w = (a.advantage * gain).exp().clamp(0.4, 2.5)
        targets[i: i + len(b.size), 4] = torch.where(chunk[:, 4] == 1, w, 1.0)
    # Rows of a game are consecutive and in ply order in each export.
    # The terminal row gets the engine return. A sampled gap of d plies
    # receives lambda ** (d / n).
    if a.lambda_round != 1:
        for i in range(len(x) - 2, -1, -1):
            if x[i, 7] != x[i + 1, 7]:
                continue
            gap = x[i + 1, 8] - x[i, 8]
            assert gap > 0
            keep = a.lambda_round ** (float(gap) / float(x[i, 0]))
            targets[i, :4] = (
                (1 - keep) * parent[i + 1] + keep * targets[i + 1, :4]
            )
    return targets


def batch_stream(sets, copies, rng, batch, targets):
    """
    Shuffle examples from multiple memory maps according to their
    sampling multiplicity.
    Args:
        sets: Dataset arrays to mix.
        copies: Repeat count for each dataset.
        rng: NumPy shuffle generator.
        batch: Maximum number of examples per batch.
        targets: Optional target matrix in original concatenation order.
    Yields:
        Decoded batch and aligned training targets, or None for the target
        component when absent.
    """
    # Sampling separate memory maps lets later iterations mix replay and new
    # games.
    start = np.cumsum([0] + [len(x) for x in sets])
    ids = rng.permutation(
        np.concatenate(
            [
                np.tile(np.arange(start[i], start[i + 1]), copies[i])
                for i in range(len(sets))
            ]
        )
    )
    for k in range(0, len(ids), batch):
        chunk = ids[k: k + batch]
        groups = [
            chunk[(chunk >= start[i]) & (chunk < start[i + 1])]
            for i in range(len(sets))
        ]
        pieces = [x[groups[i] - start[i]] for i, x in enumerate(sets)]
        target = None if targets is None else targets[np.concatenate(groups)]
        yield Batch(torch.from_numpy(np.concatenate(pieces))), target


def exclude_mixed(x):
    """
    Drop entire episodes containing an unsupervised seat.
    Args:
        x: Exported position rows with episode IDs.
    Returns:
        Retained feature rows in source order.
    Raises:
        ValueError: Filtering removes all eligible episodes.
    """
    exclude = np.unique(x[x[:, 4] == 0, 7])
    if not len(exclude):
        return x
    kept = x[~np.isin(x[:, 7], exclude)]
    if not len(kept):
        raise ValueError("No eligible episodes remain after filtering.")
    return kept


def main():
    """
    Train and evaluate offline station networks, recording metrics and
    candidate checkpoints.
    Returns:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--train",
        required=True,
        nargs="+",
        help="Feature export prefixes"
    )
    p.add_argument(
        "--copies",
        type=int,
        nargs="+",
        help="Relative replay frequency of each prefix",
    )
    p.add_argument("--dev", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init", help="Parent JSON checkpoint, new optimizer")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=4071)
    p.add_argument("--policy-weight", type=float, default=0.32)
    p.add_argument(
        "--advantage",
        type=float,
        default=0.0,
        help="Weight played search moves by realized advantage",
    )
    p.add_argument(
        "--lambda-round",
        type=float,
        default=1.0,
        help="1 uses full Monte Carlo returns",
    )
    p.add_argument(
        "--exclude-mixed",
        action="store_true",
        help="Discard all rows of games with a non-search policy",
    )
    p.add_argument(
        "--ablate",
        action="store_true",
        help="Diagnostic without graph information"
    )
    a = p.parse_args()
    a.copies = a.copies or [1] * len(a.train)
    assert len(a.copies) == len(a.train) and min(a.copies) > 0
    assert (
        min(a.epochs, a.threads, a.batch) > 0
        and a.lr > 0
        and a.policy_weight >= 0
    )
    assert a.advantage >= 0 and 0 < a.lambda_round <= 1
    use_parent = a.advantage > 0 or a.lambda_round < 1
    if use_parent and not a.init:
        p.error("Advantage weights and TD targets need --init")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(a.seed)
    begin = time.monotonic()
    train, info = zip(*(dataset(prefix, "train") for prefix in a.train))
    dev, devinfo = dataset(a.dev, "dev")
    if a.exclude_mixed:
        train = [exclude_mixed(x) for x in train]
        dev = exclude_mixed(dev)
    model = StationNet.load_json(a.init) if a.init else StationNet()
    model.config["ablate"] = a.ablate
    settings = {
        "args": vars(a),
        "sources": info,
        "dev": devinfo,
        "torch": torch.__version__,
        "trainRows": [len(x) for x in train],
        "devRows": len(dev),
        "parent": (
            hashlib.sha256(Path(a.init).read_bytes()).hexdigest()
            if a.init
            else None
        ),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(
        f"{settings['parameters']} parameters. "
        f"Training on {[len(x) for x in train]}. "
        f"Evaluating {len(dev)}."
    )
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.005)
    targets = (
        torch.cat([reinforce(model, x, a) for x in train])
        if use_parent
        else None
    )
    best = math.inf
    for epoch in range(a.epochs + 1):
        if epoch:
            model.train()
            phase = (epoch - 1) * math.pi / (2 * a.epochs)
            lr = a.lr * (0.2 + 0.8 * math.cos(phase) ** 2)
            for g in opt.param_groups:
                g["lr"] = lr
            for b, target in batch_stream(
                train, a.copies, rng, a.batch, targets
            ):
                opt.zero_grad(set_to_none=True)
                loss = objective(model, b, a.policy_weight, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 2.0, error_if_nonfinite=True
                )
                opt.step()
        metrics = evaluate(model, dev, a.batch)
        sizes = [v for k, v in metrics.items() if k.isdigit()]
        # Equal importance for all table sizes. The value is the primary
        # objective.
        score = sum(
            r["value"] + 0.10 * (r["policy"] or 0) for r in sizes
        ) / len(sizes)
        row = {
            "epoch": epoch,
            "seconds": time.monotonic() - begin,
            "score": score,
            "metrics": metrics,
        }
        with (out / "history.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        r = metrics["all"]
        print(
            f"{epoch:2d}  value {r['value']:.4f} (race {r['race']:.4f})  "
            f"policy {r['policy'] or 0:.4f}  top1 {r['agreement'] or 0:.3f}  "
            f"score {score:.5f}  {row['seconds']:.1f}s",
            flush=True,
        )
        if (epoch or a.init) and score < best:
            best = score
            (out / "best.json").write_text(json.dumps(row, indent=2) + "\n")
            if not a.ablate:
                model.save_json(out / "model.json", f"{out.name}-e{epoch}")
    if not a.ablate:
        model.save_json(out / "last.json", f"{out.name}-e{a.epochs}")
        check = StationNet.load_json(out / "model.json")
        print("Best exported checkpoint", evaluate(check, dev, a.batch)["all"])


if __name__ == "__main__":
    main()
