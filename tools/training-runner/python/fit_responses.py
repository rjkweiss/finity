"""
Train a four-player response model from distinct episode pools with teacher
regularization.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from network import Batch, StationNet, dataset
from torch.nn import functional as F

root = Path("tools/training-runner")


def digest(p):
    """
    Fingerprint an input file by its exact bytes.
    Args:
        p: File path.
    Returns:
        Hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def reserve_histories(episodes, seen):
    """
    Record each pattern and move sequence so training pools stay disjoint.
    Args:
        episodes: Episode records to register.
        seen: Mutable set of previously seen history keys.
    Returns:
        None.
    Raises:
        ValueError: A history already exists in the supplied set.
    """

    # Preserve the sampler's intended replay fraction across multiple
    # input files.
    for row in episodes:
        key = row["pattern"], tuple(row["indices"])
        if key in seen:
            raise ValueError(
                "Repeated history across training pools. Combine overlapping "
                "records with collect_responses.py."
            )
        seen.add(key)


def load_prefix(path, partition, seen=None):
    """
    Verify four-player features and associate sampled rows with
    source episodes.
    Args:
        path: Prefix shared by the binary, JSON and JSONL files.
        partition: Expected pattern partition.
        seen: Optional history set shared across input pools.
    Returns:
        Rows, metadata, actor labels, scripted flags and episode lengths.
    Raises:
        ValueError: No completed games remain or a history appears twice.
    """
    array, info = dataset(path, partition)
    assert info["duplicates"] == 0 and info["bySize"]["4"] == len(array)
    if not len(array):
        raise ValueError("No completed games to learn from in " + str(path))
    g = [json.loads(x) for x in Path(path + ".jsonl").read_text().splitlines()]
    assert len(g) == info["games"]
    reserve_histories(g, set() if seen is None else seen)
    families = json.loads((root / "split.json").read_text())[partition]
    if partition == "train":
        families = families[:56]
    hero = np.zeros(len(array), np.int64)
    scripted = np.zeros(len(array), bool)
    lengths = np.zeros(len(array), np.int64)
    ends = np.searchsorted(array[:, 7], np.arange(len(g) + 1))
    for i, row in enumerate(g):
        assert (
            row["size"] == 4
            and "".join(
                "b" if x == row["pattern"][0] else "w"
                for x in row["pattern"]
            )
            in families
        )
        lo, hi = ends[i: i + 2]
        if hi == lo:
            assert row["reason"] not in ("finish", "forced_draw")
            continue
        retained = array[lo:hi]
        plies = retained[:, 8].astype(np.int64)
        assert np.all(retained[:, 7] == i) and np.all(
            retained[:, 3] == len(row["indices"]) - plies
        )
        assert np.all(retained[:, 2] == row["winner"]) and retained[-1, 3] == 1
        assert np.all(np.diff(plies) > 0)
        hero[lo:hi] = row["hero"]
        lengths[lo:hi] = len(row["indices"])
        # A recorded suggestion is not necessarily the decision that was made.
        actions = set(row.get("played", [])) | {
            i for i, t in row.get("traces", []) if isinstance(t, (str, list))
        }
        if actions:
            scripted[lo:hi] = np.isin(plies, list(actions))
            assert all(j % 4 == row["hero"] for j in actions)
    info.update(
        episodes=digest(path + ".jsonl"),
        partitions=partition,
        scriptRows=int(scripted.sum()),
        responseFirsts=sum(t["winner"] in (1, 3) for t in g),
    )
    return (
        array,
        info,
        torch.as_tensor(hero),
        torch.as_tensor(scripted),
        torch.as_tensor(lengths),
    )


@torch.no_grad()
def targets(teacher, data, args, main):
    """
    Build discounted value labels and response weights and update the
    data's supervision statistics.
    Args:
        teacher: Fixed parent network.
        data: Dataset tuple from load_prefix.
        args: Batch size, decay and weighting settings.
        main: Whether this is the primary play dataset.
    Returns:
        Tensor of seat targets, training weights and teacher distributions.
    Raises:
        ValueError: The selected split has no supervised actions.
    """

    # All probabilities are indexed by absolute player, even across turns.
    x, info, hero, scripts, lengths = data
    q, teacher_policy, result = [], [], []
    for offset in range(0, len(x), args.batch):
        b = Batch(torch.from_numpy(x[offset: offset + args.batch]))
        value, logits = teacher(b)
        q.append(value.softmax(-1))
        teacher_policy.append((logits + b.adjustment).softmax(-1))
        result.append(b.returns)
    q, teacher_policy, result = map(torch.cat, [q, teacher_policy, result])
    td = result.clone()
    # One lambda decay per personal turn, with fractional gaps for subsampling.
    if args.decay != 1:
        powers = {
            d: args.decay ** (d / 4)
            for d in range(1, 1 + int(2 * info["stride"]))
        }
        for i in range(len(x) - 2, -1, -1):
            if x[i, 7] == x[i + 1, 7]:
                d = int(x[i + 1, 8] - x[i, 8])
                lam = powers.get(d, args.decay ** (d / 4))
                td[i] = torch.lerp(q[i + 1], td[i + 1], lam)
    assert (td.min() > -1e-5) and torch.allclose(
        td.sum(1), torch.ones(len(x)), atol=2e-5
    )
    td = td.clamp_min(0)
    a = torch.from_numpy(x[:, :12]).long()
    row, actor, winner, remaining, policy, ply = (
        torch.arange(len(x)),
        a[:, 1],
        a[:, 2],
        a[:, 3],
        a[:, 4],
        a[:, 8],
    )
    responding = actor % 2 == 1
    win = winner == actor
    actual = policy == 1
    # Advantage rewards surprising firsts. Counterfactual teacher actions only
    # receive credit when that responder actually wins on the recorded line.
    adv = result[row, actor] - q[row, actor]
    weight = torch.where(
        actual, (args.advantage * adv).exp().clamp(0.25, args.boost), 0.45
    )
    weight *= torch.where(responding, 1.0, 0.55)
    weight *= torch.where(responding & win, args.positive, 1.0)
    weight *= torch.where((actor == hero) & responding, 1.35, 1.0)
    weight *= torch.where(
        scripts, torch.where(win & actual, args.script, 0.0), 1.0
    )
    weight *= torch.where((ply < 20) & responding & (~win), 0.30, 1.0)
    weight *= torch.where((winner < 0) & ~win, 0.55, 1.0)
    weight *= policy.bool()
    weight = weight / weight.mean().clamp_min(1e-6)
    vweight = (0.33 + 0.67 * torch.exp(-remaining / 75.0)) * (
        130.0 / lengths
    ).sqrt().clamp(0.65, 1.50)
    vweight = vweight / vweight.mean()
    if weight.sum() <= 0:
        raise ValueError("No supervised actions in this training split")
    info.update(
        scriptCredited=int((weight[scripts] > 0).sum()),
        policyESS=float(weight.sum().square() / weight.square().sum()),
        play=bool(main),
    )
    return torch.cat(
        [td, vweight[:, None], weight[:, None], q, teacher_policy], 1
    )


def loss_fn(net, batch, t, args):
    """
    Combine weighted value and action losses with teacher divergence penalties.
    Args:
        net: Trainable station network.
        batch: Decoded example batch.
        t: Target rows aligned with the batch.
        args: Loss coefficients for response focus, policy and regularization.
    Returns:
        Scalar differentiable training objective.
    """

    values, logits = net(batch)
    q, a = values.log_softmax(-1), (logits + batch.adjustment).log_softmax(-1)
    td, vw, pw = t[:, :4], t[:, 4], t[:, 5]
    # The extra Brier term scores the second and fourth players on wins
    # and losses.
    score = -(q * td).sum(-1) + args.focus * (
        q.exp()[:, 1::2] - td[:, 1::2]
    ).square().sum(-1)
    value = (vw * score).mean()
    policy = -(pw * a[batch.rows, batch.index]).mean()
    # Keep the parent distribution as a regularizer on actions without
    # evidence.
    vreg = F.kl_div(q, t[:, 6:10], reduction="batchmean")
    preg = F.kl_div(a, t[:, 10:], reduction="batchmean")
    return value + args.policy * policy + args.kl * (vreg + args.policy * preg)


@torch.no_grad()
def measure(net, data, batch_size):
    """
    Compute aggregate and phase-specific evaluation statistics.
    Args:
        net: Network switched to evaluation mode.
        data: Dataset tuple from load_prefix.
        batch_size: Maximum rows per forward pass.
    Returns:
        Score summaries by seat group, phase and other subsets.
    """
    net.eval()
    array, _, hero, *_ = data
    pieces = []
    for i in range(0, len(array), batch_size):
        x = torch.from_numpy(array[i: i + batch_size])
        b = Batch(x)
        v, raw = net(b)
        q = v.softmax(-1)
        a = raw + b.adjustment
        top = raw.masked_fill(~b.valid, -1e8).argmax(-1)
        pieces.append(
            torch.stack(
                [
                    -(v.log_softmax(-1) * b.returns).sum(-1),
                    (q - b.returns).square().sum(-1),
                    (q[:, 1::2] - b.returns[:, 1::2]).square().sum(-1),
                    q.argmax(-1) == b.winner,
                    b.winner >= 0,
                    F.cross_entropy(a, b.index, reduction="none"),
                    b.index == top,
                    b.actor,
                    b.winner,
                    x[:, 8],
                    b.policy,
                    hero[i: i + len(x)],
                ],
                -1,
            )
        )
    ys = torch.cat(pieces).numpy()

    def calc(y):
        """
        Summarize the measurements for one evaluation subset.
        Args:
            y: Selected rows of per-position statistics.
        Returns:
            Metric dictionary or an empty dictionary for no rows.
        """
        if not len(y):
            return {}
        a = y[(y[:, 10] > 0) & (y[:, 7] % 2 == 1)]
        w = a[(a[:, 7] == a[:, 8]) & (a[:, 9] >= 16)]

        def avg(k):
            """
            Take the mean of a metric when data exists.
            Args:
                k: Metric values to average.
            Returns:
                Scalar average or None for an empty tensor.
            """
            return float(k.mean()) if len(k) else None

        return {
            "n": len(y),
            "ce": avg(y[:, 0]),
            "brier": avg(y[:, 1]),
            "responseBrier": avg(y[:, 2]),
            "accuracy": avg(y[y[:, 4] > 0, 3]),
            "policy": avg(a[:, 5]),
            "top": avg(a[:, 6]),
            "winningPolicy": avg(w[:, 5]),
            "winningTop": avg(w[:, 6]),
            "winningRows": len(w),
        }

    return {
        "all": calc(ys),
        "response": calc(ys[(ys[:, 11] == 1) | (ys[:, 11] == 3)]),
        "early": calc(ys[ys[:, 9] < 32]),
        "late": calc(ys[ys[:, 9] >= 60]),
    }


def main():
    """
    Load separate response pools, train candidate checkpoints and record the
    selected epoch.
    Returns:
        None.
    """
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fresh", nargs="+", required=True)
    cli.add_argument("--replay")
    cli.add_argument("--dev", required=True)
    cli.add_argument(
        "--init", default="packages/agents/src/graph/checkpoint.json"
    )
    cli.add_argument("--name", default="g3")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=33411)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--epochs", type=int, default=8)
    cli.add_argument("--batch", type=int, default=384)
    cli.add_argument(
        "--fraction",
        type=float,
        default=0.40,
        help="Replay examples added per fresh row",
    )
    cli.add_argument("--lr", type=float, default=0.001)
    cli.add_argument("--decay", type=float, default=0.967)
    cli.add_argument("--advantage", type=float, default=2.25)
    cli.add_argument("--boost", type=float, default=5.0)
    cli.add_argument("--positive", type=float, default=1.7)
    cli.add_argument("--script", type=float, default=1.20)
    cli.add_argument("--policy", type=float, default=0.27)
    cli.add_argument("--kl", type=float, default=0.27)
    cli.add_argument("--focus", type=float, default=1.5)
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError(
            "Enable data validation by running Python without -O"
        )
    assert (
        min(args.threads, args.epochs, args.batch, args.lr) > 0
        and 0 < args.decay <= 1
    )
    if len(set(args.fresh)) != len(args.fresh) or args.replay in args.fresh:
        raise ValueError("Choose distinct fresh and replay inputs")
    assert (
        min(
            args.positive,
            args.script,
            args.policy,
            args.kl,
            args.fraction,
            args.focus,
        )
        >= 0
    )
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(args.seed)
    begin = time.monotonic()
    teacher = StationNet.load_json(args.init).eval()
    net = StationNet.load_json(args.init)
    valid = load_prefix(args.dev, "dev")
    if not any(
        b[4]
        and int(b[1]) % 2 == 1
        and b[1] == b[2]
        and b[8] >= 16
        for b in valid[0]
    ):
        raise ValueError(
            "The development set needs a supervised responder win "
            "after move 16"
        )
    seen = set()
    inputs = [load_prefix(p, "train", seen) for p in args.fresh]
    if args.replay:
        inputs.append(load_prefix(args.replay, "train", seen))
    ys = [
        targets(teacher, x, args, i < len(args.fresh))
        for i, x in enumerate(inputs)
    ]
    data = [x[0] for x in inputs]
    settings = {
        "args": vars(args),
        "parent": digest(args.init),
        "fit": digest(__file__),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sources": [x[1] for x in inputs],
        "dev": valid[1],
        "parameters": sum(v.numel() for v in net.parameters()),
    }
    (args.out / "settings.json").write_text(
        json.dumps(settings, indent=2, default=str) + "\n"
    )
    print(
        "Rows",
        [len(x) for x in data],
        "development",
        len(valid[0]),
        flush=True,
    )
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=args.lr,
        weight_decay=0.005
    )
    n = sum(len(x) for x in data[: len(args.fresh)])
    best = math.inf
    for epoch in range(args.epochs + 1):
        if epoch:
            net.train()
            for g in optimizer.param_groups:
                g["lr"] = args.lr * (
                    0.18
                    + 0.82
                    * math.cos((epoch - 1) * math.pi / (2 * args.epochs)) ** 2
                )
            # Stable ordering of the games before seeded shuffling makes
            # training independent of worker speed when matches are generated.
            tasks = [
                np.stack([np.full(len(x), i), np.arange(len(x))], 1)
                for i, x in enumerate(data[: len(args.fresh)])
            ]
            if args.replay:
                m = round(n * args.fraction)
                tasks.append(
                    np.stack(
                        [
                            np.full(m, len(inputs) - 1),
                            rng.choice(len(data[-1]), m),
                        ],
                        1,
                    )
                )
            tasks = rng.permutation(np.concatenate(tasks))
            for i in range(0, len(tasks), args.batch):
                idx = tasks[i: i + args.batch]
                groups = [idx[idx[:, 0] == j, 1] for j in range(len(inputs))]
                b = Batch(
                    torch.from_numpy(
                        np.concatenate([x[g] for x, g in zip(data, groups)])
                    )
                )
                t = torch.cat([y[g] for y, g in zip(ys, groups)])
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(net, b, t, args)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 2.0, error_if_nonfinite=True
                )
                optimizer.step()
        path = args.out / f"e{epoch}.json"
        net.save_json(path, f"{args.name}-e{epoch}")
        metrics = measure(StationNet.load_json(path), valid, args.batch)
        m = metrics["all"]
        # Evaluation includes the parent at epoch zero. The composite is a
        # diagnostic shortlist. Champion selection still requires games.
        score = m["ce"] + 1.5 * m["responseBrier"] + 0.08 * m["winningPolicy"]
        row = {
            "epoch": epoch,
            "seconds": time.monotonic() - begin,
            "score": score,
            "metrics": metrics,
            "digest": digest(path),
        }
        with (args.out / "history.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        if score < best:
            best = score
            (args.out / "best.json").write_text(
                json.dumps(row, indent=2) + "\n"
            )
        print(
            f"{epoch:2} score {score:.5f} value {m['ce']:.5f} "
            f"RB {m['responseBrier']:.5f} "
            f"firsts {m['winningPolicy']:.4f} top {m['winningTop']:.3f} "
            f"all {m['top']:.3f} at {row['seconds']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
