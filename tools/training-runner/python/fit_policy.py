"""
Fit the action head on complete legal lists while
keeping graph embeddings fixed.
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
from network import StationNet


def digest(path):
    """
    Fingerprint a policy training input.
    Args:
        path: Artifact to read.
    Returns:
        Hexadecimal SHA-256 digest.
    """
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(prefix, args):
    """
    Filter response examples and weight target actions using their
    outcomes and the control result.
    Args:
        prefix: Shared path prefix of response export files.
        args: Arm, family, gain and round settings.
    Returns:
        Feature rows, labeled samples and export metadata.
    Raises:
        ValueError: No selected labels exist or the control result
        is ambiguous.
    """
    meta = json.loads(Path(prefix + ".json").read_text())
    assert (
        meta["width"] == 80
        and meta["part"] == "train"
        and meta["parent"] == digest(args.init)
    )
    assert (
        digest(prefix + ".bin") == meta["sha256"]
        and digest(prefix + ".jsonl") == meta["labels"]
    )
    feats = np.memmap(
        prefix + ".bin", mode="c", dtype="<f4", shape=(meta["choices"], 80)
    )
    rows = [
        json.loads(v)
        for v in Path(prefix + ".jsonl").read_text().splitlines()
    ]
    assert len(rows) == meta["decisions"]
    split = json.loads(
        Path("tools/training-runner/split.json").read_text()
    )["train"]
    arms = set(args.arms.split(","))
    # The result of a G1 control on the same assigned start may upweight
    # new wins.
    incumbent = {}
    for r in rows:
        for label in r["labels"]:
            if label["arm"] == "g1":
                key = r["pattern"], r["p"]
                if (
                    args.gain
                    and key in incumbent
                    and incumbent[key] != label["win"]
                ):
                    raise ValueError(
                        "Ambiguous G1 result for this start. "
                        "Use one control per start or --gain 0."
                    )
                incumbent[key] = label["win"]
    samples = []
    for r in rows:
        fam = "".join(
            "b" if c == r["pattern"][0] else "w"
            for c in r["pattern"]
        )
        assert fam in split[:56]
        if r["round"] > args.rounds:
            continue
        groups = r["groups"]
        count = len(groups)
        if not count:
            continue
        arm_actions = {}
        for label in r["labels"]:
            if label["arm"] not in arms or not label["script"]:
                continue
            assert label["reason"] in (
                "cap", "forced_draw", "repetition", "finish"
            )
            arm_actions.setdefault(label["j"], []).append(label)
        for j, labels in sorted(arm_actions.items()):
            # Shared prefixes are one observation, regardless of how many
            # differently named continuations chose the same action.
            score = sum(label["win"] for label in labels) / len(labels)
            old = incumbent.get((r["pattern"], r["p"]))
            gain = score * (1 + args.gain if old is False else 1.0)
            held = split.index(fam) >= args.limit
            mask = np.array([g == groups[j] for g in groups])
            samples.append(
                {
                    "at": r["offset"],
                    "size": count,
                    "label": j,
                    "correct": mask,
                    "round": r["round"],
                    "weight": gain,
                    "win": score > 0,
                    "held": held,
                    "parent": r["parent"],
                    "family": fam,
                }
            )
    if not samples:
        raise ValueError("No labeled positions for these arms and rounds")
    return feats, samples, meta


def pack(x, samples, net):
    """
    Pad candidate lists and verify logits against the parent policy.
    Args:
        x: Contiguous candidate feature rows.
        samples: Example offsets, target indices and training weights.
        net: Parent network used for the consistency check.
    Returns:
        Features, legal mask, action labels, equivalent-group masks
        and weights.
    Raises:
        AssertionError: Parent scores disagree with the supplied features.
    """
    n, maxn = len(samples), max(t["size"] for t in samples)
    features = torch.zeros(n, maxn, x.shape[1])
    legal = torch.zeros(n, maxn, dtype=torch.bool)
    same = torch.zeros_like(legal)
    at = torch.tensor([t["label"] for t in samples])
    weight = torch.tensor([float(t["weight"]) for t in samples])
    parent = torch.full((n, maxn), -1e6)
    for i, t in enumerate(samples):
        k = t["size"]
        features[i, :k] = torch.from_numpy(x[t["at"]: t["at"] + k])
        parent[i, :k] = torch.tensor(t["parent"])
        legal[i, :k] = True
        same[i, :k] = torch.from_numpy(t["correct"])
    z = logits(net, features, legal)
    err = (z - parent).abs().max().item()
    assert err < 0.0002, f"Incompatible embedding or policy head ({err})"
    return features, legal, at, same, weight


def logits(net, features, legal):
    """
    Apply the fitted action layers and suppress padding.
    Args:
        net: Station network containing the action head.
        features: Padded candidate features.
        legal: Boolean mask of real candidates.
    Returns:
        Masked score matrix indexed by sample and action.
    """
    logits = net.policy(F.relu(net.action(features))).squeeze(-1)
    return logits.masked_fill(~legal, -1e6)


@torch.no_grad()
def evaluate(net, x, legal, actions, same, samples):
    """
    Measure exact and group-level agreement across training
    and held-out subsets.
    Args:
        net: Policy network being assessed.
        x: Padded candidate features.
        legal: Valid candidate mask.
        actions: Reference action indices.
        same: Mask of actions in each reference group.
        samples: Labels and split annotations.
    Returns:
        Per-subset accuracy, loss, rank and margin summaries.
    """
    z = torch.cat(
        [
            logits(net, x[i: i + 96], legal[i: i + 96])
            for i in range(0, len(x), 96)
        ]
    )
    top = z.argmax(-1)
    loss = torch.logsumexp(z, 1) - torch.logsumexp(
        z.masked_fill(~same, -1e6), 1
    )
    right = same[torch.arange(len(z)), top]
    first = z.masked_fill(~same, -1e6).amax(1)
    rank = (z > first[:, None]).sum(1) + 1
    ahead = first - z.masked_fill(same, -1e6).amax(1)

    def collect(js):
        """
        Aggregate evaluation statistics over selected rows.
        Args:
            js: Example indices in this subset.
        Returns:
            Metric dictionary or None for an empty subset.
        """
        if not js:
            return None

        def mean(v):
            """
            Compute the current subset's mean.
            Args:
                v: Tensor containing one measurement per example.
            Returns:
                Scalar average over the selected examples.
            """
            return float(v[js].float().mean())

        return {
            "n": len(js),
            "top": mean(right),
            "exact": mean(actions == top),
            "loss": mean(loss),
            "rank": mean(rank),
            "margin": mean(ahead),
            "top20": mean(rank <= 20),
        }

    return {
        k: collect([i for i, r in enumerate(samples) if f(r)])
        for k, f in {
            "trained": lambda r: not r["held"] and r["weight"] > 0,
            "other": lambda r: not r["held"] and r["weight"] == 0,
            "held": lambda r: r["held"],
            **{
                str(j): lambda r, j=j: r["round"] == j
                for j in range(1, 1 + max(r["round"] for r in samples))
            },
        }.items()
    }


def main():
    """
    Fit and export an opening policy head tied to its exact parent checkpoint.
    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data")
    parser.add_argument("--arms", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--init", default="packages/agents/src/graph/checkpoint.json"
    )
    parser.add_argument("--limit", type=int, default=56)
    parser.add_argument("--gain", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=7741)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--lr", type=float, default=0.008)
    parser.add_argument("--exact", type=float, default=0.3)
    parser.add_argument("--anchor", type=float, default=0.01)
    parser.add_argument("--name", default="g3")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError(
            "Enable data validation by running Python without -O"
        )
    if args.gain < 0 or args.anchor < 0 or args.rounds < 1:
        raise ValueError("Check gain, anchor and rounds")
    assert (
        0 < args.limit <= 56
        and min(args.batch, args.epochs, args.lr) > 0
        and 0 <= args.exact <= 1
    )
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(args.seed)
    net = StationNet.load_json(args.init)
    base = StationNet.load_json(args.init)
    base.requires_grad_(False)
    net.requires_grad_(False)
    net.action.requires_grad_(True)
    net.policy.requires_grad_(True)
    x, samples, meta = load(args.data, args)
    with torch.no_grad():
        features, legal, targets, same, weight = pack(x, samples, net)
    train = np.array(
        [
            i
            for i, t in enumerate(samples)
            if not t["held"] and t["weight"] > 0
        ],
        dtype=np.int64,
    )
    if len(train) == 0:
        raise ValueError("No first-place decisions in the training selection")
    args.out.mkdir(parents=True, exist_ok=False)
    settings = {
        "args": vars(args),
        "data": meta,
        "compiler": digest(__file__),
        "n": len(samples),
        "ntrain": len(train),
        "families": len({samples[i]["family"] for i in train}),
        "torch": torch.__version__,
        "parameters": sum(
            w.numel() for w in net.parameters() if w.requires_grad
        ),
    }
    (args.out / "settings.json").write_text(
        json.dumps(settings, default=str, indent=2) + "\n"
    )
    print(
        len(train),
        "rewarded decisions out of",
        len(samples),
        "in",
        settings["families"],
        "families",
    )
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.003,
    )
    for epoch in range(args.epochs + 1):
        if epoch:
            for g in opt.param_groups:
                g["lr"] = args.lr * (
                    0.16
                    + 0.84
                    * math.cos((epoch - 1) * math.pi / (2 * args.epochs)) ** 2
                )
            order = rng.permutation(train)
            for k in range(0, len(train), args.batch):
                ids = order[k: k + args.batch]
                z = logits(net, features[ids], legal[ids])
                exact = F.cross_entropy(z, targets[ids], reduction="none")
                direction = torch.logsumexp(z, 1) - torch.logsumexp(
                    z.masked_fill(~same[ids], -1e6), 1
                )
                nll = (1 - args.exact) * direction + args.exact * exact
                anchor = sum(
                    (w - w0).square().mean()
                    for w, w0 in zip(net.parameters(), base.parameters())
                    if w.requires_grad
                )
                loss = (weight[ids] * nll).sum() / weight[
                    ids
                ].sum() + args.anchor * anchor
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 2.0, error_if_nonfinite=True
                )
                opt.step()
        if epoch in (0, 1, 2, 5, args.epochs) or epoch % 10 == 0:
            weights = {
                k: [round(t, 8) for t in v.detach().flatten().tolist()]
                for k, v in net.named_parameters()
                if v.requires_grad
            }
            assert set(weights) == {
                "action.weight",
                "action.bias",
                "policy.weight",
            }
            path = args.out / f"e{epoch}.json"
            path.write_text(
                json.dumps(
                    {
                        "name": f"{args.name}-e{epoch}",
                        "parent": meta["parent"],
                        "weights": weights,
                    },
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            met = evaluate(net, features, legal, targets, same, samples)
            entry = {
                "epoch": epoch,
                "metrics": met,
                "seconds": time.monotonic() - start,
                "sha256": digest(path),
            }
            with (args.out / "history.jsonl").open("a") as f:
                f.write(json.dumps(entry) + "\n")
            print(
                epoch,
                *(
                    k + ":" + str(round(100 * val["top"]))
                    for k, val in met.items()
                    if val
                ),
                round(entry["seconds"], 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
