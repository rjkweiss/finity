"""
Check TypeScript and PyTorch graph predictions on identical positions and
legal moves.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import torch
from network import META, WIDTH, A, Batch, C, F, K, N, S, StationNet

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT.parents[1] / "packages/agents/src/graph/checkpoint.json"


@torch.no_grad()
def compare(path):
    """
    Run the TypeScript probe and compare all seat and candidate logits.
    Args:
        path: Full graph checkpoint path.
    Returns:
        Position and action counts with maximum absolute value
        and policy errors.
    Raises:
        AssertionError: Samples are absent, values are nonfinite or
        absolute error reaches 0.0001.
    """
    model = StationNet.load_json(path).eval()
    torch.set_num_threads(1)
    command = ["node", "--import", "tsx", "src/probe.ts", str(path)]
    output = subprocess.check_output(command, cwd=ROOT, text=True)
    positions, actions, max_v, max_p = 0, 0, 0, 0
    for record in map(json.loads, output.splitlines()):
        n = record["size"]
        count = len(record["policy"])
        rows = torch.zeros(((count + K - 1) // K, WIDTH))
        rows[:, 0], rows[:, 1], rows[:, 6] = n, record["actor"], K
        edges, nodes, context, moves = rows[:, META:].split(
            [N * N, S * N * F, S * C, K * (A + 2)], dim=-1
        )
        edges[:] = torch.tensor(record["edges"])
        nodes[:, : n * N * F] = torch.tensor(record["nodes"])
        context[:, : n * C] = torch.tensor(record["context"])
        moves.view(len(rows), K, A + 2)[:] = torch.nn.functional.pad(
            torch.tensor(record["proposals"]), (0, 0, 0, K * len(rows) - count)
        ).reshape(len(rows), K, A + 2)
        values, policy = model(Batch(rows))
        a = values[0, :n] - torch.tensor(record["values"])
        b = policy.flatten()[:count] - torch.tensor(record["policy"])
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        max_v = max(max_v, a.abs().max().item())
        max_p = max(max_p, b.abs().max().item())
        positions += 1
        actions += count
    assert positions and actions and max(max_v, max_p) < 0.0001
    return {
        "positions": positions,
        "actions": actions,
        "maxValueError": max_v,
        "maxPolicyError": max_p,
    }


def assemble(path, head):
    """
    Merge a specialist action head only after verifying its parent bytes.
    Args:
        path: Parent checkpoint path.
        head: Opening head JSON path.
    Returns:
        Full checkpoint dictionary with the head's name and action tensors.
    Raises:
        ValueError: The parent digest or expected parameter names disagree.
    """
    data = path.read_bytes()
    hint = json.loads(head.read_text())
    if hint["parent"] != hashlib.sha256(data).hexdigest():
        raise ValueError(
            "The opening head requires a different parent checkpoint"
        )
    if set(hint["weights"]) != {
        "action.weight",
        "action.bias",
        "policy.weight",
    }:
        raise ValueError("Expected only the three action parameters")
    model = json.loads(data)
    model["name"] = hint["name"]
    model["weights"].update(hint["weights"])
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", nargs="?", default=DEFAULT, type=Path)
    p.add_argument(
        "--head",
        type=Path,
        help="Check a partial move policy on its frozen parent",
    )
    p.add_argument(
        "--out", type=Path, help="Save the result of a successful check"
    )
    args = p.parse_args()
    if args.head:
        with tempfile.TemporaryDirectory() as temp:
            merged = Path(temp).resolve() / "assembled.json"
            merged.write_text(json.dumps(assemble(args.checkpoint, args.head)))
            payload = json.dumps(compare(merged))
    else:
        payload = json.dumps(compare(args.checkpoint.resolve()))
    if args.out:
        if args.out.resolve() in {
            p.resolve() for p in (args.checkpoint, args.head) if p
        }:
            p.error("Choose an output distinct from the model")
        args.out.write_text(payload + "\n")
    print(payload)
