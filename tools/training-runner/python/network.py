"""
Decode exported station graphs and implement PyTorch message passing,
seat values and action scores.
Keep widths, relation scales and feature order aligned with
packages/agents/src/graph/features.ts and the training runner exporter.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

N, S, F, C, R, A, K, KEEP = 13, 4, 24, 40, 7, 32, 32, 20
META = 12
WIDTH = META + N * N + S * (N * F + C) + K * (A + 2)
FORMAT = dict(
    version=1,
    width=WIDTH,
    stations=N,
    relations=R,
    node=F,
    action=A,
    actions=K,
    meta=META,
    keep=KEEP,
    **{"global": C},
)
# Static neighborhood degrees are higher than the arrow degrees.
EDGE_SCALE = [0.3, 0.4, 1.0, 1.0, 1.0, 1.0, 0.8]
RELATION = (
    (torch.arange(1 << R)[:, None] >> torch.arange(R)) & 1
).float() * torch.tensor(EDGE_SCALE)


def dataset(prefix, split):
    """
    Verify dataset metadata and content before mapping its feature matrix.
    Args:
        prefix: File prefix shared by the .bin and .json files.
        split: Expected pattern partition.
    Returns:
        Copy-on-write float32 memory map and manifest.
    Raises:
        ValueError: The split, format or binary digest differs
        from expectations.
    """
    info = json.loads(Path(prefix + ".json").read_text())
    if info["split"] != split or any(info[k] != v for k, v in FORMAT.items()):
        raise ValueError(f"{prefix} is not a compatible {split} set")
    with open(prefix + ".bin", "rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != info["sha256"]:
            raise ValueError(f"{prefix} failed its digest check")
    return (
        np.memmap(
            prefix + ".bin",
            dtype="<f4",
            mode="c",
            shape=(info["rows"], WIDTH)
        ),
        info,
    )


class Batch:
    """
    Expose a packed row matrix as network features, action masks and
    supervision fields.
    """
    def __init__(self, x):
        """
        Unpack metadata, relations, nodes, global context and sampled moves.
        Args:
            x: Two-dimensional tensor with WIDTH columns per row.
        Returns:
            None.
        """
        size, actor, winner, remaining, policy, index, count = (
            x[:, :7].T.long()
        )
        self.size, self.actor, self.winner, self.remaining = (
            size,
            actor,
            winner,
            remaining,
        )
        self.policy, self.index = policy.bool(), index
        self.rows = torch.arange(len(x))
        self.active = torch.arange(S) < size[:, None]
        self.returns = torch.where(
            winner[:, None] < 0,
            self.active.float() / size[:, None],
            (torch.arange(S) == winner[:, None]).float(),
        )
        self.valid = torch.arange(K) < count[:, None]
        negatives = (
            torch.arange(K) >= KEEP
        ) & (torch.arange(K) != index[:, None])
        self.adjustment = (x[:, 11:12] * negatives).masked_fill(
            ~self.valid, -1e8
        )
        edges, nodes, context, moves = x[:, META:].split(
            [N * N, S * N * F, S * C, K * (A + 2)], dim=-1
        )
        self.edges = edges.long()
        self.nodes = nodes.reshape(-1, S, N, F)
        self.context = context.reshape(-1, S, C)
        moves = moves.reshape(-1, K, A + 2)
        self.src, self.dst = moves[:, :, 0].long(), moves[:, :, 1].long()
        self.moves = moves[:, :, 2:]


class StationNet(nn.Module):
    """
    Share relation-specific graph layers across seats and predict first-place
    and move logits.
    """

    def __init__(self, hidden=8, layers=2, seats=32, policy=24, ablate=False):
        """
        Allocate the graph encoder and its value and policy heads.
        Args:
            hidden: Station embedding width.
            layers: Number of message-passing layers.
            seats: Seat embedding width.
            policy: Action head hidden width.
            ablate: Zero out graph features for a diagnostic ablation.
        Returns:
            None.
        """
        super().__init__()
        self.config = {
            "hidden": hidden,
            "layers": layers,
            "seats": seats,
            "policy": policy,
            "ablate": ablate,
        }
        self.embed = nn.Linear(F, hidden)
        self.conv = nn.ModuleList(
            [nn.Linear((R + 1) * hidden, hidden) for _ in range(layers)]
        )
        self.seat = nn.Linear(C + hidden * 4, seats)
        self.value = nn.Linear(seats, 1, bias=False)
        self.action = nn.Linear(seats + 2 * hidden + A, policy)
        self.policy = nn.Linear(policy, 1, bias=False)

    def forward(self, b):
        """
        Propagate station messages, pool each seat and score the acting
        player's candidates.
        Args:
            b: Decoded Batch with station features and action endpoints.
        Returns:
            Seat logits with inactive entries masked, and raw candidate logits.
        """
        batch = len(b.size)
        h = self.config["hidden"]
        mask = b.nodes[..., :1]
        x = torch.relu(self.embed(b.nodes)) * mask
        if self.config["ablate"]:
            x = torch.zeros_like(x)
        else:
            # relation[batch, relation, receiver, neighbor], shared by all
            # seats
            adj = RELATION[b.edges].transpose(1, 2).reshape(batch, R * N, N)
            for layer in self.conv:
                flat = x.permute(0, 2, 1, 3).reshape(batch, N, S * h)
                neighbors = torch.bmm(adj, flat).reshape(batch, R, N, S, h)
                messages = neighbors.permute(0, 3, 2, 1, 4).reshape(
                    batch, S, N, R * h
                )
                x = torch.relu(x + layer(torch.cat([x, messages], -1))) * mask
        pooled = torch.cat(
            [
                b.context,
                x.sum(2) * 0.25,
                x.amax(2),
                (x * b.nodes[..., 1:2]).sum(2),
                x[:, :, 0],
            ],
            dim=-1,
        )
        z = torch.relu(self.seat(pooled))
        values = self.value(z).squeeze(-1).masked_fill(~b.active, -1e8)
        actor = z[b.rows, b.actor][:, None].expand(-1, K, -1)
        stations = x[b.rows, b.actor]
        features = torch.cat(
            [
                actor,
                stations[b.rows[:, None], b.src],
                stations[b.rows[:, None], b.dst],
                b.moves,
            ],
            dim=-1,
        )
        policy = self.policy(torch.relu(self.action(features))).squeeze(-1)
        return values, policy

    def save_json(self, path, name):
        """
        Serialize inference parameters in the compact browser format with a
        final newline.
        Args:
            path: Checkpoint destination.
            name: Model identifier to include in the export.
        Returns:
            None.
        Raises:
            ValueError: Graph-free diagnostic weights cannot be exported for
            deployment.
        """
        if self.config["ablate"]:
            raise ValueError(
                "A graph-free diagnostic model cannot be deployed."
            )
        data = dict(
            name=name,
            version=FORMAT["version"],
            **self.config,
            scale=EDGE_SCALE,
        )
        data["weights"] = {
            k: [round(x, 8) for x in w.detach().flatten().tolist()]
            for k, w in self.state_dict().items()
        }
        Path(path).write_text(
            json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
        )

    @classmethod
    def load_json(cls, path):
        """
        Reconstruct a station network from matching model parameters.
        Args:
            path: Path to a full JSON checkpoint.
        Returns:
            StationNet with loaded weights.
        Raises:
            AssertionError: Feature version or relation scales differ.
        """
        data = json.loads(Path(path).read_text())
        assert (
            data["version"] == FORMAT["version"]
            and data["scale"] == EDGE_SCALE
        )
        model = cls(
            **{
                k: data[k]
                for k in ("hidden", "layers", "seats", "policy", "ablate")
            }
        )
        model.load_state_dict(
            {
                k: torch.tensor(data["weights"][k]).reshape(w.shape)
                for k, w in model.state_dict().items()
            }
        )
        return model
