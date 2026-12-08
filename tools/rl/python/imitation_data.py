"""
Finity RL - load an imitation dataset written by tools/rl/export-imitation.ts.

    python tools/rl/python/imitation_data.py --check data/imitation/medium-v1

The format is described at the top of export-imitation.ts.
Observations are rebuilt per batch (the station and slot features are stored
as bytes, the global features as float32), so a few hundred thousand examples
fit in memory easily. Validation games are split off whole, so no position
from a validation game is ever trained on.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT = "finity-imitation-v1"
ENCODING_VERSION = 1

FILES = {  # name: (dtype, columns per example; None = one value)
    "binary.u8": (np.uint8, "binaryDim"),
    "globals.f32": (np.dtype("<f4"), "globalDim"),
    "mask.bits": (np.uint8, "maskBytes"),
    "action.u16": (np.dtype("<u2"), None),
    "outcome.i8": (np.int8, None),
    "value_weight.u8": (np.uint8, None),
    "game.u32": (np.dtype("<u4"), None),
    "ply.u16": (np.dtype("<u2"), None),
}


@dataclass
class ImitationData:
    binary: np.ndarray        # (N, binary_dim) uint8, every value 0 or 1
    globals_: np.ndarray      # (N, global_dim) float32
    mask_bits: np.ndarray     # (N, mask_bytes) uint8
    action: np.ndarray        # (N,) int64
    outcome: np.ndarray       # (N,) float32: +1 win, -1 loss, 0 draw
    value_weight: np.ndarray  # (N,) float32: 1 where the outcome is a result
    game: np.ndarray          # (N,) int64, unique across all loaded datasets
    ply: np.ndarray           # (N,) int64
    obs_dim: int
    action_count: int
    max_moves: int
    sources: list = field(default_factory=list)
    metas: list = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.action)

    def obs(self, idx: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [self.binary[idx].astype(np.float32), self.globals_[idx]],
            axis=1
        )

    def masks(self, idx: np.ndarray) -> np.ndarray:
        return np.unpackbits(
            self.mask_bits[idx], axis=1, bitorder="little"
        )[:, : self.action_count].astype(bool)


def _read(path: Path, meta: dict) -> dict:
    n = meta["examples"]
    out = {}
    for name, (dtype, cols) in FILES.items():
        a = np.fromfile(path / name, dtype=dtype)
        width = meta[cols] if cols else 1
        if a.size != n * width:
            raise ValueError(
                f"{path / name} has {a.size} values, expected {n} x {width}"
            )
        out[name] = a.reshape(n, width) if cols else a
    return out


def load(paths) -> ImitationData:
    """
    Load one or more dataset directories into one dataset.
    """
    paths = [
        Path(p)
        for p in ([paths] if isinstance(paths, (str, Path)) else paths)
    ]
    parts, metas = [], []
    for p in paths:
        meta = json.loads((p / "meta.json").read_text())
        if meta.get("format") != FORMAT:
            raise ValueError(f"{p} is not a {FORMAT} dataset")
        if meta["encodingVersion"] != ENCODING_VERSION:
            raise ValueError(
                f"{p} uses encoding version {meta['encodingVersion']}; "
                f"this code expects {ENCODING_VERSION}. Re-export it."
            )
        if metas and (
            meta["obsDim"],
            meta["actionCount"],
            meta["maxMoves"],
        ) != (
            metas[0]["obsDim"],
            metas[0]["actionCount"],
            metas[0]["maxMoves"],
        ):
            raise ValueError(f"{p} has different sizes from {paths[0]}")
        parts.append(_read(p, meta))
        metas.append(meta)

    games, offset = [], 0
    for part, meta in zip(parts, metas):
        games.append(part["game.u32"].astype(np.int64) + offset)
        offset += meta["games"]

    def cat(name):
        return np.concatenate([part[name] for part in parts])

    return ImitationData(
        binary=cat("binary.u8"),
        globals_=cat("globals.f32").astype(np.float32),
        mask_bits=cat("mask.bits"),
        action=cat("action.u16").astype(np.int64),
        outcome=cat("outcome.i8").astype(np.float32),
        value_weight=cat("value_weight.u8").astype(np.float32),
        game=np.concatenate(games),
        ply=cat("ply.u16").astype(np.int64),
        obs_dim=metas[0]["obsDim"],
        action_count=metas[0]["actionCount"],
        max_moves=metas[0]["maxMoves"],
        sources=[str(p) for p in paths],
        metas=metas,
    )


def split_by_game(data: ImitationData, val_frac: float, seed: int):
    """
    (train indices, validation indices), with whole games on each side.
    """
    games = np.unique(data.game)
    rng = np.random.default_rng(seed)
    n_val = round(len(games) * val_frac)
    if val_frac > 0 and n_val == 0 and len(games) > 1:
        n_val = 1
    val_games = (
        rng.choice(games, size=n_val, replace=False)
        if n_val
        else np.array([], dtype=np.int64)
    )
    is_val = np.isin(data.game, val_games)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def batches(idx: np.ndarray, batch_size: int, rng: np.random.Generator):
    order = rng.permutation(idx)
    for start in range(0, len(order), batch_size):
        yield order[start: start + batch_size]


def write_dataset(
    path,
    binary,
    globals_,
    masks,
    action,
    outcome,
    value_weight,
    game,
    ply,
    extra=None,
) -> None:
    """
    Write the same format as export-imitation.ts.

    Used by the tests and for synthetic data.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    binary = np.asarray(binary, dtype=np.uint8)
    masks = np.asarray(masks, dtype=bool)
    n = len(action)
    mask_bits = np.packbits(masks, axis=1, bitorder="little")
    arrays = {
        "binary.u8": binary,
        "globals.f32": np.asarray(globals_, dtype="<f4"),
        "mask.bits": mask_bits,
        "action.u16": np.asarray(action, dtype="<u2"),
        "outcome.i8": np.asarray(outcome, dtype=np.int8),
        "value_weight.u8": np.asarray(value_weight, dtype=np.uint8),
        "game.u32": np.asarray(game, dtype="<u4"),
        "ply.u16": np.asarray(ply, dtype="<u2"),
    }
    for name, a in arrays.items():
        a.tofile(path / name)
    meta = {
        "format": FORMAT,
        "encodingVersion": ENCODING_VERSION,
        "obsDim": binary.shape[1] + np.asarray(globals_).shape[1],
        "actionCount": masks.shape[1],
        "binaryDim": binary.shape[1],
        "globalDim": np.asarray(globals_).shape[1],
        "maskBytes": mask_bits.shape[1],
        "maxMoves": 300,
        "examples": n,
        "games": int(np.max(game)) + 1 if n else 0,
        "skipped": {},
        **(extra or {}),
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2))


def check(data: ImitationData) -> dict:
    """
    Invariants every dataset must satisfy; raises on the first that fails.
    """
    idx = np.arange(len(data))
    if not np.isin(data.binary, (0, 1)).all():
        raise ValueError("station or slot features other than 0 and 1")
    masks = data.masks(idx)
    if not masks[idx, data.action].all():
        bad = int(np.flatnonzero(~masks[idx, data.action])[0])
        raise ValueError(
            f"example {bad}: the chosen action {data.action[bad]} "
            "is not marked legal"
        )
    if not np.isin(data.outcome, (-1, 0, 1)).all():
        raise ValueError("outcomes other than -1, 0, +1")
    legal = masks.sum(axis=1)
    return {
        "examples": len(data), "games": len(np.unique(data.game)),
        "legal moves per position (median)": float(np.median(legal)),
        "chance accuracy (mean of 1/legal)": float(np.mean(1.0 / legal)),
        "outcomes win/draw/loss": [
            int((data.outcome == 1).sum()),
            int((data.outcome == 0).sum()),
            int((data.outcome == -1).sum()),
        ],
        "examples with a usable outcome": int(data.value_weight.sum()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Check an imitation dataset.")
    ap.add_argument(
        "--check", nargs="+", required=True, help="dataset directories"
    )
    a = ap.parse_args()
    for k, v in check(load(a.check)).items():
        print(f"{k}: {v}")
