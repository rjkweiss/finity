"""
Pack a trained duel actor for browser inference and verify its logits against
PyTorch on seeded inputs.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

import numpy as np

FORMAT = "finity-mlp-v1"
ENCODING_VERSION = 1


def _b64(a: np.ndarray) -> str:
    """
    Serialize network parameters as contiguous little-endian float32 values.
    Args:
        a: Numeric parameter array.
    Returns:
        ASCII base64 payload.
    """
    return base64.b64encode(
        np.ascontiguousarray(a, dtype="<f4").tobytes()
    ).decode("ascii")


def _unb64(s: str) -> np.ndarray:
    """
    Decode packed float32 values.
    Args:
        s: Base64 parameter string.
    Returns:
        One-dimensional NumPy array in serialization order.
    """
    return np.frombuffer(base64.b64decode(s), dtype="<f4").astype(np.float32)


def numpy_forward(layers, x: np.ndarray) -> np.ndarray:
    """
    Apply dense layers with tanh on every hidden layer to mirror
    browser inference.
    Args:
        layers: Ordered weight and bias pairs.
        x: Observation vector or batch of row vectors.
    Returns:
        Float32 logits preserving any batch dimension.
    """
    a = np.asarray(x, dtype=np.float32)
    for i, (w, b) in enumerate(layers):
        a = a @ w.T + b
        if i < len(layers) - 1:
            a = np.tanh(a)
    return a.astype(np.float32)


def pack_mlp(
    layers,
    *,
    obs_dim: int,
    action_count: int,
    max_moves: int,
    meta: dict,
    fixtures: list,
) -> dict:
    """
    Validate adjacent layer dimensions and pack a versioned policy export.
    Args:
        layers: Dense weight matrices and bias vectors in forward order.
        obs_dim: Number of features per observation.
        action_count: Number of action IDs before masking.
        max_moves: Move cap used to normalize observations.
        meta: Training and export provenance.
        fixtures: Observation and logit examples for inference checks.
    Returns:
        JSON-ready policy containing shapes, encoded parameters and
        reference outputs.
    Raises:
        ValueError: Layers are missing or their dimensions disagree.
    """
    if not layers:
        raise ValueError("no layers")
    nin = obs_dim
    packed_layers = []
    for i, (w, b) in enumerate(layers):
        w, b = np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)
        if w.ndim != 2 or w.shape[1] != nin:
            raise ValueError(
                f"layer {i}: weight shape {w.shape} does not take {nin} inputs"
            )
        if b.shape != (w.shape[0],):
            raise ValueError(
                f"layer {i}: bias shape {b.shape} does not match "
                f"{w.shape[0]} outputs"
            )
        packed_layers.append({
            "nin": int(w.shape[1]),
            "nout": int(w.shape[0]),
            "w": _b64(w),
            "b": _b64(b),
        })
        nin = w.shape[0]
    if nin != action_count:
        raise ValueError(
            f"last layer gives {nin} outputs, expected {action_count} actions"
        )
    return {
        "format": FORMAT,
        "encodingVersion": ENCODING_VERSION,
        "obsDim": obs_dim,
        "actionCount": action_count,
        "maxMoves": max_moves,
        "layers": packed_layers,
        "meta": meta,
        "fixtures": fixtures,
    }


def decode_layers(packed: dict) -> list:
    """
    Restore the policy's dense layer arrays.
    Args:
        packed: Policy dictionary produced by pack_mlp.
    Returns:
        Ordered pairs of output-by-input matrices and biases.
    """
    return [
        (
            _unb64(layer["w"]).reshape(layer["nout"], layer["nin"]),
            _unb64(layer["b"])
        )
        for layer in packed["layers"]
    ]


def fixtures_from(layers, obs: np.ndarray) -> list:
    """
    Compute expected logits for example observations.
    Args:
        layers: Actor layers in inference order.
        obs: Batch of reference inputs.
    Returns:
        JSON-compatible observation and logit pairs.
    """
    out = numpy_forward(layers, obs)
    return [
        {
            "obs": [float(v) for v in sample],
            "logits": [float(v) for v in logits]
        } for sample, logits in zip(obs, out)
    ]


def load_actor(path: str):
    """
    Read the actor parameters from a trusted checkpoint on CPU.
    Args:
        path: Local checkpoint from a trusted training run.
    Returns:
        Ordered NumPy layer pairs and original checkpoint dictionary.
    """
    # only here, so the packing code above can be tested without PyTorch
    import torch

    # our own files
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"]
    indices = sorted(
        int(m.group(1))
        for k in state
        if (m := re.fullmatch(r"actor\.(\d+)\.weight", k))
    )
    layers = [
        (
            state[f"actor.{i}.weight"].float().numpy(),
            state[f"actor.{i}.bias"].float().numpy(),
        )
        for i in indices
    ]
    return layers, ckpt


def export(
    checkpoint: str,
    out: str,
    n_fixtures: int = 3,
    seed: int = 0
) -> dict:
    """
    Cross-check NumPy and PyTorch outputs before writing the browser policy.
    Args:
        checkpoint: Trusted actor-critic checkpoint path.
        out: Destination JSON file.
        n_fixtures: Number of reference observations to include.
        seed: Seed used to sample reference observations.
    Returns:
        Exported policy dictionary.
    Raises:
        SystemExit: Reference outputs disagree beyond tolerance.
    """
    import torch
    from policy import MaskedActorCritic

    layers, ckpt = load_actor(checkpoint)
    cfg = ckpt["config"]
    obs_dim, action_count = ckpt["obs_dim"], ckpt["action_count"]

    model = MaskedActorCritic(obs_dim, action_count, cfg["hidden"])
    model.load_state_dict(ckpt["model"])
    obs = np.random.default_rng(seed).random(
        (n_fixtures, obs_dim), dtype=np.float32)
    with torch.no_grad():
        torch_logits = model.actor(torch.as_tensor(obs)).numpy()
    ours = numpy_forward(layers, obs)
    if not np.allclose(ours, torch_logits, atol=1e-4):
        raise SystemExit(
            "export mismatch: the browser arithmetic differs from PyTorch "
            f"by {np.abs(ours - torch_logits).max():.2e}"
        )

    fixtures = [
        {
            "obs": [float(v) for v in o],
            "logits": [float(v) for v in l]
        } for o, l in zip(obs, torch_logits)
    ]
    meta = {
        "run": cfg["name"],
        "iteration": ckpt["iteration"],
        "envSteps": ckpt["env_steps"],
        "trainedAgainst": cfg["opponents"],
        "seed": cfg["seed"],
        "source": Path(checkpoint).name,
    }
    packed = pack_mlp(
        layers,
        obs_dim=obs_dim,
        action_count=action_count,
        max_moves=cfg["max_moves"],
        meta=meta,
        fixtures=fixtures
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(packed, f, separators=(",", ":"))
    params = sum(w.size + b.size for w, b in layers)
    size_mb = Path(out).stat().st_size / 1e6
    mismatch = np.abs(ours - torch_logits).max()
    print(
        f"wrote {out}: {params:,} parameters, {size_mb:.2f} MB; "
        f"{meta['run']} iteration {meta['iteration']} "
        f"({meta['envSteps']:,} steps); browser arithmetic matches PyTorch "
        f"to {mismatch:.1e}"
    )
    return packed


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=(
            "Export the actor network to a JSON weights file for the browser."
        )
    )
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--fixtures", type=int, default=3)
    a = p.parse_args()
    export(a.checkpoint, a.out, a.fixtures)
