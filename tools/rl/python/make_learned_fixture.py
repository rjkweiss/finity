"""
Regenerate the small two-player policy fixture used for TypeScript and NumPy
inference comparisons.

Run from the repository root. This rewrites
packages/agents/tests/fixtures/learned-tiny.json.
"""
import json
from pathlib import Path

import numpy as np
from export_policy import fixtures_from, pack_mlp

OUT = Path("packages/agents/tests/fixtures/learned-tiny.json")


def main() -> None:
    """
    Write seeded weights and three reference outputs to the agent test fixture
    from the repository root.
    Returns:
        None.
    """
    rng = np.random.default_rng(7)
    dims = [431, 16, 16, 448]
    layers = [
        (
            rng.normal(size=(dims[i + 1], dims[i])).astype(np.float32)
            * 0.3,
            rng.normal(size=dims[i + 1]).astype(np.float32) * 0.1,
        )
        for i in range(3)
    ]
    obs = rng.random((3, 431), dtype=np.float32)
    packed = pack_mlp(
        layers,
        obs_dim=431,
        action_count=448,
        max_moves=300,
        meta={"run": "tiny-test-network"},
        fixtures=fixtures_from(layers, obs)
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(packed, f, separators=(",", ":"))
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
