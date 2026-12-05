"""
Finity RL - make the small weights file the TypeScript tests use.

    python tools/rl/python/make_learned_fixture.py

Writes packages/agents/tests/fixtures/learned-tiny.json: a random
431-16-16-448 network packed by the SAME code that exports real policies
(export_policy.pack_mlp), plus numpy's answers on three inputs. The TypeScript
tests check that their forward pass reproduces those answers, so the two
languages are tested against one file format. Run from the repo root; safe to
rerun (the file is self-consistent whatever numpy version makes it).
"""
import json
from pathlib import Path

import numpy as np
from export_policy import fixtures_from, pack_mlp

OUT = Path("packages/agents/tests/fixtures/learned-tiny.json")


def main() -> None:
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
