"""
Collect and deduplicate four-player response histories within one
declared pattern
partition.
"""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def collect(part, files, pool):
    """
    Reserve the requested families and merge identical histories,
    preferring the standard control.
    Args:
        part: Named partition in split.json.
        files: Plain or gzip JSONL match files.
        pool: Skip records outside the selected pool when true.
    Returns:
        Sorted episode dictionaries and filtering counts.
    Raises:
        ValueError: Outcomes conflict, records are ineligible or
        no input survives.
    """
    split_path = Path("tools/training-runner/split.json")
    families = json.loads(split_path.read_text())[part]
    allowed = set(families[:56] if part == "train" else families)
    rows = {}
    stats = Counter()
    fields = (
        "id",
        "size",
        "pattern",
        "indices",
        "winner",
        "reason",
        "hash",
        "source",
        "policy",
        "recommendations",
        "traces",
        "played",
        "arm",
    )
    for path in files:
        stream = gzip.open if path.suffix == ".gz" else open
        with stream(path, "rt", encoding="utf-8") as f:
            for line in f:
                g = json.loads(line)
                pattern = g["pattern"]
                key = "".join("b" if c == pattern[0] else "w" for c in pattern)
                if g["size"] != 4 or key not in allowed:
                    if pool:
                        stats["excluded"] += 1
                        continue
                    raise ValueError(
                        f"{path} has a record outside the "
                        "requested split"
                    )
                if len(g["policy"]) != 4:
                    raise ValueError("Expected a policy mask for four players")
                hero = g.get("p", g.get("hero", -1))
                if hero < 0 and g.get("players", []).count("hard") == 1:
                    hero = g["players"].index("hard")
                if hero not in (-1, 0, 1, 2, 3):
                    raise ValueError("Invalid actor index")
                row = {k: g[k] for k in fields if k in g}
                row["hero"] = hero
                fingerprint = (pattern, tuple(g["indices"]))
                old = rows.get(fingerprint)
                if old is not None:
                    if any(
                        row[k] != old[k]
                        for k in ("hash", "winner", "reason")
                    ):
                        raise ValueError(
                            "Conflicting outcomes for one history"
                        )
                    stats["duplicates"] += 1
                    # Count a shared history once. Prefer the regular,
                    # unscripted control.
                    if (row.get("arm") != "g1", row.get("id", "")) >= (
                        old.get("arm") != "g1",
                        old.get("id", ""),
                    ):
                        continue
                rows[fingerprint] = row
    if not rows:
        raise ValueError("No eligible records")
    return [rows[k] for k in sorted(rows)], stats


def main():
    """
    Read the requested partition and write the deduplicated
    episodes to a new JSONL
    file.
    Returns:
        None.
    """
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("train", "dev"))
    cli.add_argument("target", type=Path)
    cli.add_argument("files", type=Path, nargs="+")
    cli.add_argument("--pool", action="store_true")
    a = cli.parse_args()
    rows, stats = collect(a.split, a.files, a.pool)
    with a.target.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            stats[row["reason"]] += 1
    print(a.target, len(rows), "histories", dict(stats))


if __name__ == "__main__":
    main()
