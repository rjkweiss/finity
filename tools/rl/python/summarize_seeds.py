"""
Compare first and sustained score thresholds across seeded reward-shaping runs.
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path

CONDITIONS = ("none", "full", "race-urgency", "own")
NAME = re.compile(r"h1-(none|full|race-urgency|own)-random-1m-s(\d+)$")


def read_eval(path: Path) -> dict[str, list[dict]]:
    """
    Group evaluation rows by opponent in file order.
    Args:
        path: Path to a run's eval.csv.
    Returns:
        Opponent names mapped to steps, scores and win counts.
    """
    out: dict[str, list[dict]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["opponent"], []).append(
                {
                    "steps": int(row["env_steps"]),
                    "score": float(row["score"]),
                    "wins": int(row["wins"]),
                }
            )
    return out


def milestone(rows: list[dict], threshold: float):
    """
    Locate the first threshold crossing and the first one sustained
    through all later checks.
    Args:
        rows: Evaluation rows in chronological order.
        threshold: Minimum qualifying score.
    Returns:
        First and sustained step counts, with None for an unreached milestone.
    """
    first = next((r["steps"] for r in rows if r["score"] >= threshold), None)
    stable = None
    for i, r in enumerate(rows):
        if all(x["score"] >= threshold for x in rows[i:]):
            stable = r["steps"]
            break
    return first, stable


def collect(runs_dir: Path, threshold: float) -> list[dict]:
    """
    Find named h1 runs with random-opponent evaluations and summarize
    each seed.
    Args:
        runs_dir: Directory containing run subdirectories.
        threshold: Random-opponent score target.
    Returns:
        Per-run milestone and final score dictionaries.
    """
    found = []
    for d in sorted(runs_dir.iterdir()):
        m = NAME.match(d.name)
        if not m or not (d / "eval.csv").exists():
            continue
        ev = read_eval(d / "eval.csv")
        if "random" not in ev:
            continue
        rnd, easy = ev["random"], ev.get("easy", [])
        first, stable = milestone(rnd, threshold)
        found.append(
            {
                "condition": m.group(1),
                "seed": int(m.group(2)),
                "first": first,
                "stable": stable,
                "final_random": rnd[-1]["score"],
                "final_steps": rnd[-1]["steps"],
                "final_easy": easy[-1]["score"] if easy else None,
                "easy_wins": sum(r["wins"] for r in easy),
            }
        )
    return found


def fmt(x) -> str:
    """
    Format a step count for a summary table.
    Args:
        x: Step count or None.
    Returns:
        Comma-grouped value or a dash for a missing count.
    """
    return "-" if x is None else f"{x:,}"


def main() -> None:
    """
    Print per-seed and per-condition milestones for runs selected on
    the command line.
    Returns:
        None.
    Raises:
        SystemExit: No matching evaluation runs are available.
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default="runs")
    p.add_argument("--threshold", type=float, default=0.90)
    a = p.parse_args()

    runs = collect(Path(a.runs), a.threshold)
    if not runs:
        raise SystemExit(
            f"no runs named h1-<condition>-random-1m-s<seed> with an eval.csv "
            f"under {a.runs}"
        )

    print(
        f"M0 = an evaluation score of at least {a.threshold:.2f} against "
        f"random (100 games per check, every 51,200 steps)\n"
    )
    print(
        f"{'condition':<14}{'seed':>5}{'first M0':>12}{'stable M0':>12}"
        f"{'final vs random':>17}{'final vs Easy':>15}"
        f"{'Easy wins (all checks)':>24}"
    )
    for r in sorted(
        runs, key=lambda r: (CONDITIONS.index(r["condition"]), r["seed"])
    ):
        easy = "-" if r["final_easy"] is None else f"{r['final_easy']:.3f}"
        print(
            f"{r['condition']:<14}{r['seed']:>5}{fmt(r['first']):>12}"
            f"{fmt(r['stable']):>12}{r['final_random']:>17.3f}"
            f"{easy:>15}{r['easy_wins']:>24}"
        )

    print(
        f"\n{'condition':<14}{'runs':>5}{'reached M0':>12}"
        f"{'by 500,000':>12}{'median first M0':>17}"
        f"{'range':>22}{'median final vs random':>25}"
    )
    for c in CONDITIONS:
        rs = [r for r in runs if r["condition"] == c]
        if not rs:
            continue
        hit = [r["first"] for r in rs if r["first"] is not None]
        by_half = sum(1 for h in hit if h <= 500_000)
        med = f"{int(statistics.median(hit)):,}" if hit else "-"
        rng = f"{min(hit):,} to {max(hit):,}" if hit else "-"
        fin = statistics.median(r["final_random"] for r in rs)
        print(
            f"{c:<14}{len(rs):>5}{f'{len(hit)} of {len(rs)}':>12}"
            f"{f'{by_half} of {len(rs)}':>12}{med:>17}{rng:>22}"
            f"{fin:>25.3f}"
        )
    print(
        "\nNote: step counts are from 100-game evaluations every 51,200 steps;"
        " treat differences of one or two checks as noise."
    )


if __name__ == "__main__":
    main()
