"""
Audit a rotation schedule and quantify the first-place gap per seat,
clustered by family.
"""

import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean, median


def percentile(values, p):
    return sorted(values)[round((len(values) - 1) * p)]


def canonical(p):
    return "".join("b" if token == p[0] else "w" for token in p)


def browser_mix(families, trials):
    """
    Adjust balanced coverage of patterns for the game's
    actual draw from a 6+6 bag.
    """
    strata = defaultdict(list)
    for p in sorted(families):
        strata[min(p.count("b"), p.count("w"))].append(families[p])
    if set(strata) != {2, 3, 4}:
        return None
    mass = {
        k: (2 if k < 4 else 1) * comb(6, k) * comb(6, 8 - k) / comb(12, 8)
        for k in strata
    }
    # Each entry in a family is +1 (challenger first),
    # -1/(n-1) (rival first), or 0.
    by_count = {}
    for k in sorted(strata):
        values = [v for block in strata[k] for v in block]
        by_count[k] = {
            "families": len(strata[k]),
            "probability": mass[k],
            "rate": mean(v > 0 for v in values),
            "perOpponent": mean(max(0, -v) for v in values),
            "gap": mean(values),
        }
    result = {
        key: sum(row["probability"] * row[key] for row in by_count.values())
        for key in ("rate", "perOpponent", "gap")
    }
    result["strata"] = by_count
    if all(len(group) >= 2 for group in strata.values()):
        groups = {k: list(map(mean, blocks)) for k, blocks in strata.items()}
        rng = random.Random(7123)

        def sample():
            return sum(
                mass[k] * sum(rng.choices(v, k=len(v))) / len(v)
                for k, v in groups.items()
            )

        draws = [sample() for _ in range(trials)]
        result["gap95"] = [percentile(draws, q) for q in (0.025, 0.975)]
    return result


def describe(rows, hero, complete, trials):
    n = rows[0]["size"]
    wins, firsts, families = Counter(), [0] * n, defaultdict(list)
    rivals = [0] * n
    reasons = Counter(r["reason"] for r in rows)
    seats = Counter()
    stats = defaultdict(list)
    for r in rows:
        seat = r["players"].index(hero)
        assert r["players"].count(hero) == 1
        assert (0 <= r["winner"] < n) == (r["reason"] == "finish")
        seats[r["pattern"], seat] += 1
        won = r["winner"] == seat
        if r["winner"] >= 0:
            wins[r["players"][r["winner"]]] += 1
            firsts[seat] += int(won)
            if not won:
                rivals[r["winner"]] += 1
        for turn in r["stats"]:
            stats[r["players"][turn[0]]].append(turn)
        families[canonical(r["pattern"])].append(
            int(won) - (not won and r["winner"] >= 0) / (n - 1)
        )
    hard, others = wins[hero], sum(wins.values()) - wins[hero]
    games = len(rows)
    baseline = others / (games * (n - 1))
    out = {
        "size": n,
        "games": games,
        "families": len(families),
        "firsts": hard,
        "opponentFirsts": others,
        "bySeat": firsts,
        "opponentBySeat": rivals,
        "rate": hard / games,
        "perOpponent": baseline,
        "gap": hard / games - baseline,
        "endings": dict(reasons),
        "plies": mean(len(r["indices"]) for r in rows),
        "turns": {},
    }
    if complete:
        for p in {r["pattern"] for r in rows}:
            assert [seats[p, i] for i in range(n)] == [1] * n
        assert (
            len(set(map(len, families.values()))) == 1
        ), "Incomplete color or seat block"
        out["browserMix"] = browser_mix(families, trials)
        rng = random.Random(7101)
        gaps = [mean(families[p]) for p in sorted(families)]

        def draw():
            return sum(rng.choices(gaps, k=len(gaps))) / len(gaps)

        samples = [draw() for _ in range(trials)]
        out.update(
            gap95=[percentile(samples, p) for p in (0.025, 0.975)],
            familyEdge=[
                sum(v > 1e-9 for v in gaps),
                sum(v < -1e-9 for v in gaps),
            ],
        )
    for profile, turns in stats.items():
        work = [z for z in turns if z[2]]
        ms = [z[1] for z in turns]
        out["turns"][profile] = {
            "count": len(turns),
            "mean": mean(ms),
            "median": median(ms),
            "p95": percentile(ms, 0.95),
            "p99": percentile(ms, 0.99),
            "max": max(ms),
            "active": len(work),
            "meanNodes": mean(z[2] for z in work) if work else 0,
            "depth": median(z[3] for z in work) if work else 0,
            "width": median(z[4] for z in work) if work else 0,
            "graph": sum(z[6] for z in turns),
            "policy": sum(z[7] for z in turns),
            "covers": sum(z[8] for z in turns),
        }
    return out


def read_matches(path):
    """
    Check each row against its plan, including compressed archives.
    """
    stem = path.with_suffix("") if path.suffix == ".gz" else path
    planned = [
        json.loads(s)
        for s in stem.with_suffix(".plan").read_text().splitlines()
    ]
    by_id = {row["id"]: row for row in planned}
    if not by_id or len(by_id) != len(planned):
        raise ValueError("Missing or duplicate scheduled games")
    groups = defaultdict(list)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            expected = by_id.pop(row["id"], None)
            if not expected or any(row[k] != v for k, v in expected.items()):
                raise ValueError(f"Unexpected or duplicate game {row['id']}")
            if len(row["stats"]) != len(row["indices"]):
                raise ValueError(f"Incomplete turn statistics for {row['id']}")
            groups[row["size"]].append(row)
    return (
        groups,
        len(planned),
        len(by_id),
        json.loads(stem.with_suffix(".meta.json").read_text()),
    )


def paired(rows, previous, hero, trials):
    """
    Change in first-place rate for the same challenger seats and the same
    budget.
    """

    def key(row):
        return (
            row["size"],
            row["pattern"],
            row["seed"],
            tuple(row["players"]),
            row["cap"],
            row["jitter"],
            row.get("work"),
            row.get("timeMs"),
        )

    old = {key(row): row for row in previous}
    if (
        len(old) != len(previous)
        or len(old) != len(rows)
        or set(old) != set(map(key, rows))
    ):
        raise ValueError(
            "Reference needs identical patterns, seats, seeds and budgets"
        )
    by_family = defaultdict(list)
    changes = Counter()
    for row in rows:
        seat = row["players"].index(hero)
        diff = int(row["winner"] == seat) - int(
            old[key(row)]["winner"] == seat
        )
        changes[diff] += 1
        by_family[canonical(row["pattern"])].append(diff)
    if len(set(map(len, by_family.values()))) != 1:
        raise ValueError("Unbalanced paired reference")
    deltas = [mean(by_family[p]) for p in sorted(by_family)]
    rng = random.Random(7133)
    draws = [mean(rng.choices(deltas, k=len(deltas))) for _ in range(trials)]
    return {
        "newFirsts": changes[1],
        "lostFirsts": changes[-1],
        "unchanged": changes[0],
        "change": mean(deltas),
        "change95": [percentile(draws, q) for q in (0.025, 0.975)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--hero", default="hard")
    parser.add_argument("--trials", type=int, default=10000)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        help="Compare firsts with an earlier matched run",
    )
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("Use at least one bootstrap resample")
    groups, total, missing, provenance = read_matches(args.file)
    print(
        f"{total-missing}/{total} games",
        "(incomplete, no intervals)" if missing else "",
    )
    report = {
        "file": args.file.name,
        "completed": not missing,
        "hero": args.hero,
        "planned": total,
        "bootstrap": args.trials,
        "provenance": provenance,
        "results": [],
    }
    if args.reference:
        old, _, absent, ref = read_matches(args.reference)
        if missing or absent:
            parser.error("Both runs must be complete to compare them")
        report["reference"] = {"name": args.reference.name, "provenance": ref}
    for n, rows in sorted(groups.items()):
        result = describe(rows, args.hero, not missing, args.trials)
        report["results"].append(result)
        ci = " ".join(f"{v:+.1%}" for v in result.get("gap95", []))
        print(
            f"{n}P  {result['firsts']}/{result['games']} "
            f"({result['rate']:.1%}) vs "
            f"{result['perOpponent']:.1%} per rival. "
            f"Gap {result['gap']:+.1%}  {ci}  "
            f"seats {result['bySeat']}  {result['endings']}"
        )
        mix = result.get("browserMix")
        if mix:
            print(
                f"    Browser draw mix: {mix['rate']:.1%} vs "
                f"{mix['perOpponent']:.1%} per rival. Gap {mix['gap']:+.1%}"
            )
        if args.reference:
            d = result["paired"] = paired(rows, old[n], args.hero, args.trials)
            print(
                f"    Against reference: {d['newFirsts']} new firsts, "
                f"{d['lostFirsts']} lost. Change {d['change']:+.1%}  "
                f"{d['change95'][0]:+.1%} {d['change95'][1]:+.1%}"
            )
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
