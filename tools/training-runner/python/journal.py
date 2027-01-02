"""
Assemble an offline Markdown training journal from completed cycles and
verified artifacts.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read(path):
    """
    Decode a UTF-8 JSON artifact.
    Args:
        path: Input path.
    Returns:
        Parsed JSON content.
    """
    return json.loads(path.read_text(encoding="utf8"))


def fingerprint(path):
    """
    Identify the exact model file used by a run.
    Args:
        path: File to fingerprint.
    Returns:
        Hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percent(x):
    """
    Format a fractional metric for a report.
    Args:
        x: Fraction or None.
    Returns:
        One-decimal percentage or a dash when missing.
    """
    return "—" if x is None else f"{x:.1%}"


def count(n, noun, plural=None):
    """
    Choose the grammatical number for a reported count.
    Args:
        n: Count to display.
        noun: Singular noun.
        plural: Optional irregular plural.
    Returns:
        Grouped count followed by the selected noun.
    """
    return f"{n:,} {noun if n == 1 else plural or noun + 's'}"


def comparison_lines(report):
    """
    Render a completed evaluation's recorded results.
    Args:
        report: Parsed comparison report.
    Returns:
        Markdown lines describing the comparison.
    Raises:
        ValueError: The comparison is incomplete.
    """
    if not report["completed"]:
        raise ValueError("Comparison is incomplete")
    lines = [
        "### Development matches against Medium",
        "",
        (
            "| Seats | Games | Candidate firsts | Medium firsts, all | "
            "Draws / voids / caps | Candidate vs one Medium | "
            "Change vs parent |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["results"]:
        e = r["endings"]
        other = " / ".join(
            str(e.get(k, 0)) for k in ("forced_draw", "repetition", "cap")
        )
        diff = r.get("paired")
        change = f"{100*diff['change']:+.1f} points" if diff else "—"
        lines.append(
            f"| {r['size']} | {r['games']} | {r['firsts']} | "
            f"{r['opponentFirsts']} | {other} | "
            f"{percent(r['rate'])} vs {percent(r['perOpponent'])} | {change} |"
        )
    lines += [
        "",
        (
            "First-place rates include games with no first. The Medium rate is"
            " per opponent seat. A change compares first-place rates on the "
            "same starts. A dash means no separate paired comparison. See "
            "`comparison.json` for the full report."
        ),
    ]
    return lines


def describe(out):
    """
    Verify the parent, selected epoch and any comparison before
    summarizing a cycle.
    Args:
        out: Training cycle output directory.
    Returns:
        Markdown narrative for one completed round.
    Raises:
        ValueError: Required training history is absent or inconsistent
        with the models.
    """
    config = read(out / "cycle.json")
    a = config["args"]
    train = read(out / "fresh.json")
    valid = read(out / "validation-features.json")
    selected = read(out / "candidate/best.json")
    settings = read(out / "candidate/settings.json")["args"]
    parent, candidate = out / "parent.json", out / "candidate/model.json"
    if fingerprint(parent) != config["parent"]:
        raise ValueError("Parent checkpoint changed")
    with (out / "candidate/history.jsonl").open() as f:
        epochs = [json.loads(line) for line in f]
    if (
        epochs[0]["epoch"] != 0
        or epochs[-1]["epoch"] != a["epochs"]
        or selected not in epochs
    ):
        raise ValueError("Missing training history or selected epoch")
    with (out / "selfplay.jsonl").open() as f:
        results = Counter(json.loads(line)["reason"] for line in f)
    if sum(results.values()) != a["families"] * a["rounds"] * 3:
        raise ValueError("Expected complete training schedule")
    replay = read(out / "replay.json")["rows"] if a["replay"] else 0
    mode = (
        "pure self-play"
        if not a.get("opponent")
        else (
            "one learner against Medium"
            if a["opponent"] == "medium"
            else "one learner against a saved checkpoint"
        )
    )
    # Do not put local absolute paths or the names of imported games in a
    # shareable report.
    name = out.name.replace("`", "").replace("\n", " ").replace("\r", " ")
    status = (
        f"Epoch {selected['epoch']} gave the best development score."
        if selected["epoch"]
        else "The parent retained the best development score."
    )
    lines = [
        f"## Round `{name}`",
        "",
        f"{status} The installed browser model is unchanged.",
        "",
        (
            f"- Used {mode} over "
            f"{count(a['families'], 'training family', 'training families')} "
            f"beginning at offset {a['start']}. Seed {a['seed']}. "
            f"Each turn allowed {a['nodes']} duel nodes or "
            f"{a['sims']} multiplayer iterations."
        ),
        (
            f"- Generated {sum(results.values())} games with "
            f"{count(results['finish'], 'first place')}, "
            f"{count(results['forced_draw'], 'draw')}, "
            f"{count(results['repetition'], 'void')} and "
            f"{count(results['cap'], 'cap')}."
        ),
        (
            f"- Kept {count(train['rows'], 'fresh position')} and "
            f"{count(replay, 'replay position')}. Validation used "
            f"{count(valid['rows'], 'position')} from the development split."
        ),
        (
            f"- The initial learning rate was {settings['lr']}. "
            f"The policy loss weight was {settings['policy_weight']}, "
            f"the advantage coefficient {settings['advantage']} and "
            f"the per-round TD continuation weight "
            f"{settings['lambda_round']} ."
        ),
        "",
        "### Epoch selection",
        "",
        "| Epoch | Score | Outcome loss | Move loss | Move agreement |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in epochs:
        m = t["metrics"]["all"]
        label = ("Parent" if t["epoch"] == 0 else str(t["epoch"])) + (
            " ✓" if t == selected else ""
        )
        policy = "—" if m["policy"] is None else f"{m['policy']:.5f}"
        lines.append(
            f"| {label} | {t['score']:.5f} | {m['value']:.5f} | {policy} | "
            f"{percent(m['agreement'])} |"
        )
    lines += [
        "",
        (
            "Lower selection scores are better. The score weights each "
            "represented table size equally."
        ),
        (
            "The losses and agreement pool positions. Prediction improvement "
            "alone does not establish a stronger player."
        ),
    ]
    if a["compare"]:
        report = read(out / "comparison.json")
        expected = report["provenance"]["profiles"]["hard"]["sha256"]
        reused = (
            expected == config["parent"]
            and not a["dev"]
            and "reference" not in report
        )
        if expected != fingerprint(candidate):

            def inference(path):
                """
                Ignore model labels when comparing inference contents.
                Args:
                    path: Model JSON file.
                Returns:
                    Parameters used for inference.
                """
                data = read(path)
                data.pop("name", None)
                return data

            if not reused or inference(parent) != inference(candidate):
                raise ValueError("Comparison belongs to another model")
        lines += ["", *comparison_lines(report)]
        if reused:
            lines += [
                "",
                (
                    "Weights were unchanged. The comparison reused "
                    "the parent's games."
                ),
            ]
    else:
        lines += ["", "This round did not request comparison games."]
    if (out / "parity.json").is_file():
        result = read(out / "parity.json")
        lines += [
            "",
            (
                f"The numerical check covered {result['positions']} boards and"
                f" {result['actions']:,} actions. Maximum errors were"
                f" {result['maxValueError']:.3g} for seats and"
                f" {result['maxPolicyError']:.3g} for moves."
            ),
        ]
    lines += [
        "",
        "### Checkpoint hashes",
        "",
        (
            "The file hash includes the exported name. Identical weights can "
            "have different file hashes."
        ),
        "",
        f"- Parent `{config['parent']}`",
        f"- Selected `{fingerprint(candidate)}`",
    ]
    return "\n".join(lines)


def journal(rounds):
    """
    Combine round descriptions in the given order.
    Args:
        rounds: Completed cycle directories.
    Returns:
        Markdown document including its title.
    """
    return (
        "# Finity training record\n\n"
        + "\n\n".join(map(describe, rounds))
        + "\n"
    )


def save_round(out):
    """
    Write round.md if absent and preserve an existing report.
    Args:
        out: Completed cycle directory.
    Returns:
        None.
    """
    path = out / "round.md"
    data = journal([out])
    if path.exists():
        if path.read_text(encoding="utf8") != data:
            print(
                "Kept existing notes in",
                path,
                "Use journal.py for the current report.",
            )
        return
    with path.open("x", encoding="utf8") as f:
        f.write(data)
    print("Saved", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "rounds",
        nargs="+",
        type=Path,
        help="Completed cycle directories in the order you want to read",
    )
    print(journal(p.parse_args().rounds), end="")
