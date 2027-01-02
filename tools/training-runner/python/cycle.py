"""
Run a bounded offline training cycle and verify intermediate files
before resuming a completed stage.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from journal import save_round
from matches import ROOT, SPLIT

DEPLOYED = ROOT.parents[1] / "packages/agents/src/graph/checkpoint.json"


def run(*args):
    """
    Execute a logged subprocess from the training runner directory.
    Args:
        *args: Program and arguments converted to strings.
    Returns:
        None.
    Raises:
        subprocess.CalledProcessError: The command exits unsuccessfully.
    """
    command = [str(s) for s in args]
    print("Running", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def digest(file):
    """
    Fingerprint a cycle file without loading it all into memory.
    Args:
        file: Path object for the input artifact.
    Returns:
        Hexadecimal SHA-256 digest.
    """
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checked_stage(out, name, inputs, outputs, operation):
    """
    Verify a finished stage or preserve partial outputs before
    running it again.
    Args:
        out: Cycle output directory.
        name: Stage name used for its completion marker.
        inputs: Files whose contents determine the stage.
        outputs: Expected files beneath the cycle directory.
        operation: Callable that produces all expected outputs.
    Returns:
        None.
    Raises:
        ValueError: Recorded input or output digests no longer match.
    """
    marker = out / (name + ".ready.json")
    files = [path.relative_to(out).parts[0] for path in outputs]
    before = [digest(path) for path in inputs]
    if marker.exists():
        recorded = json.loads(marker.read_text())
        if (
            recorded["inputs"] != before
            or any(not f.is_file() for f in outputs)
            or recorded["outputs"] != [digest(path) for path in outputs]
        ):
            raise ValueError(
                f"{name} has changed since completion. "
                "Choose a new cycle directory."
            )
        print("Verified", name, flush=True)
        return
    # A failure in the exporter or optimizer may leave a partial file or
    # directory.
    existing = [
        out / path
        for path in dict.fromkeys(files)
        if (out / path).exists()
    ]
    if existing:
        from tempfile import mkdtemp

        backup = Path(mkdtemp(dir=out, prefix=name + ".incomplete-"))
        print("Keeping incomplete files in", backup, flush=True)
        for path in existing:
            path.rename(backup / path.name)
    operation()
    data = {"inputs": before, "outputs": [digest(path) for path in outputs]}
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(marker)


def comparison(parent, candidate, validation, matches):
    """
    Choose comparable development matches and reuse validation games for
    identical inference parameters.
    Args:
        parent: Parent model file.
        candidate: Proposed model file.
        validation: Parent development games, or None for imported validation.
        matches: Callable that schedules matches for a label, split and model.
    Returns:
        Candidate games path and optional reference path.
    """
    if validation is None:
        # Imported development files can have any mix of policies or budgets.
        return matches("comparison", "dev", candidate), None

    def inference(path):
        """
        Load the parameters used for inference while ignoring the display name.
        Args:
            path: Model JSON path.
        Returns:
            Checkpoint dictionary with its name removed.
        """
        data = json.loads(path.read_text())
        data.pop("name", None)
        return data

    if inference(candidate) == inference(parent):
        print("Unchanged policy. Reusing the parent games in", validation)
        return validation, None
    return matches("comparison", "dev", candidate), validation


def main():
    """
    Coordinate match generation, dataset export, training and optional
    comparison for one cycle.
    Returns:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", required=True, type=Path, help="A new experiment directory"
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted cycle with the same arguments",
    )
    p.add_argument("--parent", type=Path, default=DEPLOYED)
    p.add_argument(
        "--opponent",
        help=(
            "One learning seat against medium or another graph checkpoint path"
        ),
    )
    p.add_argument(
        "--replay",
        type=Path,
        nargs="*",
        default=[],
        help="Earlier training .jsonl[.gz] episodes",
    )
    p.add_argument(
        "--dev",
        type=Path,
        nargs="+",
        help="Use existing dev .jsonl[.gz] episodes instead of playing them",
    )
    p.add_argument(
        "--families", type=int, default=6, help="Up to 72 training families"
    )
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--dev-families", type=int, default=2)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--seed", type=int, default=117)
    p.add_argument("--nodes", type=int, default=256)
    p.add_argument("--sims", type=int, default=56)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument(
        "--compare",
        action="store_true",
        help="Play one candidate against Medium in each seat on dev",
    )
    a = p.parse_args()
    if a.start < 0 or not 1 <= a.families <= len(SPLIT["train"]) - a.start:
        p.error("Choose a nonempty contiguous slice of the training families")
    if not 1 <= a.dev_families <= len(SPLIT["dev"]):
        p.error("Invalid number of development families")
    if min(a.workers, a.rounds, a.nodes, a.sims, a.threads, a.epochs) <= 0:
        p.error("Work limits must be positive")
    out = a.out.resolve()
    source = a.parent.resolve(strict=True)
    replay = [path.resolve(strict=True) for path in a.replay]
    dev = [path.resolve(strict=True) for path in a.dev or []]
    rival = (
        Path(a.opponent).resolve(strict=True)
        if a.opponent and a.opponent != "medium"
        else None
    )
    parent = out / "parent.json"
    scripts = ["matches.py", "network.py", "train.py", "cycle.py"]
    config = {
        "args": {k: v for k, v in vars(a).items() if k != "resume"},
        "parent": digest(source),
        "split": digest(ROOT / "split.json"),
        "scripts": {name: digest(ROOT / "python" / name) for name in scripts},
        "buffers": {str(f): digest(f) for f in replay + dev},
    }
    if rival:
        config["opponent"] = digest(rival)
    manifest = out / "cycle.json"
    encoded = json.dumps(config, default=str, indent=2) + "\n"
    if a.resume:
        same_manifest = manifest.is_file() and json.loads(
            manifest.read_text()
        ) == json.loads(encoded)
        if not same_manifest:
            p.error(
                "Resume requires the same inputs, code and cycle arguments"
            )
        if digest(parent) != config["parent"] or (
            rival and digest(out / "opponent.json") != config["opponent"]
        ):
            p.error(
                "A saved checkpoint has changed. "
                "Choose a new cycle directory."
            )
    else:
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source, parent)
        if rival:
            shutil.copyfile(rival, out / "opponent.json")
        manifest.write_text(encoded)
    print("Planned self-play games", a.families * a.rounds * 3)
    print(
        "Maximum development games",
        (int(not dev) + int(a.compare)) * a.dev_families * 9,
    )

    def matches(label, split, model):
        """
        Schedule or resume one set of games for the cycle.
        Args:
            label: Output stem for the match set.
            split: Pattern partition used for scheduling.
            model: Checkpoint to evaluate or train against.
        Returns:
            Path to the resulting JSONL file.
        """
        train = split == "train"
        path = out / (label + ".jsonl")
        profiles = "hard" if train else "hard,medium"
        args = []
        if train and a.opponent:
            profiles += ",variant" if rival else ",medium"
            args.append("--solo")
            if rival:
                args.extend(["--variant-model", out / "opponent.json"])
        run(
            sys.executable,
            "python/matches.py",
            "--name",
            label,
            "--out",
            path,
            "--split",
            split,
            "--profiles",
            profiles,
            "--hard-model",
            model,
            *args,
            "--start",
            a.start if train else 0,
            "--count",
            a.families if train else a.dev_families,
            "--rounds",
            a.rounds if train else 1,
            "--jitter",
            0.18 if train else 0,
            "--nodes",
            a.nodes,
            "--sims",
            a.sims,
            "--workers",
            a.workers,
            "--seed",
            a.seed if train else 42,
        )
        return path

    def export(label, split, files, stride):
        """
        Prepare a verified binary dataset and manifest for a cycle stage.
        Args:
            label: Stage and output name.
            split: Partition expected in the games.
            files: Match files to encode.
            stride: Spacing between sampled positions.
        Returns:
            Output prefix shared by the binary file and manifest.
        """
        prefix = out / label
        checked_stage(
            out,
            label,
            files,
            [prefix.with_suffix(".bin"), prefix.with_suffix(".json")],
            lambda: run(
                "node",
                "--import",
                "tsx",
                "src/export.ts",
                "--out",
                prefix,
                "--split",
                split,
                "--stride",
                stride,
                *files,
            ),
        )
        return prefix

    train = matches("selfplay", "train", parent)
    fresh = export("fresh", "train", [train], 1)
    baseline = None
    if not dev:
        baseline = matches("validation", "dev", parent)
        dev = [baseline]
    validation = export("validation-features", "dev", dev, 4)
    sources = [fresh]
    copies = [1]
    if replay:
        sources.insert(0, export("replay", "train", replay, 2))
        copies = [1, 2]
    products = [
        "model.json",
        "best.json",
        "history.jsonl",
        "last.json",
        "settings.json",
    ]
    features = [s.with_suffix(".json") for s in sources + [validation]]
    checked_stage(
        out,
        "fit",
        [parent, *features],
        [out / "candidate" / f for f in products],
        lambda: run(
            sys.executable,
            "python/train.py",
            "--init",
            parent,
            "--out",
            out / "candidate",
            "--train",
            *sources,
            "--copies",
            *copies,
            "--dev",
            validation,
            "--lr",
            0.00065,
            "--advantage",
            1.3,
            "--lambda-round",
            0.94,
            "--epochs",
            a.epochs,
            "--seed",
            a.seed,
            "--threads",
            a.threads,
        ),
    )
    candidate = out / "candidate/model.json"
    best = json.loads((out / "candidate/best.json").read_text())
    if not best["epoch"]:
        print(
            "The parent was best on development. The final training epoch "
            "is saved separately as last.json."
        )
    run(
        sys.executable,
        "python/parity.py",
        candidate,
        "--out",
        out / "parity.json",
    )
    if a.compare:
        path, ref = comparison(parent, candidate, baseline, matches)
        args = ["--reference", ref] if ref else []
        run(
            sys.executable,
            "python/report.py",
            path,
            *args,
            "--json",
            out / "comparison.json",
        )
    save_round(out)
    print(
        "Review",
        candidate,
        "before deploying. No browser files have changed.",
    )


if __name__ == "__main__":
    main()
