"""
Schedule reproducible offline matches and resume only when the plan, models
and source fingerprints match.
Source files, models and settings are fingerprinted before resumption. Choose
a new output filename when any of those inputs change.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT = json.loads((ROOT / "split.json").read_text())


def flip(p):
    """
    Exchange both pattern colors.
    Args:
        p: Pattern of black and white indicators.
    Returns:
        Color-complemented pattern string.
    """
    return "".join("b" if t == "w" else "w" for t in p)


def schedule(a):
    """
    Create seeded training matchups or rotate a challenger through each
    evaluation seat.
    Args:
        a: Parsed schedule and match options.
    Returns:
        Shuffled job specifications with patterns, players and budgets.
    Raises:
        ValueError: Exploration or solo scheduling is requested for an
        unsupported split.
    """
    if a.jitter and a.split != "train":
        raise ValueError("Reserve opening exploration for training.")
    profiles = a.profiles.split(",")
    assert set(profiles) <= {"medium", "hard", "variant"}
    if a.solo and (
        a.split != "train" or len(set(profiles)) != 2 or len(profiles) != 2
    ):
        raise ValueError(
            "--solo needs train and two distinct profiles, "
            "e.g. --profiles hard,medium"
        )
    assert min(a.count, a.rounds, a.cap, a.nodes, a.sims) > 0 and a.start >= 0
    assert a.ms is None or a.ms > 0
    assert 0 <= a.jitter <= 1
    jobs = []
    draw = random.Random(a.seed)
    patterns = SPLIT[a.split][a.start: a.start + a.count]
    assert patterns, "No families at this offset"
    for n in map(int, a.sizes.split(",")):
        assert n in [2, 3, 4]
        for k, pattern in enumerate(patterns):
            orientations = (
                [pattern, flip(pattern)]
                if a.both
                else [pattern if k % 2 == 0 else flip(pattern)]
            )
            for p in orientations:
                if a.solo:
                    # One challenger against n-1 copies of the same opponent.
                    # Balance the starting seat over the full training set
                    # even with a single round.
                    lists = [
                        [
                            (
                                profiles[0]
                                if i == (a.start + k + rep) % n
                                else profiles[1]
                            )
                            for i in range(n)
                        ]
                        for rep in range(a.rounds)
                    ]
                elif a.split == "train":
                    lists = [
                        [
                            profiles[(i + rep + k) % len(profiles)]
                            for i in range(n)
                        ]
                        for rep in range(a.rounds)
                    ]
                else:
                    assert len(profiles) == 2 and profiles[0] != profiles[1]
                    lists = [
                        [
                            profiles[0] if i == j else profiles[1]
                            for i in range(n)
                        ]
                        for j in range(n)
                    ]
                for j, players in enumerate(lists):
                    seed = (
                        draw.getrandbits(32)
                        if a.split == "train"
                        else a.seed
                    )
                    d = {
                        "id": f"{a.name}/{n}/{p}/{j}",
                        "size": n,
                        "pattern": p,
                        "seed": seed,
                        "players": players,
                        "cap": a.cap,
                        "jitter": a.jitter,
                        "source": a.name,
                    }
                    if a.ms:
                        d["timeMs"] = a.ms
                    else:
                        d["work"] = a.nodes if n == 2 else a.sims
                    jobs.append(d)
    draw.shuffle(jobs)
    return jobs


def provenance(a):
    """
    Resolve worker settings and fingerprint relevant source and model files.
    Args:
        a: Parsed player profiles, model paths and overrides.
    Returns:
        Worker environment and metadata for safe resumption.
    """
    root = ROOT.parents[1]
    packages = root / "packages"
    env = os.environ.copy()
    digest = hashlib.sha256()
    folders = [
        packages / "engine/src",
        packages / "agents/src",
        ROOT / "src",
    ]
    for folder in folders:
        for path in sorted(folder.rglob("*.ts")):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    metadata = {"source": digest.hexdigest(), "profiles": {}}
    for name in ("hard", "variant"):
        path = getattr(a, name + "_model")
        model = (
            Path(path).resolve()
            if path
            else packages / "agents/src/graph/checkpoint.json"
        )
        env.pop(name.upper() + "_MODEL", None)
        if path:
            env[name.upper() + "_MODEL"] = str(model)
        config = json.loads(getattr(a, name + "_config"))
        env[name.upper() + "_CONFIG"] = json.dumps(config)
        if name in a.profiles.split(","):
            # Explicit weights isolate a model for training. The default may
            # also consult a responder checkpoint or a specialist action head.
            embedded = (
                {}
                if path
                else {
                    f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in sorted(model.parent.glob("*.json"))
                    if f != model
                }
            )
            metadata["profiles"][name] = {
                "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                "config": config,
                "browser": not bool(path),
                "embedded": embedded,
            }
    return env, metadata


def execute(a, jobs):
    """
    Check or write a plan and run only its missing jobs unless planning alone.
    Args:
        a: Schedule, output and worker options.
        jobs: Ordered game specifications.
    Returns:
        None.
    Raises:
        ValueError: The schedule or provenance differs from existing output or
        no workers are available.
    """
    path = Path(a.out)
    path.parent.mkdir(exist_ok=True, parents=True)
    plan = path.with_suffix(".plan")
    assert plan != path
    env, metadata = provenance(a)
    manifest = path.with_suffix(".meta.json")
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError(
            "Code, model or settings changed. Choose another output filename."
        )
    if path.exists() and not manifest.exists():
        raise ValueError(
            "Cannot resume a run without model and code provenance."
        )
    body = "".join(json.dumps(j, separators=(",", ":")) + "\n" for j in jobs)
    if plan.exists() and plan.read_text() != body:
        raise ValueError(
            f"{plan} belongs to a different schedule. Use a new output path."
        )
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    plan.write_text(body)
    by_id = {j["id"]: j for j in jobs}
    assert len(by_id) == len(jobs)
    if path.exists():
        for line in path.open():
            row = json.loads(line)
            expected = by_id.pop(row["id"])
            assert all(row[k] == v for k, v in expected.items())
    count = len(jobs) - len(by_id)
    print(
        f"{len(jobs)} planned, {count} already complete. "
        f"SHA256 {hashlib.sha256(body.encode()).hexdigest()}",
        flush=True,
    )
    if a.plan_only or not by_id:
        return
    workers = min(a.workers, len(by_id))
    if workers < 1:
        raise ValueError("At least one worker required")
    from queue import Empty, Queue
    from threading import Event, Lock

    tasks, lock, stop = Queue(), Lock(), Event()
    for j in by_id.values():
        tasks.put(j)
    begin = time.monotonic()

    def worker(i):
        """
        Feed queued jobs to one Node runner and synchronize output
        across workers.
        Args:
            i: Worker index used for optional CPU affinity.
        Returns:
            None.
        Raises:
            RuntimeError: The runner stops before reporting a game.
        """
        nonlocal count
        cmd = [
            "node",
            "--max-old-space-size=1800",
            "--import",
            "tsx",
            str(ROOT / "src/runner.ts"),
        ]
        if a.pin:
            cores = sorted(os.sched_getaffinity(0))
            cmd = ["taskset", "-c", str(cores[i % len(cores)])] + cmd
        with subprocess.Popen(
            cmd,
            env=env,
            cwd=ROOT,
            text=True,
            bufsize=1,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as child:
            try:
                while not stop.is_set():
                    try:
                        j = tasks.get_nowait()
                    except Empty:
                        break
                    child.stdin.write(json.dumps(j) + "\n")
                    child.stdin.flush()
                    s = child.stdout.readline()
                    if not s:
                        raise RuntimeError(f"Runner stopped at {j['id']}")
                    r = json.loads(s)
                    assert all(r[k] == v for k, v in j.items())
                    with lock:
                        with path.open("a") as f:
                            f.write(s)
                        count += 1
                        if (
                            count <= workers
                            or count % 10 == 0
                            or count == len(jobs)
                        ):
                            elapsed = time.monotonic() - begin
                            print(
                                f"{count}/{len(jobs)} after {elapsed:.1f}s",
                                flush=True,
                            )
            except BaseException:
                stop.set()
                raise
            finally:
                child.stdin.close()
            if child.wait():
                raise RuntimeError("Worker failed")

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(worker, i) for i in range(workers)]
        try:
            for f in concurrent.futures.as_completed(futures):
                f.result()
        except BaseException:
            stop.set()
            raise
    assert count == len(jobs)


def main():
    """
    Parse schedule options and plan or execute the requested matches.
    Returns:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="selfplay")
    p.add_argument(
        "--split", choices=["train", "dev", "test"], default="train"
    )
    p.add_argument("--sizes", default="2,3,4")
    p.add_argument("--profiles", default="medium")
    p.add_argument(
        "--solo",
        action="store_true",
        help=(
            "During training rotate a single first profile against copies "
            "of the second"
        ),
    )
    for name in ("hard", "variant"):
        p.add_argument(
            "--" + name + "-model",
            help="Path to a JSON checkpoint, defaults to the browser version",
        )
        p.add_argument(
            "--" + name + "-config",
            default="{}",
            help="JSON object of search option overrides",
        )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=119)
    p.add_argument("--both", action="store_true")
    p.add_argument("--nodes", type=int, default=240)
    p.add_argument("--sims", type=int, default=64)
    p.add_argument("--ms", type=int)
    p.add_argument("--cap", type=int, default=240)
    p.add_argument("--jitter", type=float, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--pin", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    execute(a, schedule(a))


if __name__ == "__main__":
    main()
