"""
Tests for summarize_seeds.py (no PyTorch needed).
    Run: python tools/rl/python/test_summarize_seeds.py (or pytest).
"""
import csv
import tempfile
from pathlib import Path

from summarize_seeds import collect, milestone


def rows(scores, opponent="random"):
    return [
        {
            "steps": 51_200 * (i + 1),
            "score": s, "wins": 0
        } for i, s in enumerate(scores)
    ]


def test_first_and_stable_milestones():
    r = rows([0.5, 0.95, 0.80, 0.92, 0.97, 0.99])
    assert milestone(r, 0.90) == (102_400, 204_800)


def test_never_reaching_the_threshold_is_none():
    assert milestone(rows([0.5, 0.5, 0.5]), 0.90) == (None, None)


def test_a_threshold_met_only_at_the_very_end_is_both_first_and_stable():
    assert milestone(rows([0.5, 0.5, 0.93]), 0.90) == (153_600, 153_600)


def write_run(root: Path, name: str, random_scores, easy_scores):
    d = root / name
    d.mkdir(parents=True)
    with open(d / "eval.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "iteration", "env_steps", "opponent",
                "score", "ci95", "wins", "losses", "draws"
            ]
        )
        for i, (rs, es) in enumerate(zip(random_scores, easy_scores)):
            step = 51_200 * (i + 1)
            w.writerow(
                [
                    50 * (i + 1), step, "random", rs,
                    0.05, int(rs > 0.5) * 3, 0, 0
                ]
            )
            w.writerow([50 * (i + 1), step, "easy", es, 0.02, 0, 100, 0])


def test_collect_reads_named_runs_and_ignores_others():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_run(
            root,
            "h1-own-random-1m-s2",
            [0.5, 0.95, 0.96],
            [0.0, 0.01, 0.0]
        )
        write_run(
            root,
            "h1-none-random-1m-s2",
            [0.5, 0.5, 0.5],
            [0.0, 0.0, 0.0],
        )
        write_run(
            root,
            "baseline-easy-s1",
            [0.5, 0.5, 0.5],
            [0.0, 0.0, 0.0]
            )      # not part of the comparison
        found = {(r["condition"], r["seed"]): r for r in collect(root, 0.90)}
        assert set(found) == {("own", 2), ("none", 2)}
        own = found[("own", 2)]
        assert own["first"] == 102_400
        assert own["stable"] == 102_400
        assert found[("none", 2)]["first"] is None
        assert own["easy_wins"] == 0
        assert abs(own["final_random"] - 0.96) < 1e-9


if __name__ == "__main__":
    tests = [
        (k, v)
        for k, v in sorted(globals().items()) if k.startswith("test_")
    ]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")
