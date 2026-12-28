"""
Small deterministic checks of the responder fits. Run from the repository root.
"""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from collect_responses import collect
from fit_policy import load
from fit_responses import reserve_histories, targets
from matches import provenance
from network import WIDTH, K
from parity import assemble

SPLIT = json.loads(Path("tools/training-runner/split.json").read_text())
TRAIN = SPLIT["train"][0]


class Records(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "episode.jsonl"
        self.game = {
            "id": "sample",
            "source": "test",
            "pattern": TRAIN,
            "size": 4,
            "policy": [True] * 4,
            "players": ["medium", "hard", "medium", "medium"],
            "winner": 1,
            "hash": "test",
            "indices": [2, 3],
            "reason": "finish",
        }

    def write(self, *rows):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_action_head_only_replaces_policy_parameters_of_its_parent(self):
        directory = Path("packages/agents/src/graph")
        parent = directory / "checkpoint.json"
        head = directory / "opening.json"
        merged = assemble(parent, head)
        changed = json.loads(head.read_text())
        self.assertEqual(merged["name"], changed["name"])
        original = json.loads(parent.read_text())
        self.assertEqual(
            merged["weights"], {**original["weights"], **changed["weights"]}
        )
        # Valid graph bytes with the wrong parent identity must also fail.
        wrong_parent = {**original, "name": "another-parent"}
        self.path.write_text(json.dumps(wrong_parent))
        with self.assertRaisesRegex(ValueError, "different parent"):
            assemble(self.path, head)
        changed["weights"]["value.weight"] = [0]
        self.path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "three action"):
            assemble(parent, self.path)

    def test_manifest_distinguishes_browser_and_explicit_models(self):
        parent = Path("packages/agents/src/graph/checkpoint.json")
        args = SimpleNamespace(
            profiles="hard,variant",
            hard_config="{}",
            variant_config="{}",
            hard_model=None,
            variant_model=parent,
        )
        env, meta = provenance(args)
        base, explicit = (meta["profiles"][k] for k in ["hard", "variant"])
        self.assertEqual(base["sha256"], explicit["sha256"])
        self.assertTrue(base["browser"])
        self.assertFalse(explicit["browser"])
        self.assertEqual(explicit["embedded"], {})
        self.assertNotIn("HARD_MODEL", env)
        self.assertEqual(env["VARIANT_MODEL"], str(parent.resolve()))
        self.assertEqual(
            base["embedded"],
            {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in parent.parent.glob("*.json")
                if path != parent
            },
        )

    def test_cannot_add_an_episode_twice_through_separate_pools(self):
        seen = set()
        reserve_histories([self.game, dict(self.game, indices=[4, 1])], seen)
        with self.assertRaisesRegex(ValueError, "Repeated history"):
            reserve_histories(
                [dict(self.game, id="other", source="replay")],
                seen
            )

    def test_matching_histories_only_count_once(self):
        self.write(self.game, dict(self.game, arm="g1", id="control"))
        rows, counts = collect("train", [self.path], False)
        self.assertEqual((len(rows), counts["duplicates"]), (1, 1))
        self.assertEqual((rows[0]["hero"], rows[0]["id"]), (1, "control"))
        self.write(self.game, dict(self.game, winner=0))
        with self.assertRaises(ValueError):
            collect("train", [self.path], False)

    def test_replay_an_actual_search_win_and_skip_a_perturbed_decision(self):
        # Unscripted four-player training game, higher/bwwbbwwb/3/g1. Change
        # the saved recommendation on the first Purple decision only.
        probe = Path("tools/training-runner/response-probe.json")
        game = json.loads(probe.read_text())
        history = game["indices"]
        game["recommendations"] = history[:]
        game["recommendations"][3] = 0
        game["traces"] = [[3, "old teacher tag"]]
        prefix = self.path.parent / "observed"
        command = [
            "node",
            "--import",
            "tsx",
            "tools/training-runner/src/export-responses.ts",
            "--out",
            str(prefix),
            "--rounds",
            "2",
            "--search",
            "--different",
            "--marked",
            str(self.path),
        ]
        self.write(dict(game, hash="wrong"))
        failed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False
        )
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("wrong", failed.stderr)
        self.assertFalse(prefix.with_suffix(".bin").exists())
        self.write(game)
        subprocess.run(command, check=True, capture_output=True)
        label = json.loads(prefix.with_suffix(".jsonl").read_text())
        self.assertEqual(
            (label["round"], label["p"], label["history"]), (2, 3, history[:7])
        )
        args = SimpleNamespace(
            init=Path("packages/agents/src/graph/checkpoint.json"),
            arms=game["source"],
            rounds=2,
            gain=0,
            limit=56,
        )
        _, rows, meta = load(str(prefix), args)
        self.assertEqual(
            (meta["matches"], len(rows), rows[0]["weight"]), (1, 1, 1)
        )
        self.assertTrue(rows[0]["correct"][rows[0]["label"]])

    def test_color_inverse_and_withheld_families(self):
        flip = str.maketrans("bw", "wb")
        alt = dict(self.game, pattern=TRAIN.translate(flip))
        for pattern in [
            SPLIT["train"][-1],
            SPLIT["dev"][0],
            SPLIT["test"][0].translate(flip),
        ]:
            self.write(alt, dict(self.game, pattern=pattern))
            with self.assertRaises(ValueError):
                collect("train", [self.path], False)
            rows, counts = collect("train", [self.path], True)
            self.assertEqual(
                (rows[0]["pattern"], counts["excluded"]), (alt["pattern"], 1)
            )

    def test_shared_policy_label_and_parent(self):
        prefix = self.path.with_suffix("")
        checkpoint = prefix.with_suffix(".parent")
        checkpoint.write_bytes(b"sample")

        def digest(p):
            return hashlib.sha256(p.read_bytes()).hexdigest()

        labels = [
            {
                "arm": "g1",
                "win": False,
                "script": False,
                "j": 1,
                "reason": "finish",
            }
        ]
        for win in (True, False):
            labels.append(
                {
                    "arm": "trial",
                    "win": win,
                    "script": True,
                    "j": 0,
                    "reason": "finish",
                }
            )
        self.write(
            {
                "labels": labels,
                "round": 1,
                "groups": [17, 29, 17],
                "parent": [1, 2, 3],
                "offset": 0,
                "p": 1,
                "pattern": TRAIN,
            }
        )
        features = prefix.with_suffix(".bin")
        np.zeros((3, 80), np.float32).tofile(features)
        meta = {
            "part": "train",
            "width": 80,
            "choices": 3,
            "decisions": 1,
            "parent": digest(checkpoint),
            "sha256": digest(features),
            "labels": digest(self.path),
        }
        prefix.with_suffix(".json").write_text(json.dumps(meta))
        args = SimpleNamespace(
            init=checkpoint, arms="trial", rounds=9, gain=0.75, limit=56
        )
        _, samples, _ = load(str(prefix), args)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["weight"], 0.5 * 1.75)
        self.assertEqual(samples[0]["correct"].tolist(), [True, False, True])
        labels.append(
            {
                "arm": "g1",
                "win": True,
                "script": False,
                "j": 1,
                "reason": "finish",
            }
        )
        record = json.loads(self.path.read_text())
        self.write(dict(record, labels=labels))
        meta["labels"] = digest(self.path)
        prefix.with_suffix(".json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "Ambiguous G1"):
            load(str(prefix), args)
        args.gain = 0
        _, plain, _ = load(str(prefix), args)
        self.assertEqual(plain[0]["weight"], 0.5)
        checkpoint.write_bytes(b"other")
        with self.assertRaises(AssertionError):
            load(str(prefix), args)


class Scores(unittest.TestCase):
    def test_locked_seat_order_distinct_games_and_teacher_credit(self):
        # Two different outcomes in successor games. Advancing the actor must
        # never flip the winner target or copy rewards across the boundary.
        x = np.zeros((5, WIDTH), np.float32)
        x[:, :9] = [
            [4, 1, 3, 3, 1, 0, 2, 7, 1],
            [4, 2, 3, 2, 1, 0, 2, 7, 2],
            [4, 3, 3, 1, 1, 0, 2, 7, 3],
            [4, 1, 1, 1, 1, 0, 2, 8, 1],
            [4, 3, -1, 1, 1, 0, 2, 9, 3],
        ]
        hero = torch.tensor([1, 1, 1, 1, 3])
        supplied = torch.tensor([True, False, False, True, True])
        info = {"stride": 1}
        data = x, info, hero, supplied, torch.tensor([4, 4, 4, 2, 4])

        def flat(b):
            return torch.zeros(len(b.rows), 4), torch.zeros(len(b.rows), K)

        opts = SimpleNamespace(
            batch=2, decay=1, advantage=2.25, boost=5, positive=1.7, script=1.2
        )
        y = targets(flat, data, opts, True)
        self.assertEqual(y[:4, :4].argmax(-1).tolist(), [3, 3, 3, 1])
        torch.testing.assert_close(y[-1, :4], torch.full((4,), 0.25))
        self.assertEqual(y[[0, 4], 5].tolist(), [0, 0])
        self.assertEqual(info["scriptCredited"], 1)
        self.assertGreater(float(y[3, 5]), 0)
        opts.decay = 0.7
        z = targets(flat, data, opts, True)
        self.assertLess(float(z[0, 3]), float(z[1, 3]))
        torch.testing.assert_close(z[2:, :4], y[2:, :4])
        torch.testing.assert_close(z[:, :4].sum(-1), torch.ones(len(x)))


if __name__ == "__main__":
    unittest.main()
