"""
Small offline tests. No games or downloads are started by this file.
"""

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from cycle import checked_stage, comparison
from journal import comparison_lines, fingerprint, journal, save_round
from matches import SPLIT, flip, schedule
from network import WIDTH, Batch, StationNet
from report import browser_mix, canonical, paired
from train import batch_stream, objective, reinforce


def fake_episode():
    x = np.zeros((4, WIDTH), np.float32)
    # Columns are size, actor, first place, distance, target type,
    # target, count, game ID, ply.
    x[:, :9] = [
        [2, 0, 0, 4, 1, 0, 2, 7, 0],
        [
            2,
            0,
            0,
            2,
            2,
            0,
            2,
            7,
            2,
        ],  # perturbed opening, policy credit must stay at one
        [2, 1, 0, 1, 1, 0, 2, 7, 3],
        [3, 1, -1, 1, 0, 0, 2, 8, 0],  # different game, drawn, no imitation
    ]
    return x


class Learning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(123)

    def test_no_split_leak(self):
        physical = [
            "".join(p)
            for p in itertools.product("bw", repeat=8)
            if 2 <= p.count("b") <= 6
        ]
        families = [
            p
            for group in ("train", "dev", "test")
            for p in SPLIT[group]
        ]
        self.assertEqual(len(families), 119)
        self.assertEqual(set(families), set(map(canonical, physical)))
        self.assertTrue(all(canonical(flip(p)) == p for p in families))

    def test_browser_draw_weights_and_rotations(self):
        groups = {}
        for p in SPLIT["dev"]:
            k = min(p.count("b"), p.count("w"))
            groups[p] = {
                2: [1.0, 1.0, 1.0],
                3: [-0.5, -0.5, -0.5],
                4: [1.0, 0.0, -0.5],
            }[k]
        mix = browser_mix(groups, 10)
        self.assertAlmostEqual(mix["strata"][2]["probability"], 30 / 495)
        self.assertAlmostEqual(mix["strata"][3]["probability"], 240 / 495)
        self.assertAlmostEqual(mix["strata"][4]["probability"], 225 / 495)
        self.assertAlmostEqual(mix["rate"], (30 + 225 / 3) / 495)
        self.assertAlmostEqual(mix["perOpponent"], (120 + 225 / 6) / 495)
        self.assertAlmostEqual(mix["gap"], mix["rate"] - mix["perOpponent"])
        for end in mix["gap95"]:
            self.assertAlmostEqual(end, mix["gap"])
        self.assertIsNone(browser_mix({"bbbbwwww": [0.0, 1.0]}, 10))

    def test_compare_reuses_identical_policy_only_with_matching_games(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            parent, candidate = d / "parent.json", d / "model.json"
            baseline, new = d / "validation.jsonl", d / "comparison.jsonl"
            data = {"name": "old", "version": 1, "weights": {"x": [0.1, 0.5]}}
            parent.write_text(json.dumps(data))
            candidate.write_text(json.dumps(dict(data, name="copy-e0")))
            calls = []

            def play(*args):
                calls.append(args)
                return new

            self.assertEqual(
                comparison(parent, candidate, baseline, play), (baseline, None)
            )
            self.assertEqual(calls, [])
            self.assertEqual(
                comparison(parent, candidate, None, play), (new, None)
            )
            candidate.write_text(
                json.dumps(dict(data, weights={"x": [0.1, 0.55]}))
            )
            self.assertEqual(
                comparison(parent, candidate, baseline, play), (new, baseline)
            )
            self.assertEqual(calls, [("comparison", "dev", candidate)] * 2)

    def test_paired_firsts_respect_seats_and_budgets(self):
        def game(pattern, seat, result):
            return {
                "size": 2,
                "pattern": pattern,
                "players": ["hard", "medium"][:: 1 - 2 * seat],
                "cap": 240,
                "jitter": 0.0,
                "work": 320,
                "seed": 42,
                "winner": result,
            }

        old = [
            game(p, i, -1)
            for p in ("bbwbwbwb", "wwbwbwbw")
            for i in (0, 1)
        ]
        new = [dict(g, winner=1) for g in reversed(old)]
        changes = paired(new, old, "hard", 20)
        self.assertEqual(changes["newFirsts"], 2)
        self.assertEqual(changes["lostFirsts"], 0)
        self.assertEqual(changes["change95"], [0.5, 0.5])
        self.assertEqual(paired(old, new, "hard", 20)["lostFirsts"], 2)
        for missing in [
            old[:-1],
            old[:1] * 4,
            [dict(g, work=800) for g in old],
            [dict(g, seed=11) for g in old],
        ]:
            with self.assertRaises(ValueError):
                paired(new, missing, "hard", 20)

    def test_one_challenger_per_seat(self):
        opts = SimpleNamespace(
            jitter=0,
            profiles="hard,medium",
            count=1,
            rounds=1,
            cap=240,
            nodes=200,
            sims=20,
            ms=None,
            start=0,
            seed=42,
            split="dev",
            name="test",
            both=True,
            solo=False,
            sizes="2,3,4",
        )
        jobs = schedule(opts)
        self.assertEqual(len(jobs), 18)
        self.assertEqual(jobs, schedule(opts))
        for n in [2, 3, 4]:
            subset = [j for j in jobs if j["size"] == n]
            for p in {j["pattern"] for j in subset}:
                hard_seats = (
                    j["players"].index("hard")
                    for j in subset
                    if j["pattern"] == p
                )
                self.assertEqual(sorted(hard_seats), list(range(n)))
        opts.jitter = 0.1
        with self.assertRaises(ValueError):
            schedule(opts)

    def test_one_learner_in_a_mixed_training_game(self):
        opts = SimpleNamespace(
            jitter=0.18,
            profiles="hard,medium",
            count=72,
            rounds=1,
            cap=240,
            nodes=256,
            sims=56,
            ms=None,
            start=0,
            seed=42,
            split="train",
            name="solo",
            both=False,
            solo=True,
            sizes="2,3,4",
        )
        jobs = schedule(opts)
        self.assertEqual(len(jobs), 216)
        for n in (2, 3, 4):
            seats = [row["players"] for row in jobs if row["size"] == n]
            self.assertTrue(
                all(
                    v.count("hard") == 1
                    and v.count("medium") == n - 1
                    for v in seats
                )
            )
            for seat in range(n):
                self.assertEqual(
                    sum(v[seat] == "hard" for v in seats), 72 // n
                )
        opts.profiles = "hard,hard"
        with self.assertRaises(ValueError):
            schedule(opts)

    def test_trajectory_boundaries_and_credit(self):
        model = StationNet()
        data = fake_episode()
        b = Batch(torch.from_numpy(data))
        targets = reinforce(
            model,
            data,
            SimpleNamespace(batch=2, advantage=1.0, lambda_round=1.0),
        )
        torch.testing.assert_close(targets[:, :4], b.returns)
        self.assertGreater(targets[0, 4].item(), 1)
        self.assertEqual(targets[1, 4].item(), 1)
        self.assertLess(targets[2, 4].item(), 1)
        self.assertEqual(targets[3, 4].item(), 1)
        td = reinforce(
            model,
            data,
            SimpleNamespace(batch=1, advantage=0.0, lambda_round=0.25),
        )
        # With identical, zero features the model predicts 1/2 per player.
        torch.testing.assert_close(
            td[:, 0], torch.tensor([0.5625, 0.75, 1.0, 1.0 / 3])
        )
        torch.testing.assert_close(td[:, :4].sum(1), torch.ones(4))
        self.assertTrue((td[:, 3] == 0).all())
        self.assertTrue(torch.isfinite(objective(model, b, 0.32, td)))

    def test_replay_weighting_preserves_target_order(self):
        data = fake_episode()
        data[:, 8] = np.arange(4)
        targets = torch.arange(4)[:, None]
        draws = batch_stream(
            [data[:2], data[2:]], [2, 3], np.random.default_rng(25), 3, targets
        )
        observed = []
        for b, chosen in draws:
            for w, i in zip(b.winner.tolist(), chosen.flatten().tolist()):
                self.assertEqual(w, data[i, 2])
                observed.append(i)
        self.assertEqual(sorted(observed), [0, 0, 1, 1, 2, 2, 2, 3, 3, 3])

    def test_incomplete_stage_is_preserved_and_complete_stage_reused(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            source = out / "input"
            source.write_bytes(b"original")
            target = out / "candidate" / "model"
            target.parent.mkdir()
            target.write_bytes(b"incomplete")

            def build():
                target.parent.mkdir()
                target.write_bytes(b"finished")

            def stage():
                checked_stage(out, "fit", [source], [target], build)

            stage()
            stage()  # mkdir in build would raise on a second execution.
            self.assertEqual(target.read_bytes(), b"finished")
            incomplete = next(out.glob("fit.incomplete-*/candidate/model"))
            self.assertEqual(
                incomplete.read_bytes(),
                b"incomplete",
            )
            source.write_bytes(b"different")
            with self.assertRaises(ValueError):
                stage()
            source.write_bytes(b"original")
            target.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                stage()

    def test_round_report_value_only_development_preserves_notes(
        self,
    ):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "candidate").mkdir()

            def put(name, x):
                (out / name).write_text(json.dumps(x) + "\n")

            put("parent.json", {"name": "parent", "weights": [1]})
            put("candidate/model.json", {"name": "new-name", "weights": [1]})
            args = {
                "epochs": 1,
                "families": 1,
                "rounds": 1,
                "seed": 17,
                "start": 0,
                "nodes": 300,
                "sims": 90,
                "opponent": None,
                "replay": [],
                "dev": None,
                "compare": True,
            }
            digest = fingerprint(out / "parent.json")
            put("cycle.json", {"args": args, "parent": digest})
            for label in ("fresh", "validation-features"):
                put(label + ".json", {"rows": 27})
            put(
                "candidate/settings.json",
                {
                    "args": {
                        "lr": 0.001,
                        "policy_weight": 0.3,
                        "advantage": 1,
                        "lambda_round": 0.9,
                    }
                },
            )
            best = {
                "epoch": 0,
                "score": 0.8,
                "metrics": {
                    "all": {"value": 0.8, "policy": None, "agreement": None}
                },
            }
            put("candidate/best.json", best)
            (out / "candidate/history.jsonl").write_text(
                json.dumps(best)
                + "\n"
                + json.dumps(dict(best, epoch=1, score=0.9))
            )
            (out / "selfplay.jsonl").write_text(
                "".join(
                    json.dumps({"reason": k}) + "\n"
                    for k in ["finish", "forced_draw", "repetition"]
                )
            )
            put(
                "comparison.json",
                {
                    "completed": True,
                    "results": [],
                    "provenance": {"profiles": {"hard": {"sha256": digest}}},
                },
            )
            text = journal([out])
            self.assertIn("1 draw, 1 void and 0 caps", text)
            self.assertIn("— | —", text)
            self.assertIn("reused the parent", text)
            self.assertNotIn(str(out.parent), text)
            save_round(out)
            self.assertEqual(
                (out / "round.md").read_text(encoding="utf8"), text
            )
            (out / "round.md").write_text("Local notes")
            save_round(out)
            self.assertEqual((out / "round.md").read_text(), "Local notes")
            put("candidate/model.json", {"name": "new-name", "weights": [2]})
            with self.assertRaisesRegex(ValueError, "another model"):
                journal([out])

    def test_journal_uses_per_opponent_rates_and_counts_all_non_finishes(self):
        row = {
            "size": 4,
            "games": 60,
            "firsts": 18,
            "opponentFirsts": 36,
            "rate": 0.3,
            "perOpponent": 0.2,
            "endings": {"forced_draw": 5, "cap": 1},
            "paired": {"change": 0.05},
        }
        text = "\n".join(
            comparison_lines({"completed": True, "results": [row]})
        )
        self.assertIn("5 / 0 / 1 | 30.0% vs 20.0% | +5.0 points", text)
        with self.assertRaises(ValueError):
            comparison_lines({"completed": False})

    def test_model_export(self):
        model = StationNet()
        b = Batch(torch.from_numpy(fake_episode()))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "model.json"
            model.save_json(target, "test")
            rebuilt = StationNet.load_json(target)
            for ref, result in zip(model(b), rebuilt(b)):
                torch.testing.assert_close(ref, result, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
