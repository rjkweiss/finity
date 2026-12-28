"""
Tests for imitation_data.py (numpy only).
Run: python tools/rl/python/test_imitation_data.py (or pytest).
"""
import json
import tempfile
from pathlib import Path

import numpy as np
from imitation_data import batches, check, load, split_by_game, write_dataset

OBS_BIN, OBS_GLOB, ACT = 408, 23, 448


def synthetic(path, n=120, games=12, seed=0, **extra):
    rng = np.random.default_rng(seed)
    binary = rng.integers(0, 2, size=(n, OBS_BIN))
    glob = rng.random((n, OBS_GLOB), dtype=np.float32)
    masks = rng.random((n, ACT)) < 0.3
    action = np.array([rng.choice(np.flatnonzero(m)) for m in masks])
    game = np.sort(rng.integers(0, games, size=n))
    game[: games] = np.arange(games)
    game = np.sort(game)
    write_dataset(
        path,
        binary,
        glob,
        masks,
        action,
        rng.choice([-1, 0, 1], size=n),
        np.ones(n),
        game,
        np.arange(n) % 40,
        extra
    )
    return binary, glob, masks, action, game


def test_round_trip_rebuilds_observations_masks_and_actions_exactly():
    with tempfile.TemporaryDirectory() as tmp:
        binary, glob, masks, action, _game = synthetic(tmp)
        d = load(tmp)
        idx = np.array([0, 5, 77, 119])
        assert np.array_equal(
            d.obs(idx),
            np.concatenate(
                [binary[idx].astype(np.float32), glob[idx]],
                axis=1
            ),
        )
        assert np.array_equal(d.masks(idx), masks[idx])
        assert (
            np.array_equal(d.action, action)
            and d.obs_dim == 431
            and d.action_count == 448
        )
        assert check(d)["examples"] == 120


def test_check_catches_an_action_that_is_not_legal():
    with tempfile.TemporaryDirectory() as tmp:
        # rng = np.random.default_rng(1)
        masks = np.zeros((3, ACT), dtype=bool)
        masks[:, 10] = True
        write_dataset(
            tmp,
            np.zeros((3, OBS_BIN)),
            np.zeros((3, OBS_GLOB)),
            masks, [10, 10, 11], [0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 1, 2]
        )
        try:
            check(load(tmp))
        except ValueError as err:
            assert "example 2" in str(err)
            return
        raise AssertionError("an illegal action passed the check")


def test_validation_split_keeps_whole_games_together():
    with tempfile.TemporaryDirectory() as tmp:
        synthetic(tmp, n=400, games=40)
        d = load(tmp)
        train, val = split_by_game(d, 0.25, seed=3)
        assert len(train) + len(val) == len(d) and not set(train) & set(val)
        assert not set(d.game[train]) & set(d.game[val])
        assert len(np.unique(d.game[val])) == 10


def test_batches_visit_every_example_once():
    idx = np.arange(1000)
    seen = np.concatenate(list(batches(idx, 128, np.random.default_rng(0))))
    assert sorted(seen.tolist()) == idx.tolist()


def test_several_datasets_load_as_one_with_distinct_game_ids():
    with tempfile.TemporaryDirectory() as tmp:
        synthetic(Path(tmp) / "a", n=50, games=5, seed=1, teacher="medium")
        synthetic(Path(tmp) / "b", n=30, games=3, seed=2, teacher="medium")
        d = load([Path(tmp) / "a", Path(tmp) / "b"])
        assert (
            len(d) == 80
            and len(np.unique(d.game)) == 8
            and d.metas[0]["teacher"] == "medium"
        )


def test_refuses_a_dataset_from_another_encoding_or_with_wrong_sizes():
    with tempfile.TemporaryDirectory() as tmp:
        synthetic(tmp)
        meta = json.loads((Path(tmp) / "meta.json").read_text())
        (Path(tmp) / "meta.json").write_text(
            json.dumps({**meta, "encodingVersion": 2})
        )
        for bad in ({**meta, "encodingVersion": 2}, {**meta, "examples": 121}):
            (Path(tmp) / "meta.json").write_text(json.dumps(bad))
            try:
                load(tmp)
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    tests = [
        (k, v)
        for k, v in sorted(globals().items())
        if k.startswith("test_")
    ]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")
