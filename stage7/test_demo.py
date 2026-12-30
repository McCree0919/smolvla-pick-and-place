"""Synthetic-only movie tests. No model, simulator, trial or score files."""
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from stage7 import demo as d
from stage7.scenes import Actuator


class FakeEnv:
    """Return a deterministic RGB pair and state without any simulator."""
    def __init__(self, corrupt=None):
        self.corrupt = corrupt

    def observation(self):
        n = self.tick
        result = dict(image=np.full((256, 256, 3), n, np.uint8),
                      image2=np.full((256, 256, 3), n+1, np.uint8),
                      state=np.full(8, n, np.float32), task=d.language("delay", 1))
        if n == 2 and self.corrupt in result:
            result[self.corrupt].flat[0] += 1
        return result

    def reset(self, init, task):
        self.tick = 0
        return self.observation()

    def chunk(self, action, images):
        if not images or action.shape != (1, 7) or action[0, 6] != -1.:
            raise AssertionError("Must replay one applied command")
        self.tick += 1
        done = self.tick == 3
        info = dict(step=self.tick, is_success=done)
        reward = float(done and self.corrupt != "reward")
        return [(self.observation(), reward, done, info)]


def trajectory():
    first = FakeEnv().reset(3, 1)
    req = np.zeros((3, 7), np.float32)
    req[:, 6] = 1
    rgb = np.empty((2, 2, 256, 256, 3), np.uint8)
    for j, step in enumerate((0, 2)):
        rgb[j, 0] = step
        rgb[j, 1] = step + 1
    plans = np.zeros((2, 50, 7), np.float32)
    plans[..., 6] = 1.
    data = dict(action=Actuator(14).apply(req, 0), requested=req, plans=plans,
                state=np.repeat(np.arange(4, dtype=np.float32)[:, None], 8, axis=1),
                reward=np.array([0, 0, 1], np.float32), done=np.array([False, False, True]),
                ends=np.array([2, 3], np.int32), queries=np.array([0, 2], np.int32),
                retries=np.empty(0, np.int32), rgb=rgb)
    row = dict(steps=3, success=True, queries=2, initial_hash=d.stamp(first))
    return ("delay", 1, 3, 42, 14), data, row, row["initial_hash"]


def make_case(panel="platform"):
    rec = dict(steps=3, success=True, first_delayed=None, retries=[],
               events=[["align", 1], ["close", 2]])
    return dict(panel=panel, task=8, seed=137, init=99, delay=0,
                arms={name: dict(rec) for name in d.ARMS})


def fake_scores():
    return {name: dict(success=73, n=100) for name in d.ARMS}


def fake_result():
    return dict(passed=False, primary=dict(arms=fake_scores()),
                panels={p: dict(arms=fake_scores()) for p in d.PANELS})


class DemoTests(unittest.TestCase):
    def test_selection_and_coverage(self):
        grid = {(p, 1, 0, 42): dict(full=True, fixed=True, script=True) for p in d.PANELS}
        self.assertEqual(len(d.choose(grid)), 5)
        win = ("clean", 0, 0, 137)
        loss = ("clean", 1, 1, 42)
        grid[win] = dict(full=True, fixed=False, script=False)
        grid[loss] = dict(full=False, fixed=True, script=True)
        picks = d.choose(grid)
        self.assertEqual(picks, d.choose(dict(reversed(list(grid.items())))))
        self.assertEqual(len(picks), 6)
        self.assertIn(win, picks)
        self.assertIn(loss, picks)
        self.assertEqual(set(k[0] for k in picks), set(d.PANELS))
        grid[loss]["fixed"] = False
        self.assertIn(loss, d.choose(grid))
        with self.assertRaises(ValueError):
            d.choose({win: grid[win]})

    def test_incomplete_audit(self):
        with TemporaryDirectory() as folder, patch.object(d, "FOLDER", Path(folder)), \
                patch.object(d, "verify_lock") as lock:
            with self.assertRaisesRegex(ValueError, "Missing final audit"):
                d.audited()
            lock.assert_not_called()

    def test_replay(self):
        key, data, row, digest = trajectory()
        frames = d.replay(FakeEnv(), key, data, row, digest)
        self.assertEqual(frames.shape, (4, 256, 256, 3))
        np.testing.assert_array_equal(frames[:, 0, 0, 0], np.arange(4))
        for fault in ("state", "reward", "image", "image2"):
            with self.assertRaises(ValueError):
                d.replay(FakeEnv(fault), key, data, row, digest)
        with self.assertRaises(ValueError):
            d.replay(FakeEnv(), key, data, row, "wrong")
        with self.assertRaises(ValueError):
            d.replay(FakeEnv(), key, data, dict(row, success=False), digest)

    def test_labels_and_holding(self):
        for p in d.PANELS:
            case = make_case(p)
            for task in range(10):
                d._base(1, 5, dict(case, task=task), fake_scores())
        case["arms"]["fixed"]["steps"] = 1
        pair = [np.full((n, 256, 256, 3), 33, np.uint8) for n in (2, 4)]
        pair[1][2:] = 90
        frames = d.frames(1, 5, case, pair, fake_scores())
        for n, rgb in enumerate(frames):
            img = np.frombuffer(rgb, dtype=np.uint8).reshape(d.SIZE[1], d.SIZE[0], 3)
            self.assertEqual(img[300, 300, 0], 33)
            self.assertEqual(img[300, 900, 0], 90 if n >= 2 else 33)
        self.assertEqual(n+1, 4+d.HOLD)
        self.assertEqual(len(d.scoreboard(fake_result())), 3*d.SIZE[0]*d.SIZE[1])

    def test_synthetic_codec(self):
        with TemporaryDirectory() as folder:
            movie = Path(folder)/"test.mp4"
            case = make_case()
            pair = [np.full((4, 256, 256, 3), shade, np.uint8) for shade in (70, 120)]
            stream = islice(d.frames(2, 5, case, pair, fake_scores()), 4)
            self.assertEqual(d._encode(d._commands(movie), stream), 4)
            self.assertEqual(movie.read_bytes()[4:8], b"ftyp")


if __name__ == "__main__":
    unittest.main()
