"""Synthetic trajectory format and boundary tests. No simulator or policy required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import trajectories as tr


def fixture(t=4, offset=0):
    times = np.arange(t + 1) + offset
    camera = np.broadcast_to(times.astype(np.uint8)[:, None, None, None], (t + 1, 256, 256, 3))
    return dict(
        camera1=camera, camera2=camera + 10,
        state=np.broadcast_to(times.astype(np.float32)[:, None], (t + 1, 8)),
        action=np.broadcast_to(times[:-1].astype(np.float32)[:, None], (t, 7)),
        reward=np.arange(t, dtype=np.float32), done=np.arange(t) == t - 1,
        task=6, init=offset, seed=42, success=True,
        instruction="pick up the butter and place it in the basket", arm="baseline",
    )


class TestTrajectories(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "000.npz"
        np.savez_compressed(self.path, **fixture())

    def test_terminal_transition(self):
        episode = tr.read_episode(self.path)
        sample = tr.window(episode, 1, 3)
        self.assertEqual(sample["task"], 6)
        self.assertEqual((sample["start"], sample["end"]), (1, 4))
        self.assertTrue(sample["success"])
        self.assertEqual(sample["arm"], "baseline")
        np.testing.assert_array_equal(sample["current"]["camera1"], 1)
        np.testing.assert_array_equal(sample["future"]["camera2"], 14)
        np.testing.assert_array_equal(sample["future"]["state"], 4)
        np.testing.assert_array_equal(sample["action"][:, 0], [1, 2, 3])
        np.testing.assert_array_equal(sample["reward"], [1, 2, 3])
        np.testing.assert_array_equal(sample["done"], [False, False, True])
        self.assertFalse(np.shares_memory(episode["camera1"], sample["current"]["camera1"]))

    def test_boundaries(self):
        episode = tr.read_episode(self.path)
        for start, horizon in [(-1, 1), (4, 1), (0, 5), (0, 0), (1.1, 2), (0, -1)]:
            with self.subTest(start=start, horizon=horizon), self.assertRaises(ValueError):
                tr.window(episode, start, horizon)
        with self.assertRaises(ValueError):
            list(tr.sample_windows(self.path, 1, 0))

    def test_sampling_no_cross_episode(self):
        np.savez(self.root / "001.npz", **fixture(3, 50))
        np.savez(self.root / "002.npz", **fixture(1, 90))
        all_windows = list(tr.sample_windows(self.root, 2, None))
        self.assertEqual([x["start"] for x in all_windows], [0, 1, 2, 0, 1])
        self.assertEqual([x["init"] for x in all_windows], [0, 0, 0, 50, 50])
        for sample in all_windows:
            first = sample["init"] + sample["start"]
            np.testing.assert_array_equal(sample["current"]["state"], first)
            np.testing.assert_array_equal(sample["future"]["state"], first + 2)
            np.testing.assert_array_equal(sample["action"][:, -1], [first, first + 1])

        def draw():
            return [(x["init"], x["start"]) for x in tr.sample_windows(self.root, 2, 2, seed=42)]

        picked = draw()
        self.assertEqual(picked, draw())
        self.assertEqual(len(set(picked)), 4)

    def test_cli_counts_and_time_limit(self):
        timeout = fixture(2, 10)
        timeout.update(done=np.zeros(2, bool), success=False)
        np.savez(self.root / "001.npz", **timeout)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            tr.main([str(self.root), "--horizon", "3"])
        self.assertEqual(json.loads(out.getvalue()), dict(
            episodes=2, successes=1, steps=6, horizon=3, windows=2, short_episodes=1,
        ))

    def test_reject_invalid_data(self):
        for key, invalid in (
            ("state", np.zeros((4, 8), np.float32)),
            ("camera1", np.zeros((4, 256, 256, 3), np.uint8)),
            ("action", np.zeros((4, 7), np.float64)),
            ("reward", np.array([0, 0, 1, np.nan], np.float32)),
            ("done", np.array([0, 1, 0, 1], bool)),
            ("success", 1), ("seed", [42]), ("instruction", ""), ("arm", np.array({}, dtype=object)),
        ):
            with self.subTest(key=key):
                np.savez(self.path, **{**fixture(), key: invalid})
                with self.assertRaisesRegex(ValueError, "000.npz"):
                    tr.validate(self.path)
        np.savez(self.path, **fixture(0))
        with self.assertRaisesRegex(ValueError, "action"):
            tr.read_episode(self.path)
        np.savez(self.path, state=[])
        with self.assertRaisesRegex(ValueError, "missing fields"):
            tr.read_episode(self.path)

    def test_invalid_archive_and_empty_folder(self):
        self.path.write_bytes(b"broken")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
            tr.main([str(self.path)])
        self.assertNotEqual(err.exception.code, 0)
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "no .npz"):
            tr.validate(self.root)


if __name__ == "__main__":
    unittest.main()
