"""Synthetic-only tests. No bank, policy, or simulator reads or launches."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from stage7 import verify_bank as bank


def observation(tag):
    return dict(image=np.full((256, 256, 3), tag, np.uint8),
                image2=np.full((256, 256, 3), tag + 1, np.uint8),
                state=np.full(8, tag + .25, np.float32))


class BankTests(unittest.TestCase):
    def test_protocol(self):
        rows = bank._ranges(bank.read(bank.SPEC))
        self.assertEqual(rows["clean"], range(64))
        self.assertEqual(rows["delay"], rows["clean"])
        self.assertEqual(rows["random"], range(64, 80))
        self.assertEqual(rows["object"], range(80, 96))
        self.assertEqual(rows["platform"], range(96, 112))
        self.assertEqual(sum(map(len, rows.values())), 176)
        for name in ("delay", "object", "random", "platform"):
            bad = bank.read(bank.SPEC)
            bad["confirmation"]["rows_inclusive"][name][0] += 1
            with self.assertRaises(ValueError):
                bank._ranges(bad)

    def test_layout(self):
        x = np.zeros((2, 110), np.float64)
        x[:, 13:59:7] = 1.
        x[1, 52] = .001  # Difference in the seventh pose matters.
        past = x[:1].copy()
        past[0, 52] = .002
        bank._separate(0, x, [past], x.copy())
        same = x[:1].copy()
        same[0, 1] += .05  # Arm perturbation is not a new layout.
        same[0, 13:59:7] *= -1
        same[0, 17] = -0.
        with self.assertRaisesRegex(ValueError, "raw layout"):
            bank._separate(0, x, [past, same], x.copy())
        for collision in (past[0], x[1]):
            actual = x.copy()
            actual[0] = collision
            with self.assertRaisesRegex(ValueError, "adapted layout"):
                bank._separate(0, x, [past], actual)

    def test_hash_and_replay(self):
        from unittest.mock import Mock
        env = Mock()
        env.reset.side_effect = [observation(1), observation(1)]
        rec, = bank._reset_twice(env, "random", 2, [76])
        obs = observation(1)
        digest = hashlib.sha256(obs["image"].tobytes() + obs["image2"].tobytes()
                                + obs["state"].tobytes()).hexdigest()
        self.assertEqual(rec, dict(panel="random", task=2, init=76, initial_hash=digest))
        for field in ("image", "image2", "state"):
            changed = observation(1)
            changed[field].flat[-1] += 1
            env.reset.side_effect = [observation(1), changed]
            with self.assertRaisesRegex(ValueError, "Unstable reset"):
                bank._reset_twice(env, "clean", 4, [12])
        for bad in ({"image": obs["image"][1:]}, {"image2": obs["image2"].astype(np.float32)},
                    {"state": obs["state"].astype(np.float64)}, {"state": np.full(8, np.nan, np.float32)}):
            with self.assertRaises(ValueError):
                bank._observation({**obs, **bad})

    def test_missing_duplicate_and_mismatched_observations(self):
        rows = dict(clean=[0], delay=[0], random=[1])
        data = [dict(panel=p, task=t, init=i, initial_hash=f"{t*2+i:064x}")
                for p in rows for t in (0, 1) for i in rows[p]]
        bank._check_samples(data, rows, (0, 1))
        for invalid in (data[:-1], data[::-1], data + [data[0]]):
            with self.assertRaises(ValueError):
                bank._check_samples(invalid, rows, (0, 1))
        for idx in (1, 2, 4):
            invalid = data.copy()
            invalid[idx] = dict(invalid[idx], initial_hash=data[1 if idx == 2 else 0]["initial_hash"])
            with self.assertRaises(ValueError):
                bank._check_samples(invalid, rows, (0, 1))

    def test_immutable_shards_and_resume(self):
        calls = []

        class Fake:
            def __init__(self, name, panel):
                if (name, panel) != ("rep1", "clean"):
                    raise AssertionError()
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                pass
            def reset(self, init, task):
                calls.append((init, task))
                if len(calls) == 3:
                    raise RuntimeError("simulated interruption")
                return observation(task)

        with TemporaryDirectory() as d, patch.object(bank, "PARTS", Path(d)), \
                patch.object(bank.draw, "TASKS", (0, 1)), patch.object(bank, "Env", Fake), \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                bank._panel("clean", [0], "stamp")
            self.assertEqual(len(list(Path(d).glob("*.json"))), 1)
            complete = bank._panel("clean", [0], "stamp")
            self.assertEqual([r["task"] for r in complete], [0, 1])
            self.assertEqual(calls, [(0, 0)]*2 + [(0, 1)]*3)
            self.assertEqual(bank._panel("clean", [0], "stamp"), complete)
            path = Path(d) / "clean-t0.json"
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                bank._panel("clean", [0], "changed")
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(len(calls), 5)
            broken = bank.read(path)
            broken["samples"][0]["initial_hash"] = "f"*64
            path.write_bytes(bank.draw.encoded(broken))
            with self.assertRaises(ValueError):
                bank._panel("clean", [0], "stamp")

    def test_immutable_proof(self):
        rows = dict(clean=[0], delay=[0], random=[1], object=[2], platform=[3])
        def panel(name, ids, stamp):
            return [dict(panel=name, task=0, init=i, initial_hash=f"{i:064x}") for i in ids]

        source = {"runs/stage7/rep1/manifest.json": "1"*64}
        with TemporaryDirectory() as d, patch.object(bank, "PROOF", Path(d) / "initial.json"), \
                patch.object(bank, "_ranges", return_value=rows), patch.object(bank, "check_layouts"), \
                patch.object(bank, "_sources", side_effect=lambda: source.copy()), \
                patch.object(bank, "_panel", side_effect=panel) as run, \
                patch.object(bank, "_check_samples", side_effect=lambda s, r: check(s, r, (0,))), \
                patch.object(bank, "_custom", return_value={"stub.bddl": "2"*64}), \
                redirect_stdout(io.StringIO()):
            bank.verify(2)
            proof = bank.read(bank.PROOF)
            self.assertEqual(proof["bank_sha256"], "1"*64)
            self.assertEqual(proof["sources"]["stub.bddl"], "2"*64)
            self.assertEqual(len(proof["samples"]), 5)
            bank.verify(1)
            self.assertEqual(run.call_count, 5)
            source["changed"] = "3"*64
            with self.assertRaises(ValueError):
                bank.verify(1)
            self.assertEqual(bank.read(bank.PROOF), proof)


check = bank._check_samples

if __name__ == "__main__":
    unittest.main()
