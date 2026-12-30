"""Synthetic receipts only. No simulator, policy weights or real trial files."""
from copy import deepcopy
import gzip
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from stage7c import recheck as rc


def array_file(**kw):
    f = io.BytesIO()
    np.savez(f, **kw)
    return f.getvalue()


def synthetic(root):
    """Construct a tiny surrogate network and a complete grid of tied outcomes."""
    def write(name, data):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return rc._sha(data)

    spec = (Path(__file__).parent / "protocol.json").read_bytes()
    files = {rc.SPEC: write(rc.SPEC, spec)}
    for name in ("stage7c/score.py", "stage7c/execute.py", "stage7c/world.py", "stage7c/fit.py",
                 "stage7c/bank.py", "stage6b/paths.py", "stage7/candidate.json", "stage7b/lock.json"):
        files[name] = write(name, name.encode())
    write("stage7c/recheck.py", b"fixture")
    for study in ("stage7", "stage7b"):
        write(study + "/evidence/manifest.json", b"{}")
        old = rc._encode(dict(samples=[dict(initial_hash=rc._sha(study.encode()))]))
        files["runs/" + study + "/initial.json"] = write(study + "/evidence/initial.json", old)
    train = [[t, i] for t in range(10) for i in range(32)]
    cal = [[t, i] for t in range(10) for i in range(32, 40)]
    base = dict(w=np.arange(8, dtype=np.float32))
    sources = {
        "runs/stage7/model.npz": write("stage7/evidence/model.npz", array_file(**base)),
        "runs/stage7/fit.json": write("stage7/evidence/fit.json",
                                     rc._encode(dict(train_rows=train, validation_rows=cal))),
    }
    weights = array_file(**base, weight=np.float64(.2))
    grid = [dict(weight=a, n=80, both=int(a in (0., .2)), carry=10, selected_mm=3.)
            for a in (0., .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)]
    fit = dict(model_sha256=rc._sha(weights), sources=sources, train=train, calibration=cal,
               grid=grid, selected=grid[3])
    keys = list(rc._keys(rc.DESIGN))
    samples = [dict(panel=p, task=t, init=i, initial_hash=rc._sha(f"{t}/{i}".encode()))
               for p, t, i, s in keys if s == 42]
    initial = dict(samples=samples, samples_sha256=rc._sha(rc._encode(samples)),
                   resets_per_sample=2, sources={rc.SPEC: files[rc.SPEC]})
    payload = {"model.npz": weights, "fit.json": rc._encode(fit), "initial.json": rc._encode(initial),
               "pilot.json": rc._encode(dict(engineering=True))}
    files.update({"runs/stage7c/" + k: rc._sha(v) for k, v in payload.items()})
    lock = dict(arms=list(rc.ARMS), cases=4800, scored=38400, study1=files["stage7/candidate.json"],
                study2=files["stage7b/lock.json"], protocol_sha256=files[rc.SPEC], files=files)
    locked = write(rc.LOCK, rc._encode(lock))
    payload["setup.json"] = rc._encode(dict(lock=locked, arms=list(rc.ARMS)))
    marker_hashes = {rc._key(k): rc._sha(rc._key(k).encode()) for k in keys}
    proof = dict(ok=True, lock=locked, case_sha256=marker_hashes, cases=4800, scored=38400,
                 physical=4800, steps=480000, reuse=33600, unique_queries=48000)
    payload["audit.json"] = rc._encode(proof)
    rows = [dict(panel=p, task=t, init=i, seed=s, arm=a, success=True)
            for p, t, i, s in keys for a in rc.ARMS]
    result = rc.analyze(rows)
    payload["rows.json.gz"] = gzip.compress(rc._encode(rows), mtime=0)
    payload["results.json"] = rc._encode(result)
    payload["summary.csv"] = rc.summary_csv(result)
    return payload


class Recheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.payload = synthetic(cls.root)
        with patch.object(rc.second, "check"):
            cls.lock, cls.sources = rc.inputs(cls.root)

    def test_portable_and_linked(self):
        with patch.object(rc.second, "check") as parent:
            dest = self.root / "stage7c/evidence"
            dest.mkdir()
            self.addCleanup(dest.rmdir)
            docs = dict(self.payload, **{"manifest.json": rc._encode(rc._manifest(self.payload, self.sources))})
            for k, data in docs.items():
                path = dest / k
                path.write_bytes(data)
                self.addCleanup(path.unlink)
            result = rc.check(self.root)
            self.assertFalse(result["passed"])
            self.assertEqual(result["n_scored"], 38400)
            parent.assert_called_once_with(self.root)
            with self.assertRaises(FileExistsError):
                rc.export(self.root)
            (dest / "manifest.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                rc.check(self.root)

    def test_proof_and_payload_drift(self):
        proof = rc._decode(self.payload["audit.json"])
        for delta in ({"ok":False}, {"cases":4799}, {"lock":"bad"}, {"case_sha256":{}}):
            with self.assertRaises(ValueError):
                rc._audit({**self.payload, "audit.json":rc._encode({**proof, **delta})},
                          self.lock, self.sources)
        for name in (*rc.FITTED, "results.json", "summary.csv"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                rc._verify(self.root, {**self.payload, name:b"{}"}, self.lock, self.sources)

    def test_changed_outcome(self):
        rows = rc._decode(gzip.decompress(self.payload["rows.json.gz"]))
        rows[0]["success"] = False
        data = gzip.compress(rc._encode(rows), mtime=0)
        with self.assertRaisesRegex(ValueError, "results"):
            rc._verify(self.root, {**self.payload, "rows.json.gz": data}, self.lock, self.sources)

    def test_overlap_and_delay_mismatch(self):
        for pos, digest in ((0, rc._sha(b"stage7b")), (960, rc._sha(b"delay"))):
            doc = rc._decode(self.payload["initial.json"])
            doc["samples"][pos]["initial_hash"] = digest
            doc["samples_sha256"] = rc._sha(rc._encode(doc["samples"]))
            with self.assertRaises(ValueError):
                rc._checked_starts(self.root, self.lock["files"], rc._encode(doc))

    def test_calibration_grid_and_weights(self):
        fit = rc._decode(self.payload["fit.json"])
        for delta in ({"selected": fit["grid"][2]}, {"grid":fit["grid"][1:]}, {"train":[]},
                      {"calibration": fit["calibration"][:-1]}):
            with self.assertRaises(ValueError):
                rc._calibration(self.root, {**fit, **delta}, self.payload["model.npz"])
        for weight, shift in ((.3, 0), (.2, 1)):
            data = array_file(w=np.arange(8, dtype=np.float32)+shift, weight=np.float64(weight))
            with self.assertRaises(ValueError):
                rc._calibration(self.root, {**fit, "model_sha256":rc._sha(data)}, data)

    def test_third_master_and_audited_traces(self):
        def delay(master, t, i):
            rng = np.random.default_rng(np.random.SeedSequence([master, t, i, 717]))
            rng.uniform(0, 2*np.pi)
            rng.uniform()
            return int(rng.integers(0, 19))

        i = next(i for i in range(96, 112) if delay(970723, 3, i) != delay(970721, 3, i))
        key = ("random", 3, i, 137)
        trace = self.root / "test.npz"
        trace.write_bytes(b"synthetic receipt")
        self.addCleanup(trace.unlink)
        start = rc._sha(b"sample")
        arms = {a: dict(owner="fixed", arm=a, initial_hash=start, steps=91, queries=9, success=True)
                for a in rc.ARMS}
        doc = dict(panel="random", task=3, init=i, seed=137, lock="lock", initial_hash=start,
                   delay=delay(970723, 3, i), trace_sha256=rc._file_hash(trace), arms=arms)

        def verify(item):
            blob = rc._encode(item)
            proof = dict(lock="lock", case_sha256={rc._key(key):rc._sha(blob)})
            return rc._case(blob, trace, key, proof, start)

        group, count, length = verify(doc)
        self.assertEqual((len(group), count, length), (8, 1, 91))
        with self.assertRaisesRegex(ValueError, "delay"):
            verify(dict(doc, delay=delay(970721, 3, i)))
        altered = deepcopy(doc)
        altered["arms"]["full"]["success"] = False
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            verify(altered)
        trace.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "trace"):
            verify(doc)


if __name__ == "__main__":
    unittest.main()
