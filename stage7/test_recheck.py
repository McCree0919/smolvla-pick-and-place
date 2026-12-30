"""Synthetic-only Stage 7 portable checks. No local scores, weights or traces."""
import csv
import gzip
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from stage7 import recheck as rc


SPEC = Path(__file__).with_name("protocol.json").read_bytes()
DESIGN = rc._decode(SPEC)
ARMS = ("fixed", "direct", "script", "prior", "grasp", "transport", "shuffle", "full")
KEYS = tuple(rc._keys(DESIGN))
DUMMY = rc._sha(b"fixture")


def synthetic(root):
    # All assets below are temporary fixtures. The only project file read is the protocol.
    stage = root / "stage7"
    stage.mkdir()
    for name in rc.SOURCES:
        if name != rc.LOCK:
            (root / name).write_bytes(SPEC if name == rc.SPEC else name.encode())
    files = {name: rc._file_hash(root / name) for name in rc.SOURCES if name != rc.LOCK}
    model = io.BytesIO()
    np.savez(model, example=np.zeros(3, np.float32))
    dev = [[t, i] for t in range(10) for i in range(40)]
    fit = dict(model_sha256=rc._sha(model.getvalue()), sources={}, collector={}, skips=[],
               files={f"t{t}_i{i}.json": DUMMY for t, i in dev},
               train_rows=[r for r in dev if r[1]<32], validation_rows=[r for r in dev if r[1]>=32])
    samples = [dict(panel=p, task=t, init=i, initial_hash=rc._sha(f"{t}/{i}".encode()))
               for p, t, i, s in KEYS if s == 42]
    initial = dict(samples=samples, samples_sha256=rc._sha(rc._encode(samples)), resets_per_sample=2,
                   sources={}, bank_sha256=DUMMY)
    payload = {"initial.json": rc._encode(initial), "fit.json": rc._encode(fit), "model.npz": model.getvalue()}
    files.update({"runs/stage7/"+name: rc._sha(blob) for name, blob in payload.items()})
    files["runs/stage7/rep1/manifest.json"] = DUMMY
    candidate = dict(arms=dict.fromkeys(ARMS, "synthetic"), files=files, protocol_sha256=rc._sha(SPEC))
    lock = rc._encode(candidate)
    (root / rc.LOCK).write_bytes(lock)
    setup = dict(arms=list(ARMS), lock=rc._sha(lock))
    hashes = {rc._key(k): rc._sha(rc._key(k).encode()) for k in KEYS}
    proof = dict(ok=True, lock=setup["lock"], case_sha256=hashes, cases=len(KEYS),
                 scored=len(KEYS)*len(ARMS), physical=len(KEYS), reuse=len(KEYS)*(len(ARMS)-1),
                 steps=len(KEYS)*100, unique_queries=100)
    rows = [dict(panel=p, task=t, init=i, seed=s, arm=a, success=True)
            for p, t, i, s in KEYS for a in ARMS]
    result = rc.analyze(rows, ARMS, DESIGN)
    payload.update({"setup.json": rc._encode(setup), "audit.json": rc._encode(proof),
                    "rows.json.gz": gzip.compress(rc._encode(rows), mtime=0),
                    "results.json": rc._encode(result), "summary.csv": rc.summary_csv(result)})
    return payload, candidate, setup, proof


class Recheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.payload, cls.candidate, cls.setup, cls.proof = synthetic(cls.root)

    def test_portable_recompute_and_no_overwrite(self):
        folder = self.root / "stage7/evidence"
        folder.mkdir()
        self.addCleanup(folder.rmdir)
        _, _, sources = rc._inputs(self.root)
        docs = dict(self.payload)
        docs["manifest.json"] = rc._encode(rc._manifest(docs, sources))
        for name, data in docs.items():
            path = folder / name
            path.write_bytes(data)
            self.addCleanup(path.unlink)
        result = rc.check(self.root)
        self.assertEqual(result["n_scored"], 28160)
        self.assertFalse(result["passed"])  # Full and control tie in this fixture.
        with self.assertRaises(FileExistsError):
            rc.export(self.root)
        (folder / "results.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            rc.check(self.root)

    def test_proof_required(self):
        for updates in [dict(ok=False), dict(ok=1), dict(cases=3519), dict(physical=0),
                        dict(steps=0), dict(scored=28159), dict(case_sha256={}), dict(lock=DUMMY)]:
            with self.subTest(mutation=updates), self.assertRaises(ValueError):
                rc._proof(DESIGN, self.candidate, self.setup["lock"], self.setup, dict(self.proof, **updates))
        with self.assertRaises(ValueError):
            rc._proof(DESIGN, self.candidate, self.setup["lock"],
                      dict(self.setup, arms=list(ARMS[:-1])), self.proof)

    def test_changed_scores_are_detected_even_without_manifest(self):
        rows = rc._decode(gzip.decompress(self.payload["rows.json.gz"]))
        rows[0]["success"] = False
        for name, tampered in [("model.npz", b"broken"), ("fit.json", b"{}"), ("initial.json", b"{}"),
                               ("rows.json.gz", gzip.compress(rc._encode(rows), mtime=0)),
                               ("results.json", b"{}"), ("summary.csv", b"changed")]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                rc._validate(self.root, {**self.payload, name: tampered})

    def test_starts_match_both_conditions(self):
        doc = rc._decode(self.payload["initial.json"])
        next(row for row in doc["samples"] if row["panel"] == "delay")["initial_hash"] = DUMMY
        doc["samples_sha256"] = rc._sha(rc._encode(doc["samples"]))
        with self.assertRaisesRegex(ValueError, "close conditions"):
            rc._starts(DESIGN, doc, self.candidate["files"])

    def test_crosscheck_physical_record_and_donor(self):
        key = ("delay", 0, 0, 42)
        trace = self.root / "synthetic.npz"
        trace.write_bytes(b"no real trajectories")
        self.addCleanup(trace.unlink)
        records = {arm: dict(owner="fixed", arm=arm, initial_hash=DUMMY, queries=1,
                             success=True, steps=17) for arm in ARMS}
        rec = dict(panel="delay", task=0, init=0, seed=42, delay=14, lock=DUMMY, arms=records,
                   trace_sha256=rc._file_hash(trace), initial_hash=DUMMY)
        blob = rc._encode(rec)

        def case(value, digest=None):
            return rc._case(value, key, DUMMY, DUMMY, ARMS, digest or rc._sha(value), trace)

        rows, n, steps = case(blob)
        self.assertEqual((len(rows), n, steps), (8, 1, 17))
        self.assertTrue(all(row["success"] for row in rows))
        with self.assertRaisesRegex(ValueError, "marker"):
            case(blob, DUMMY)
        with self.assertRaisesRegex(ValueError, "identity"):
            case(rc._encode(dict(rec, seed=137)))
        records["full"]["success"] = False
        with self.assertRaisesRegex(ValueError, "Reused"):
            case(rc._encode(rec))
        trace.write_bytes(b"modified trace")
        with self.assertRaisesRegex(ValueError, "trajectory"):
            case(blob)

    def test_single_case_reconciliation_rejects_wrong_rows_or_orphans(self):
        # Small direct exercise of the local ledger walker. Production callers
        # accept only the full frozen protocol and completed audit.
        design = dict(paired=dict(tasks=[0], seeds=[42]),
                      confirmation=dict(primary=["clean"], secondary=[], rows_inclusive={"clean":[0,0]}))
        starts = {("clean", 0, 0): DUMMY}
        arms = ("fixed", "full")
        records = {a: dict(arm=a, initial_hash=DUMMY, success=False, steps=280, queries=10,
                           owner=a) for a in arms}
        with TemporaryDirectory() as td:
            folder = Path(td)
            marker = folder / "clean/cases/t0_i0_s42.json"
            trace = folder / "clean/traces/t0_i0_s42.npz"
            for path in (marker, trace):
                path.parent.mkdir(parents=True)
            trace.write_bytes(b"synthetic")
            meta = dict(panel="clean", task=0, init=0, seed=42)
            marker.write_bytes(rc._encode(dict(**meta, delay=0, lock=DUMMY, arms=records,
                                               initial_hash=DUMMY, trace_sha256=rc._file_hash(trace))))
            proof = dict(lock=DUMMY, physical=2, steps=560,
                         case_sha256={"clean/0/0/42": rc._file_hash(marker)})
            rows = [dict(**meta, arm=a, success=False) for a in arms]
            rc._reconcile(folder, design, starts, proof, arms, rows)
            with self.assertRaisesRegex(ValueError, "Changed scores"):
                rc._reconcile(folder, design, starts, proof, arms, rows[::-1])
            (trace.parent / "orphan.npz").write_bytes(b"orphan")
            with self.assertRaisesRegex(ValueError, "Orphan"):
                rc._reconcile(folder, design, starts, proof, arms, rows)

    def test_csv_separates_meshes_and_confirmatory_comparisons(self):
        rows = list(csv.DictReader(io.StringIO(self.payload["summary.csv"].decode())))
        self.assertEqual(len(rows), 6*len(ARMS))
        self.assertEqual({(r["panel"], r["contrast"]) for r in rows if r["confirmatory"] == "1"},
                         {("primary", "full_minus_fixed"), ("primary", "full_minus_direct")})
        for row in rows:
            if row["panel"] == "object":
                self.assertEqual(len(rc._decode(row["mesh_net"])), 5)
                self.assertFalse(any(row[k] for k in ("lower95_pp", "upper95_pp", "p_greater", "p_task")))

    def test_reject_invalid_json(self):
        for value in [b'{"ok":true,"ok":false}', b'{"n":NaN}', b'{"n":Infinity}']:
            with self.assertRaises(ValueError):
                rc._decode(value)


if __name__ == "__main__":
    unittest.main()
