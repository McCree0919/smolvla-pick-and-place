"""Portable verification on synthetic logs and disposable fake inputs only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from stage6 import recheck as r
from stage6 import statistics6 as s
from stage6.test_statistics6 import design, fixture


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value) + "\n").encode("utf-8"))


class RecheckTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.run = run = root / "runs/stage6/challenge"
        self.archive = root / "stage6/evidence"
        for name in set(r.SOURCES) | r.REQUIRED:
            path = root / ("stage5/evidence/target.npz" if name == "runs/stage5/target.npz" else name)
            write(path, {"input": name})
        protocol = root / "stage6/protocol.json"
        write(protocol, design())
        for name, rows in fixture().items():
            dest = run / name / "rollouts.jsonl"
            dest.parent.mkdir(parents=True)
            dest.write_bytes("".join(json.dumps(row) + "\n" for row in rows).encode("utf-8"))
        self.report = s.analyze(run, protocol)
        write(run / "results.json", self.report)
        (run / "summary.csv").write_bytes(s.csv_bytes(self.report))
        sources = {}
        for name in r.REQUIRED:
            path = root / ("stage5/evidence/target.npz" if name == "runs/stage5/target.npz" else name)
            sources[name] = r.sha(path)
        candidate = root / "stage6/candidate.json"
        write(candidate, {"files": sources})
        self.audit = dict(ok=True, candidate_sha256=r.sha(candidate),
                          rollouts_sha256={k: v["sha256"] for k, v in self.report["sources"].items()})
        write(run / "audit.json", self.audit)

    def test_recheck_without_runs(self):
        r.export(self.root)
        with self.assertRaises(FileExistsError):
            r.export(self.root)
        # Keep our mock runs outside their usual location for the offline check.
        original = (self.root / "runs").resolve()
        detached = (self.root / "detached").resolve()
        self.assertEqual(original.parent, self.root.resolve())
        self.assertEqual(detached.parent, self.root.resolve())
        original.rename(detached)
        self.assertEqual(self.report, r.reproduce(self.archive, self.root))
        for path in (self.archive / "model.npz", self.archive / "fit.json",
                     self.root / "stage5/evidence/target.npz", self.root / "stage6/options.py",
                     self.root / "stage6/statistics6.py", self.archive / "final/rollouts.jsonl"):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                r.reproduce(self.archive, self.root)
            path.write_bytes(original)
        write(self.archive / "unregistered.json", {})
        with self.assertRaisesRegex(ValueError, "unexpected"):
            r.reproduce(self.archive, self.root)

    def test_invalid_summary_or_report_not_published(self):
        summary = self.run / "summary.csv"
        summary.write_bytes(b"incorrect\n")
        with self.assertRaisesRegex(ValueError, "summary.csv"):
            r.export(self.root)
        self.assertFalse(self.archive.exists())
        summary.write_bytes(s.csv_bytes(self.report))
        self.report["stability"]["passed"] = False
        write(self.run / "results.json", self.report)
        with self.assertRaisesRegex(ValueError, "results.json"):
            r.export(self.root)
        self.assertFalse(self.archive.exists())

    def test_audit_must_bind_log_and_candidate(self):
        for values in (dict(ok=False), dict(candidate_sha256="0" * 64), dict(rollouts_sha256={})):
            write(self.run / "audit.json", dict(self.audit, **values))
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "audit"):
                r.export(self.root)
            self.assertFalse(self.archive.exists())

    def test_candidate_cannot_add_external_paths(self):
        candidate = self.root / "stage6/candidate.json"
        original = r.read(candidate)
        for key in ("../bad.py", "stage6/../bad.py", "C:/bad.py", "runs/unexpected.json", "models/a.pt"):
            modified = dict(files=dict(original["files"], **{key: "a" * 64}))
            write(candidate, modified)
            with self.subTest(key=key), self.assertRaises(ValueError):
                r.export(self.root)
            self.assertFalse(self.archive.exists())


if __name__ == "__main__":
    unittest.main()
