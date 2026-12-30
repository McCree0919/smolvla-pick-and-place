"""Synthetic scores only. No real run, candidate, weights or simulator access."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from stage7 import report
from stage7.test_score import grid, score


def fixture(passed=True):
    rows = grid(report.ARMS)
    for r in rows:
        if not passed:
            r["success"] = r["arm"] != "full" or r["task"] != 0
        if r["panel"] == "object":
            r["success"] = (r["task"] % 2 == 0) == (r["arm"] == "full")
    results = score(rows, report.ARMS)
    audit = dict(ok=True, cases=3520, scored=len(rows), lock="a"*64, physical=5000,
                 reuse=len(rows)-5000, steps=900000, unique_queries=33000)
    validation = dict(prefixes=80, model=dict(attached_mm=9), prior=dict(attached_mm=42),
                      scrambled=dict(attached_mm=22), no_action=dict(attached_mm=19))
    fit = dict(train_rows=[None]*320, validation_rows=[None]*80, skips=[], model_sha256="b"*64,
               ensemble=8, updates=880, validation=validation, fit=dict(parameters=123456))
    return results, audit, rows, fit


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()

    def test_render(self):
        self.assertTrue(self.data[0]["passed"])
        page = report.render(*self.data, None)
        for token in ("__DATA__", "__VIDEO__", "<video ", "https://", "http://"):
            self.assertNotIn(token, page)
        blob = json.loads(page.split("const D=")[1].split(";\n")[0])
        self.assertEqual(len(blob["cases"]), 3520)
        for panel, t, i, s, mask in blob["cases"]:
            if panel != "object":
                self.assertEqual(mask, 128)
        failed = fixture(False)
        self.assertFalse(failed[0]["passed"])
        self.assertIn('src="data:video/mp4;base64,', report.render(*failed, b"0000ftyp"))
        with self.assertRaises(ValueError):
            report.render(*self.data, b"broken")

    def test_fail_closed(self):
        result, audit, rows, fit = self.data
        for update in (dict(ok=False), dict(cases=3521), dict(reuse=0), dict(lock="invalid")):
            with self.assertRaises(ValueError):
                report.render(result, dict(audit, **update), rows, fit)
        changed = deepcopy(result)
        changed["primary"]["comparisons"]["full_minus_script"]["net"] -= 1
        with self.assertRaises(ValueError):
            report.render(changed, audit, rows, fit)
        with self.assertRaises(ValueError):
            report.render(result, audit, rows[:-1], fit)
        with TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(FileNotFoundError):
                report.build(root, root / "candidate.json")
            (root / "confirm").mkdir()
            (root / "confirm/audit.json").write_text('{"ok":true}', encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                report.build(root, root / "candidate.json")


if __name__ == "__main__":
    if sys.argv[1:] == ["--sample"]:
        sys.stdout.buffer.write(report.render(*fixture(False)).encode("utf-8"))
    else:
        unittest.main()
