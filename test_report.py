"""Small synthetic fixtures for the reporting code only. No policy evaluation."""
import json
import tempfile
import unittest
from pathlib import Path

import report


def row(i, success, **extra):
    return dict(task=6, init=i, seed=1000, success=success, steps=6,
                latencies_ms=[2, 4], gpu_mib=27.5, **extra)


class TestReport(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.a, self.b = self.root / "base.jsonl", self.root / "change.jsonl"

    def write(self, path, rows, arm=None):
        values = (dict({"arm": arm or path.stem}, **r) for r in rows)
        path.write_text("".join(json.dumps(r) + "\n" for r in values), encoding="utf-8")

    def summarize(self, n=1):
        return report.summarize(self.a, self.b, n, self.root)

    def test_cli(self):
        self.write(self.a, [row(0, False), row(1, True), row(2, True), row(3, False)])
        self.write(self.b, [row(3, False), row(2, True), row(1, False), row(0, True)])
        dest = self.root / "subdir" / "report"
        report.main([str(self.a), str(self.b), "--output", str(dest), "--expected", "4"])
        s = json.loads(dest.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(s["counts"], dict(gain=1, loss=1, both=1, neither=1))
        self.assertEqual(s["base"]["success_rate"], .5)
        self.assertEqual(s["delta_pp"], 0)
        self.assertEqual(s["change"]["p50_ms"], 3)
        self.assertEqual(s["base"]["p95_ms"], 4)
        self.assertEqual(s["change"]["latency_count"], 8)
        self.assertEqual(s["base"]["peak_gpu_mib"], 27.5)
        self.assertEqual(s["ci95_pp"], self.summarize(4)["ci95_pp"])
        self.assertTrue(s["ci95_pp"][0] < 0 < s["ci95_pp"][1])
        self.assertIn("并排回放", dest.with_suffix(".html").read_text(encoding="utf-8"))

    def test_video_and_escaping(self):
        path = self.root / "test video.mp4"
        path.touch()
        self.write(self.a, [row(0, False, video=path.name)], arm="<x>")
        self.write(self.b, [row(0, True, video="missing.mp4")])
        s = self.summarize()
        self.assertTrue(s["pairs"][0]["change"]["video_missing"])
        self.assertEqual(s["delta_pp"], 100)
        self.assertEqual(s["ci95_pp"], [100, 100])
        page = report.report_html(s)
        self.assertIn("&lt;x&gt;", page)
        self.assertIn("test%20video.mp4", page)
        self.assertNotIn("<x>", page)

    def test_mcnemar(self):
        self.assertEqual(report.exact_mcnemar(0, 0), 1)
        self.assertEqual(report.exact_mcnemar(2, 2), 1)
        self.assertEqual(report.exact_mcnemar(6, 0), .03125)
        self.assertEqual(report.exact_mcnemar(1, 5), 14/64)
        self.assertEqual(report.exact_mcnemar(5, 1), 14/64)
        self.assertEqual(report.quantile([], .5), None)
        self.assertAlmostEqual(report.quantile([1, 5], .95), 4.8)

    def test_unmatched(self):
        self.write(self.a, [row(0, True)])
        self.write(self.b, [row(1, True)])
        with self.assertRaisesRegex(ValueError, "unpaired"):
            self.summarize()
        self.write(self.b, [row(0, False)])
        with self.assertRaisesRegex(ValueError, "expected 2"):
            self.summarize(2)
        self.write(self.b, [row(0, False)], "base")
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.summarize()

    def test_bad_rows(self):
        for bad in ([], [row(0, True), row(0, False)],
                    [row(0, True), row(1, True, arm="other")], [row(0, 1)],
                    [dict(row(0, True), latencies_ms=[float("nan")])],
                    [dict(row(0, True), steps=-1)], [row(1, True, video="invalid.mov")]):
            with self.subTest(bad=bad):
                self.write(self.a, bad)
                with self.assertRaises(ValueError):
                    report.load_run(self.a)


if __name__ == "__main__":
    unittest.main()
