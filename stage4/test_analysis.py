"""Offline tests using temporary fixtures. No model, simulator or rollout data required."""
import contextlib
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import analysis
else:
    import analysis


class PairedReportTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.directory = Path(work.name)
        self.path = self.directory / "rollouts.jsonl"
        self.plan = dict(tasks=[0, 1], starts=[34, 35], seeds=[42, 137],
                         arms=["fixed10", "full", "third"], reference="fixed10")
        self.rows = []
        for task, init, seed, arm in itertools.product(*list(self.plan.values())[:4]):
            ok = task == 0 or seed == 137 if arm == "full" else task == 1
            queries = 1 if arm == "full" else 2
            self.rows.append(dict(task=task, init=init, seed=seed, arm=arm, steps=17, success=ok,
                                  queries=queries, latencies_ms=[1., 3.][:queries],
                                  initial_hash=f"scene-{task}-{init}", risk_checks=2, retries=0,
                                  seconds=queries * .25, video=None, extra="forward compatible"))
        self.args = [str(self.directory), "--tasks", "0,1", "--starts", "34", "35",
                     "--seeds", "42,137", "--arms", "fixed10,full,third", "--reference", "fixed10"]

    def write(self, rows):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8-sig")

    def run_analysis(self, rows, **changes):
        self.write(rows)
        return analysis.analyze(self.directory, **(self.plan | changes))

    def test_metrics_and_paired_statistics(self):
        report = self.run_analysis(self.rows[::-1])
        self.assertEqual((report["n_rows"], report["n_pairs"], report["n_starts"]), (24, 8, 4))
        self.assertEqual(report["primary"], "full")
        group = report["arms"]["full"]
        self.assertEqual((group["successes"], group["failures"]), (6, 2))
        self.assertEqual((group["mean_steps"], group["mean_queries"], group["total_seconds"]), (17, 1, 2))
        self.assertEqual(report["arms"]["fixed10"]["p50_ms"], 2)
        self.assertEqual(report["by_task"]["0"]["full"]["success_rate"], 1)
        self.assertEqual(report["by_seed"]["42"]["full"]["success_rate"], .5)
        self.assertEqual(report["by_task_seed"]["1"]["137"]["full"]["successes"], 2)
        diff = report["comparisons"]["full"]
        self.assertEqual((diff["gain"], diff["loss"], diff["both"], diff["neither"]), (4, 2, 2, 0))
        self.assertEqual(diff["delta_pp"], 25)
        # Sampling two intact tasks produces -50, 25 and 100 percentage points.
        self.assertEqual(diff["ci95_pp"], [-50, 100])
        self.assertEqual(diff["mcnemar_exact_p"], 44 / 64)
        self.assertEqual((diff["delta_mean_queries"], diff["delta_total_seconds"]), (-1, -2))
        self.assertEqual(report["comparisons"]["third"]["mcnemar_exact_p"], 1)
        self.assertEqual(analysis.exact_mcnemar(6, 0), 2 / 64)

    def test_custom_arms_and_single_task(self):
        rows = [dict(r, arm="new" if r["arm"] == "third" else "ref", queries=0, latencies_ms=[])
                for r in self.rows if r["task"] == 0 and r["arm"] != "full"]
        report = self.run_analysis(rows, tasks=[0], arms=["new", "ref"], reference="ref")
        self.assertEqual(report["primary"], "new")
        self.assertIsNone(report["comparisons"]["new"]["ci95_pp"])
        self.assertIsNone(report["arms"]["new"]["p50_ms"])
        self.assertIn("仅一项任务", analysis.render(report))

    def test_invalid_design(self):
        for changes in (dict(tasks=[0, 0]), dict(seeds=[]), dict(starts=[False]),
                        dict(arms=["fixed10"]), dict(reference="missing"), dict(primary="fixed10")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_analysis(self.rows, **changes)

    def test_missing_duplicate_unexpected_and_initial_hash(self):
        for rows, error in [
            (self.rows[:-1], "missing"), (self.rows + [self.rows[0]], "duplicate"),
            ([dict(self.rows[0], arm="other")] + self.rows[1:], "unexpected"),
            ([dict(self.rows[0], seed=999)] + self.rows[1:], "unexpected"),
            ([dict(self.rows[0], initial_hash="different")] + self.rows[1:], "initial_hash"),
            ([dict(r, initial_hash="other") if r["seed"] == 42 else r for r in self.rows], "initial_hash"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.run_analysis(rows)

    def test_invalid_records(self):
        for field, bad in [("task", False), ("success", 1), ("steps", -1), ("seconds", float("inf")),
                           ("queries", 3), ("risk_checks", -5), ("retries", False), ("initial_hash", ""),
                           ("latencies_ms", [1, float("nan")]), ("latencies_ms", [-1, 2]),
                           ("video", "../video.mp4"), ("video", r"C:\video.mp4"),
                           ("video", "https://example.com/video.mp4"), ("video", "missing.mp4")]:
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                self.run_analysis([self.rows[0] | {field: bad}] + self.rows[1:])
        self.path.write_bytes(b'{"task":0,"task":1}\n')
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            analysis.analyze(self.directory, **self.plan)

    def test_cli_validation_and_recomputation(self):
        video = self.directory / "media" / "a b.mp4"
        video.parent.mkdir()
        video.write_bytes(b"nonempty file for path validation only")
        self.rows[0]["video"] = r"media\a b.mp4"
        self.write(self.rows)
        output = self.directory / "report.json"
        page = self.directory / "report.html"
        with contextlib.redirect_stdout(io.StringIO()):
            analysis.main(self.args + ["--check-only"])
            self.assertFalse(output.exists() or page.exists())
            analysis.main(self.args)
            analysis.main(self.args + ["--verify"])
            self.assertIn("media/a%20b.mp4", page.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["n_rows"], 24)
            page.write_text("modified", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                analysis.main(self.args + ["--verify"])
            self.assertEqual(page.read_text(encoding="utf-8"), "modified")

    def test_escaped_html(self):
        name = '<script>alert(1)</script>'
        rows = [dict(r, arm=name) if r["arm"] == "full" else r for r in self.rows]
        out = self.run_analysis(rows, arms=["fixed10", name, "third"])
        self.assertNotIn(name, analysis.render(out))


if __name__ == "__main__":
    unittest.main()
