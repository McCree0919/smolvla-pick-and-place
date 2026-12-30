"""Synthetic only. No experimental rollouts, checkpoints or simulators are opened."""
import contextlib
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from stage5 import stats as s


def fixture():
    groups = {}
    for name in s.CONDITIONS:
        rows = []
        for task, init, seed, arm in itertools.product(s.TASKS, s.STARTS, s.SEEDS, s.ARMS):
            success = {"heuristic": task < 5, "guided": task < 9,
                       "hold": task >= 4, "servo": task % 2 == 0}[arm]
            rows.append(dict(
                task=task, init=init, seed=seed, arm=arm, stress=name == "stress", success=success,
                queries=7 if arm == "guided" else 10, steps=100 if success else 280,
                initial_hash=hashlib.sha256(f"{task}/{init}".encode()).hexdigest(),
            ))
        groups[name] = rows
    groups["stress"].reverse()
    return groups


class TestStats(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.rows = fixture()

    def write(self):
        for name, rows in self.rows.items():
            directory = self.path / name
            directory.mkdir(exist_ok=True)
            text = "".join(json.dumps(r) + "\n" for r in rows)
            (directory / "rollouts.jsonl").write_text(text, encoding="utf-8")

    def report(self):
        self.write()
        return s.analyze(self.path)

    def test_cli_and_paired_counts(self):
        self.write()
        with contextlib.redirect_stdout(io.StringIO()):
            s.main([str(self.path), "--arms", "servo", "guided", "heuristic", "hold"])
        report = json.loads((self.path / "results.json").read_text())
        self.assertTrue(report["stability"]["passed"])
        self.assertEqual(report["sources"]["final"]["rows"], 480)
        overall = report["groups"]["equal"]
        self.assertEqual(overall["arms"]["guided"]["successes"], 216)
        self.assertEqual(overall["arms"]["heuristic"]["total_queries"], 2400)
        self.assertEqual(overall["arms"]["guided"]["total_steps"], 216 * 100 + 24 * 280)
        self.assertEqual(len(overall["comparisons"]), 5)
        pair = overall["comparisons"]["guided_minus_hold"]
        self.assertEqual((pair["win"], pair["loss"], pair["tie"]), (96, 24, 120))
        self.assertEqual(pair["delta_pp"], 30)
        self.assertEqual(pair["delta_total_queries"], -720)
        self.assertEqual(pair["delta_total_steps"], -72 * 180)
        self.assertEqual(pair["task_net"], [24] * 4 + [0] * 5 + [-24])
        for label, group in report["groups"].items():
            n = 240 if label == "equal" else 120
            self.assertEqual(group["arms"]["hold"]["n"], n)
            self.assertEqual(group["by_seed"]["137"]["arms"]["hold"]["n"], n // 2)
            self.assertEqual(group["by_block"]["A"]["by_seed"]["42"]["arms"]["hold"]["n"], n // 4)
        with (self.path / "summary.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3 * 3 * 3 * 5)
        pooled = [r for r in rows if r["condition"] == "equal" and r["block"] == r["seed"] == "all"
                  and (r["candidate"], r["reference"]) == ("guided", "hold")]
        self.assertEqual(len(pooled), 1)
        self.assertEqual(float(pooled[0]["delta_pp"]), 30)

    def test_exact_cluster_bootstrap_matches_enumeration(self):
        deltas = [2, -1, 1, 0]
        brute = sorted(100 * sum(draw) / 12 for draw in itertools.product(deltas, repeat=4))
        self.assertEqual(s.task_interval(deltas, 12), [brute[6], brute[249]])
        self.assertEqual(s.task_interval([0] * 10, 240), [0, 0])
        self.assertEqual(s.task_interval([12] * 10, 240), [50, 50])
        # A gain concentrated in one task must not be treated as 24 independent wins.
        self.assertEqual(s.task_interval([24] + [0] * 9, 240)[0], 0)

    def test_equal_weighting_and_strict_condition_gain(self):
        for row in self.rows["stress"]:
            if row["arm"] == "guided":
                row["success"] = row["task"] < 5
        result = self.report()
        self.assertEqual(result["groups"]["equal"]["comparisons"][s.PRIMARY]["delta_pp"], 20)
        gate = result["stability"]
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["strict_gain_each_condition"])
        self.assertTrue(gate["checks"]["nonnegative_each_condition_seed"])

    def test_seed_regression_block_tie_and_interval_lower_bound(self):
        for row in self.rows["final"]:
            if row["arm"] == "guided" and row["seed"] == 42:
                row["success"] = row["task"] < 4
        gate = self.report()["stability"]
        self.assertTrue(gate["checks"]["strict_gain_each_condition"])
        self.assertFalse(gate["checks"]["nonnegative_each_condition_seed"])
        self.assertFalse(gate["passed"])

        self.rows = fixture()
        for rows in self.rows.values():
            for r in rows:
                if r["arm"] == "guided" and r["seed"] == 137 and r["init"] in s.BLOCKS["B"]:
                    r["success"] = r["task"] < 5
        gate = self.report()["stability"]
        self.assertEqual(gate["equal_block_seed_net"]["B/137"], 0)
        self.assertFalse(gate["checks"]["strict_gain_each_equal_block_seed"])
        self.assertFalse(gate["passed"])

        self.rows = fixture()
        for rows in self.rows.values():
            for r in rows:
                if r["arm"] == "guided":
                    r["success"] = r["task"] < 6
        gate = self.report()["stability"]
        self.assertEqual(gate["equal_ci95_lower_pp"], 0)
        self.assertEqual(sum(gate["checks"].values()), 3)
        self.assertFalse(gate["passed"])

    def test_missing_duplicate_unexpected_and_invalid(self):
        for field, bad in (("init", 2), ("task", True), ("seed", 43), ("arm", "unknown"),
                           ("success", 1), ("steps", 281), ("queries", 0), ("stress", True)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.rows = fixture()
                self.rows["final"][0][field] = bad
                self.report()
        self.rows = fixture()
        last = self.rows["stress"].pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.report()
        self.rows["stress"].extend([last, last])
        with self.assertRaisesRegex(ValueError, "duplicate rollout"):
            self.report()
        with self.assertRaisesRegex(ValueError, "four arms"):
            s.analyze(self.path, ["hold", "hold", "guided", "servo"])

    def test_initial_hash_shared_across_arms_seeds_and_conditions(self):
        for field in ("arm", "seed", "stress"):
            self.rows = fixture()
            for rows in self.rows.values():
                for r in rows:
                    if r["task"] == 3 and r["init"] == 27 and r[field] in ("servo", 137, True):
                        r["initial_hash"] = "a" * 64
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "initial_hash mismatch"):
                self.report()


if __name__ == "__main__":
    unittest.main()
