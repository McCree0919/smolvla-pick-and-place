"""CPU tests with synthetic outcomes only. No experiment files or policies."""
from itertools import product
import json
import unittest

import numpy as np

from stage7b.score import analyze


def grid():
    return [dict(panel=p, task=t, init=i, seed=s, arm=a, success=(a == "full"))
            for p, t, i, s, a in product(("clean", "delay"), range(10), range(96),
                                          (42, 137), ("fixed", "script", "prior", "full"))]


def select(rows, arm):
    return [r for r in rows if r["arm"] == arm]


class Scoring(unittest.TestCase):
    def assert_only_failure(self, result, gate):
        self.assertFalse(result["passed"])
        self.assertEqual([k for k, v in result["gates"].items() if not v], [gate])

    def test_contract_and_cluster_count(self):
        rows = grid()
        result = analyze(rows)
        self.assertTrue(result["passed"])
        self.assertEqual(result["alpha"], .0125)
        self.assertEqual(result["n_scored"], 15360)
        self.assertEqual(result["seeds"], [42, 137])
        self.assertEqual(result["conditions"], ["clean", "delay"])
        self.assertEqual(result["arms"], ["fixed", "script", "prior", "full"])
        self.assertTrue(result["requires_external_audit"])
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(result, analyze(rows[::-1]))
        main = result["primary"]
        self.assertEqual(main["n"], 3840)
        self.assertFalse(main["descriptive_only"])
        self.assertEqual(set(main["comparisons"]), {"full_minus_fixed", "full_minus_script", "full_minus_prior"})
        for key, pair in main["comparisons"].items():
            self.assertEqual(pair["confirmatory"], key != "full_minus_prior")
            self.assertEqual(pair["p_greater"], 2.**-960)
            self.assertEqual(pair["p_task"], 2.**-10)
            self.assertEqual(pair["ci95_pp"], [100., 100.])
            for name in ("condition_net", "seed_net", "block_net"):
                self.assertEqual(pair[name], [1920, 1920])
        for panel in result["panels"].values():
            self.assertEqual(panel["n"], 1920)
            self.assertTrue(panel["descriptive_only"])
            self.assertFalse(any(c["confirmatory"] for c in panel["comparisons"].values()))
            self.assertEqual(panel["arms"]["fixed"],
                             dict(n=1920, success=0, failures=1920, rate=0., pct=0.))

    def test_prior_cannot_veto_or_rescue(self):
        rows = grid()
        select(rows, "full")[0]["success"] = False
        for row in select(rows, "prior"):
            row["success"] = True
        result = analyze(rows)
        self.assertTrue(result["passed"])
        self.assertEqual(result["primary"]["comparisons"]["full_minus_prior"]["net"], -1)
        for row in rows:
            if row["arm"] in ("prior", "script"):
                row["success"] = row["arm"] == "script"
        self.assertFalse(analyze(rows)["passed"])

    def test_strict_historical_threshold(self):
        rows = grid()
        full = select(rows, "full")
        for r in full[:60]:
            r["success"] = False
        self.assert_only_failure(analyze(rows), "above_historical")
        full[59]["success"] = True
        self.assertTrue(analyze(rows)["passed"])

    def test_both_references_need_p_and_interval(self):
        for arm in ("fixed", "script"):
            with self.subTest(arm=arm):
                rows = grid()
                subset = select(rows, arm)
                for count in (6, 7):
                    for r in subset:
                        r["success"] = not (r["task"] == r["init"] < count)
                    out = analyze(rows)
                    rec = out["primary"]["comparisons"]["full_minus_" + arm]
                    self.assertEqual(rec["net"], 4*count)
                    self.assertEqual(rec["p_greater"], 2.**-count)
                    if count == 6:
                        # 0.015625 passes study 1's alpha, fails study 2's.
                        self.assert_only_failure(out, arm + "_p")
                    else:
                        self.assertTrue(out["passed"])
                for r in subset:
                    r["success"] = r["task"] != 0
                self.assert_only_failure(analyze(rows), arm + "_interval")

    def test_stability_per_reference(self):
        for arm in ("script", "fixed"):
            for gate, criterion in (("both_seeds", lambda r: r["seed"] == 42),
                                    ("both_blocks", lambda r: r["init"] % 2 == 0),
                                    ("both_conditions", lambda r: r["panel"] == "delay")):
                with self.subTest(arm=arm, gate=gate):
                    rows = grid()
                    for r in select(rows, arm):
                        r["success"] = criterion(r)
                    if gate == "both_conditions":
                        self.assertTrue(analyze(rows)["passed"])
                        select(rows, "full")[-1]["success"] = False
                    self.assert_only_failure(analyze(rows), arm+"_"+gate)

    def test_panel_pairing_and_nonidentical_seeds(self):
        rows = grid()
        for r in select(rows, "fixed"):
            r["success"] = True
        for r in rows:
            if r["task"] == 3 and r["init"] == 95 and r["seed"] == 137:
                if r["arm"] == "full" and r["panel"] == "clean":
                    r["success"] = False
                if r["arm"] == "fixed" and r["panel"] == "delay":
                    r["success"] = False
        out = analyze(rows)
        c = out["primary"]["comparisons"]["full_minus_fixed"]
        self.assertEqual((c["wins"], c["losses"], c["p_greater"]), (1, 1, 1.))
        self.assertEqual(c["condition_net"], [-1, 1])
        self.assertEqual(c["block_net"], [0, 0])
        self.assertEqual(c["seed_net"], [0, 0])
        self.assertEqual(out["panels"]["clean"]["comparisons"]["full_minus_fixed"]["block_net"], [0, -1])
        self.assertEqual(out["panels"]["delay"]["comparisons"]["full_minus_fixed"]["seed_net"], [0, 1])

    def test_malformed_or_incomplete(self):
        rows = grid()
        for invalid in [[], None, rows[:-1], rows+[rows[0]], [rows[1]]+rows[1:], [None]+rows[1:]]:
            with self.assertRaises(ValueError):
                analyze(invalid)
        for field, invalid in dict(panel=["random", None], task=[False, 10, -1],
                                   init=[-1, 96, False, 0.], seed=[42., np.int64(42), 0],
                                   arm=["direct", "unknown", None], success=[0, "false", np.bool_(True)]).items():
            for value in invalid:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    analyze([dict(rows[0], **{field: value})] + rows[1:])
            missing = rows[0].copy()
            del missing[field]
            with self.assertRaises(ValueError):
                analyze([missing] + rows[1:])


if __name__ == "__main__":
    unittest.main()
