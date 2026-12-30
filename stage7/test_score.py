"""Synthetic confirmation grids only. The sole file read is the registered design."""
import copy
from itertools import product
import json
from pathlib import Path
import random
import unittest

import numpy as np

from stage7.score import analyze


PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_bytes())
ARMS = ("fixed", "direct", "full")
RANGES = dict(clean=(0, 63), delay=(0, 63), random=(64, 79),
              object=(80, 95), platform=(96, 111))


def grid(arms=ARMS):
    return [dict(panel=p, task=t, init=i, seed=s, arm=a, success=(a == "full"))
            for p, (lo, hi) in RANGES.items()
            for t, i, s, a in product(range(10), range(lo, hi+1), (42, 137), arms)]


def score(rows, arms=ARMS):
    return analyze(rows, arms, PROTOCOL)


def primary(rows, arm):
    return [r for r in rows if r["panel"] in ("clean", "delay") and r["arm"] == arm]


class ConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = grid()

    def test_success_and_coverage(self):
        arms = ("full", "direct", "fixed", "prior", "no_placement")
        rows = grid(arms)
        for row in rows:
            row["unused"] = 1
            if row["arm"] == "direct":
                row["success"] = row["seed"] == 42
            if row["arm"] == "prior":
                row["success"] = True
        result = score(rows, arms)
        self.assertTrue(result["passed"])
        self.assertTrue(all(result["gates"].values()))
        self.assertTrue(result["requires_external_audit"])
        self.assertEqual(result["n_scored"], 3520 * len(arms))
        self.assertEqual(result["conditions"], ["clean", "delay"])
        self.assertEqual(result["seeds"], [42, 137])
        self.assertEqual(result["alpha"], .025)
        self.assertEqual(set(result["panels"]), set(RANGES))
        expected = {"full_minus_fixed", "full_minus_direct", "full_minus_prior",
                    "full_minus_no_placement", "direct_minus_fixed"}
        for name, panel in result["panels"].items():
            n = 1280 if name in ("clean", "delay") else 320
            self.assertEqual(panel["n"], n)
            self.assertTrue(panel["descriptive_only"])
            self.assertEqual(set(panel["comparisons"]), expected)
            self.assertEqual(set(panel["arms"]), set(arms))
            for c in panel["comparisons"].values():
                self.assertFalse(c["confirmatory"])
            self.assertEqual(panel["arms"]["direct"],
                             dict(n=n, success=n//2, failures=n//2, rate=.5, pct=50.))
        main = result["primary"]
        self.assertEqual(main["n"], 2560)
        self.assertFalse(main["descriptive_only"])
        self.assertEqual(set(main["comparisons"]), expected)
        compare = main["comparisons"]
        self.assertEqual({k for k, v in compare.items() if v["confirmatory"]},
                         {"full_minus_direct", "full_minus_fixed"})
        self.assertEqual(compare["direct_minus_fixed"]["net"], 1280)
        self.assertEqual(compare["full_minus_prior"]["net"], 0)
        self.assertEqual(compare["full_minus_direct"]["seed_net"], [0, 1280])
        c = compare["full_minus_fixed"]
        self.assertEqual(c["condition_net"], [1280, 1280])
        self.assertEqual(c["block_net"], [1280, 1280])
        self.assertEqual(c["p_greater"], 2.**-640)
        self.assertEqual(c["p_task"], 2.**-10)
        self.assertEqual(c["ci95_pp"], [100., 100.])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        random.Random(8).shuffle(rows)
        self.assertEqual(score(rows, arms), result)

    def test_unseen_mesh_aggregation(self):
        rows = grid()
        for r in rows:
            if r["panel"] != "object":
                continue
            # Different outcomes in each of the two scenes for the same asset.
            if r["arm"] == "full" and r["task"] in (0, 2, 4, 6):
                r["success"] = False
            if r["arm"] == "fixed" and (r["task"] == 0 or r["task"] == 2
                                         or (r["task"] == 6 and r["seed"] == 42)):
                r["success"] = True
        obj = score(rows)["panels"]["object"]
        self.assertEqual(len(obj["meshes"]), 5)
        self.assertEqual(obj["meshes"]["can"]["slots"], [0, 5])
        self.assertEqual(obj["meshes"]["lemon"]["slots"], [3, 6])
        self.assertEqual(obj["meshes"]["lemon"]["arms"]["fixed"]["success"], 16)
        self.assertTrue(all(g["arms"]["full"]["n"] == 64 for g in obj["meshes"].values()))
        c = obj["comparisons"]["full_minus_fixed"]
        self.assertEqual(c["mesh_net"], dict(can=0, bottle=-32, lemon=16, bread=64, cereal=64))
        self.assertEqual((c["wins"], c["losses"], c["net"]), (192, 80, 112))
        self.assertEqual(c["pp"], 35.)
        for record in obj["comparisons"].values():
            self.assertFalse(set(record) & {"p_task", "p_greater", "ci95_pp", "task_net"})
            self.assertEqual(sum(record["mesh_net"].values()), record["net"])

    def test_secondary_results_cannot_decide_primary(self):
        rows = grid()
        for r in rows:
            if r["panel"] not in ("clean", "delay"):
                r["success"] = not r["success"]
        result = score(rows)
        self.assertTrue(result["passed"])
        self.assertEqual(result["primary"], score(self.rows)["primary"])
        for name in ("object", "random", "platform"):
            self.assertEqual(result["panels"][name]["comparisons"]["full_minus_fixed"]["net"], -320)
        for r in rows:
            r["success"] = not r["success"]
        result = score(rows)
        self.assertFalse(result["passed"])
        self.assertEqual(result["primary"]["comparisons"]["full_minus_fixed"]["net"], -2560)

    def test_historical_is_strict(self):
        rows = grid()
        full = primary(rows, "full")
        for r in full[:40]:
            r["success"] = False
        result = score(rows)
        self.assertEqual(result["primary"]["arms"]["full"]["success"], 2520)
        self.assertFalse(result["passed"])
        self.assertEqual([k for k, v in result["gates"].items() if not v], ["above_historical"])
        full[39]["success"] = True
        self.assertTrue(score(rows)["passed"])

    def test_stability_checks_are_conjunctive(self):
        for gate, select in (("both_seeds", lambda r: r["seed"] == 42),
                             ("both_blocks", lambda r: r["init"] % 2 == 0),
                             ("both_conditions", lambda r: r["panel"] == "delay")):
            with self.subTest(gate=gate):
                rows = grid()
                for r in primary(rows, "fixed"):
                    r["success"] = select(r)
                if gate == "both_conditions":
                    # A tied condition is permitted, but a net loss is not.
                    self.assertTrue(score(rows)["passed"])
                    primary(rows, "full")[-1]["success"] = False
                result = score(rows)
                self.assertFalse(result["passed"])
                self.assertEqual([k for k, v in result["gates"].items() if not v], [gate])

    def test_primary_requires_both_controls(self):
        for arm in ("direct", "fixed"):
            with self.subTest(arm=arm):
                rows = grid()
                for r in primary(rows, arm):
                    r["success"] = True
                result = score(rows)
                self.assertFalse(result["passed"])
                self.assertFalse(result["gates"][arm+"_p"])
                self.assertFalse(result["gates"][arm+"_interval"])

    def test_p_and_interval_are_independent_gates(self):
        for arm in ("direct", "fixed"):
            with self.subTest(arm=arm):
                rows = grid()
                for r in primary(rows, arm):
                    # Four physical starts each win four times. p=1/16, not 1/65536.
                    r["success"] = not (r["task"] < 4 and r["init"] == r["task"])
                result = score(rows)
                self.assertFalse(result["passed"])
                c = result["primary"]["comparisons"]["full_minus_"+arm]
                self.assertEqual((c["net"], c["p_greater"]), (16, .0625))
                self.assertEqual([k for k, v in result["gates"].items() if not v], [arm+"_p"])
                for r in primary(rows, arm):
                    r["success"] = r["task"] != 0
                result = score(rows)
                self.assertFalse(result["passed"])
                c = result["primary"]["comparisons"]["full_minus_"+arm]
                self.assertEqual(c["ci95_pp"][0], 0.)
                self.assertEqual([k for k, v in result["gates"].items() if not v], [arm+"_interval"])

    def test_arm_and_row_coverage(self):
        for arms in [(), ("fixed", "full"), ("direct", "full"), ("fixed", "direct"),
                     ARMS+("fixed",), ARMS+("",), ARMS+(" ",), ARMS+(None,), list(ARMS)]:
            with self.assertRaises(ValueError):
                score(self.rows, arms)
        for rows in [None, [], tuple(self.rows), self.rows[:-1], self.rows+[self.rows[0]],
                     [self.rows[1]]+self.rows[1:], self.rows[:-1]+[None]]:
            with self.assertRaises(ValueError):
                score(rows)
        with self.assertRaises(ValueError):
            score(self.rows, ARMS+("ablation",))

    def test_identity_types_and_bounds(self):
        bad = dict(seed=[0, 43, 42., "42", True, np.int64(42)], task=[-1, 10, False, 0.],
                   init=[-1, 64, False, 0.], panel=["dev", "", None], arm=["other", None],
                   success=[0, 1, None, "false", np.bool_(True), float("nan"), {}])
        for key, values in bad.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    score([dict(self.rows[0], **{key: value})] + self.rows[1:])
            missing = self.rows[0].copy()
            del missing[key]
            with self.assertRaises(ValueError):
                score([missing] + self.rows[1:])
        for panel, (lo, hi) in RANGES.items():
            for index in (lo-1, hi+1):
                with self.subTest(panel=panel, index=index), self.assertRaises(ValueError):
                    score([dict(self.rows[0], panel=panel, init=index)] + self.rows[1:])

    def test_registered_protocol_is_immutable(self):
        for path, value in [
            (("inference", "alpha"), .05), (("inference", "gates"), []),
            (("paired", "steps"), 281), (("paired", "tasks"), [False] + list(range(1, 10))),
            (("confirmation", "primary"), ["delay", "clean"]),
            (("confirmation", "bank"), "dev"), (("confirmation", "master_seed"), 1234),
            (("confirmation", "secondary"), []), (("version",), True),
        ]:
            design = copy.deepcopy(PROTOCOL)
            branch = design
            for key in path[:-1]:
                branch = branch[key]
            branch[path[-1]] = value
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Protocol"):
                analyze(self.rows, ARMS, design)


if __name__ == "__main__":
    unittest.main()
