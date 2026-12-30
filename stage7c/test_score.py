"""Synthetic, CPU-only checks of the third confirmatory scoring design."""
from itertools import product
import json
import unittest

from stage7.recheck import _key, _keys, _proof
from stage7c.score import analyze, ARMS, DESIGN, N_CASES, N_SCORED, PANELS


RANGES = {"clean": range(96), "delay": range(96), "random": range(96, 112),
          "object": range(112, 128), "platform": range(128, 144)}


def grid():
    return [dict(panel=p, task=t, init=i, seed=s, arm=a, success=(a == "full"))
            for p, starts in RANGES.items()
            for t, i, s, a in product(range(10), starts, (42, 137), ARMS)]


def primary(rows, arm):
    return [r for r in rows if r["arm"] == arm and r["panel"] in ("clean", "delay")]


class Study(unittest.TestCase):
    def only(self, data, name):
        self.assertFalse(data["passed"])
        self.assertEqual([k for k, passed in data["gates"].items() if not passed], [name])

    def test_recheck_compatibility(self):
        self.assertEqual((N_CASES, N_SCORED), (4800, 38400))
        self.assertEqual(ARMS, ("fixed", "direct", "script", "prior", "grasp", "transport", "shuffle", "full"))
        self.assertEqual(PANELS, tuple(RANGES))
        self.assertEqual(DESIGN["confirmation"]["bank"], "runs/stage7c/bank")
        keys = list(_keys(DESIGN))
        self.assertEqual(keys, [(p, t, i, s) for p, ids in RANGES.items()
                                for t, i, s in product(range(10), ids, (42, 137))])
        manifest = {_key(key): f"{j:064x}" for j, key in enumerate(keys)}
        setup = dict(arms=list(ARMS), lock="1"*64)
        audit = dict(ok=True, lock=setup["lock"], cases=N_CASES, scored=N_SCORED,
                     physical=N_CASES, reuse=N_SCORED-N_CASES, unique_queries=1,
                     steps=280*N_CASES, case_sha256=manifest)
        self.assertEqual(_proof(DESIGN, dict(arms=list(ARMS)), setup["lock"], setup, audit), ARMS)

    def test_complete_and_descriptive_controls(self):
        rows = grid()
        for row in rows:
            if row["panel"] not in ("clean", "delay"):
                row["success"] = row["arm"] != "full"
            elif row["arm"] == "prior":
                row["success"] = True
        primary(rows, "full")[0]["success"] = False
        out = analyze(rows[::-1])
        self.assertTrue(out["passed"])
        self.assertEqual(out["alpha"], .00625)
        self.assertEqual(out["n_scored"], 38400)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        self.assertEqual(out["primary"]["n"], 3840)
        cmp = out["primary"]["comparisons"]
        self.assertEqual({k for k, c in cmp.items() if c["confirmatory"]},
                         {"full_minus_fixed", "full_minus_script", "full_minus_direct"})
        self.assertEqual(cmp["full_minus_prior"]["net"], -1)
        self.assertIn("direct_minus_fixed", cmp)
        for p, panel in out["panels"].items():
            self.assertEqual(panel["n"], 1920 if p in ("clean", "delay") else 320)
            self.assertTrue(panel["descriptive_only"])
            self.assertFalse(any(c["confirmatory"] for c in panel["comparisons"].values()))
        obj = out["panels"]["object"]
        self.assertEqual(len(obj["meshes"]), 5)
        c = obj["comparisons"]["full_minus_fixed"]
        self.assertEqual(set(c["mesh_net"].values()), {-64})
        self.assertFalse(set(c) & {"ci95_pp", "p_greater", "p_task"})

    def test_alpha_and_interval_per_control(self):
        for arm in ("fixed", "direct", "script"):
            with self.subTest(arm=arm):
                rows = grid()
                subset = primary(rows, arm)
                for count in (7, 8):
                    # Four wins from the same physical start contribute one random sign.
                    for r in subset:
                        r["success"] = not (r["task"] == r["init"] < count)
                    out = analyze(rows)
                    c = out["primary"]["comparisons"]["full_minus_" + arm]
                    self.assertEqual((c["net"], c["p_greater"]), (4*count, 2.**-count))
                    if count == 7:
                        self.only(out, arm+"_p")
                    else:
                        self.assertTrue(out["passed"])
                for r in subset:
                    r["success"] = r["task"] != 0
                self.only(analyze(rows), arm+"_interval")

    def test_stability(self):
        for arm in ("fixed", "script"):
            for gate, pred in (("both_seeds", lambda r: r["seed"] == 42),
                               ("both_blocks", lambda r: r["init"] % 2 == 0),
                               ("both_conditions", lambda r: r["panel"] == "delay")):
                with self.subTest(arm=arm, gate=gate):
                    rows = grid()
                    for r in primary(rows, arm):
                        r["success"] = pred(r)
                    if gate == "both_conditions":
                        self.assertTrue(analyze(rows)["passed"])
                        primary(rows, "full")[-1]["success"] = False
                    self.only(analyze(rows), arm+"_"+gate)
        rows = grid()
        for r in primary(rows, "direct"):
            r["success"] = r["seed"] == 42
        self.assertTrue(analyze(rows)["passed"])

    def test_historical_cutoff_and_grid(self):
        rows = grid()
        full = primary(rows, "full")
        for r in full[:60]:
            r["success"] = False
        self.only(analyze(rows), "above_historical")
        full[59]["success"] = True
        self.assertTrue(analyze(rows)["passed"])
        with self.assertRaises(ValueError):
            analyze(rows[:-1])
        for row in [rows[1], dict(rows[0], success=1), dict(rows[0], seed=42.),
                    dict(rows[0], init=96), dict(rows[0], panel="object")]:
            with self.assertRaises(ValueError):
                analyze([row]+rows[1:])


if __name__ == "__main__":
    unittest.main()
