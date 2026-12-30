"""Report tests use only the first two archives and a synthetic third study."""
from copy import deepcopy
from itertools import product
import json
import sys
import unittest

from stage7c import report
from stage7c import score


def synthetic(passed):
    rows = []
    for p, (lo, hi) in score.DESIGN["confirmation"]["rows_inclusive"].items():
        for t, i, s, a in product(score.TASKS, range(lo, hi+1), score.SEEDS, score.ARMS):
            if a == "full":
                hit = i != 0 or t != 0
            elif a == "prior":
                hit = True
            elif a == "script" and not passed:
                hit = True
            else:
                hit = (i+t) % 10 != 0
            if p == "object":
                hit = bool((t + i + s + score.ARMS.index(a)) % 2)
            rows.append(dict(panel=p, task=t, init=i, seed=s, arm=a, success=hit))
    audit = dict(ok=True, cases=4800, scored=38400, physical=10000, steps=210000,
                 reuse=28400, unique_queries=1000, lock="f"*64)
    return score.analyze(rows), audit, rows


def development():
    metric = dict(n=80, both=63, carry=67, selected_mm=3.8, all_held_mm=4.1, carry_brier=.04)
    grid = [dict(metric, weight=w, both=(74 if w == .2 else 67), all_held_mm=10.5,
                 carry=76, selected_mm=8.5, carry_brier=.08) for w in report.PARAMS]
    fit = dict(train=[None]*320, calibration=[None]*80, raw=metric,
               empirical=dict(metric, all_held_mm=19.0), grid=grid, selected=grid[3])
    table = {}
    for name, n in (("total",160), ("clean",60), ("delay",60), ("random",40)):
        lost = int(name in ("total", "clean"))
        hits = dict.fromkeys(report.PILOT_ARMS, n)
        hits["full"] -= lost
        table[name] = dict(n=n, successes=hits, vs_raw=dict(wins=0, losses=lost))
    return fit, dict(development_only=True, table=table)


def fixture(passed=False):
    previous = [report.load(report.ROOT / name / "evidence") for name in ("stage7", "stage7b")]
    return [*previous, synthetic(passed)], *development(), b"0000ftypdemo"


class ReportTests(unittest.TestCase):
    def test_rounds(self):
        for passed in (False, True):
            with self.subTest(passed=passed):
                studies, fit, pilot, video = fixture(passed)
                page = report.render(studies, fit, pilot, video)
                self.assertNotIn("__DATA__", page)
                self.assertNotIn("__VIDEO__", page)
                self.assertEqual(page.count("data:video/mp4;base64,"), 1)
                self.assertNotIn("https://", page)
                data = json.JSONDecoder().raw_decode(page.split("const D=",1)[1])[0]
                self.assertEqual([s["result"]["passed"] for s in data["studies"]], [True,False,passed])
                self.assertEqual([s["result"]["primary"]["n"] for s in data["studies"]], [2560,3840,3840])
                self.assertEqual([len(s["cases"]) for s in data["studies"]], [3520,3840,4800])
                self.assertEqual(sum(s["result"]["n_scored"] for s in data["studies"]), 81920)
                self.assertEqual(data["development"]["pilot"]["total"]["successes"]["full"],159)
                for archive, (_, _, rows) in zip(data["studies"], studies):
                    arms = archive["result"]["arms"]
                    masks = {tuple(row[:4]): row[4] for row in archive["cases"]}
                    for row in rows:
                        key = tuple(row[x] for x in ("panel","task","init","seed"))
                        self.assertEqual((masks[key] >> arms.index(row["arm"])) & 1, row["success"])

    def test_reject_partial(self):
        studies, fit, pilot, video = fixture()
        third, audit, rows = studies[2]
        invalid = deepcopy(fit)
        invalid["selected"] = invalid["grid"][0]
        bad_pilot = deepcopy(pilot)
        bad_pilot["table"]["total"]["successes"]["full"] += 1
        def changed(r, a, x):
            return [*studies[:2], (r, a, x)]
        for args in [(studies[:2], fit, pilot, video),
                     (studies, fit, pilot, b"bad"),
                     (studies, invalid, pilot, video),
                     (studies, fit, bad_pilot, video),
                     (changed(third, dict(audit, ok=False), rows), fit, pilot, video),
                     (changed(third, audit, rows[:-1]), fit, pilot, video),
                     (changed(dict(third,passed=True), audit, rows), fit, pilot, video)]:
            with self.assertRaises(ValueError):
                report.render(*args)


if __name__ == "__main__":
    if sys.argv[1:] in (["--sample"], ["--passing"]):
        sys.stdout.buffer.write(report.render(*fixture(sys.argv[1] == "--passing")).encode("utf-8"))
    else:
        unittest.main()
