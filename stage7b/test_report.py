"""Exercise the combined page with archived Stage 7 and exclusively synthetic 7B rows."""
from base64 import b64decode
from copy import deepcopy
import gzip
from itertools import product
import json
import re
import sys
import unittest

from stage7b import report, score


def archived_first():
    base = report.FIRST / "evidence"
    results, audit, fit = (json.loads((base / name).read_bytes())
                           for name in ("results.json", "audit.json", "fit.json"))
    rows = json.loads(gzip.decompress((base / "rows.json.gz").read_bytes()))
    diagnostics = json.loads((report.FIRST / "diagnostic_evidence/diagnostics.json").read_bytes())
    return report.first_report.render(results, audit, rows, fit, b"0000ftypdemo"), diagnostics


def synthetic(passed):
    def success(task, i, arm):
        if arm == "full":
            return i > 0 or task != 0
        if arm == "prior":
            return True
        if arm == "script" and not passed:
            return True
        return i >= (5 if arm == "fixed" else 3)
    rows = [dict(panel=p, task=t, init=i, seed=s, arm=a, success=success(t, i, a))
            for p, t, i, s, a in product(score.PANELS, score.TASKS, score.STARTS, score.SEEDS, score.ARMS)]
    result = score.analyze(rows)
    audit = dict(ok=True, cases=3840, scored=15360, physical=6000, reuse=9360, steps=780000)
    return result, audit, rows


class CombinedReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first, cls.diagnostic = archived_first()

    def test_studies_separate(self):
        for passed in (True, False):
            with self.subTest(passed=passed):
                result, audit, rows = synthetic(passed)
                self.assertEqual(result["passed"], passed)
                page = report.render(self.first, result, audit, rows, self.diagnostic)
                self.assertEqual(self.first.split("<script>")[1], page.split("<script>")[1])
                self.assertEqual(page.count("<script>"), 1)
                self.assertEqual(page.count("<video "), 1)
                self.assertIn(self.first.split("<video ")[1].split("</video>")[0], page)
                self.assertIn("第二轮通过" if passed else "第二轮未通过", page)
                self.assertIn("第二轮少成功 4 次", page)
                self.assertEqual("对居中搬运脚本，起点检验达到阈值" in page, not passed)
                self.assertIn("2,560", page)
                self.assertIn("3,840", page)
                self.assertIn("第一轮 · 超时", page)
                self.assertIn("其中 5 次没有持续抬升信号", page)
                raw = re.search('href="data:text/csv;charset=utf-8;base64,([^"]+)"', page)
                exported = b64decode(raw[1], validate=True).decode("ascii").splitlines()
                self.assertEqual(len(exported), 15361)
                self.assertEqual(exported[0], "panel,task,init,seed,arm,success")
                self.assertEqual(exported[1:], [",".join(map(str, (r["panel"], r["task"], r["init"],
                                                                r["seed"], r["arm"], int(r["success"]))))
                                                for r in rows])

    def test_reject_inconsistent(self):
        result, audit, rows = synthetic(True)
        wrong = deepcopy(self.diagnostic)
        wrong["comparisons"]["primary"]["timeout_counts"]["full"]["lift_without_approach"] += 1
        for args in [(result, dict(audit, ok=False), rows, self.diagnostic),
                     (result, dict(audit, scored=1), rows, self.diagnostic),
                     (dict(result, passed=False), audit, rows, self.diagnostic),
                     (result, audit, rows[:-1], self.diagnostic),
                     (result, audit, rows, wrong)]:
            with self.assertRaises(ValueError):
                report.render(self.first, *args)


if __name__ == "__main__":
    if sys.argv[1:] == ["--sample"]:
        page, diagnostic = archived_first()
        sys.stdout.buffer.write(report.render(page, *synthetic(False), diagnostic).encode("utf-8"))
    else:
        unittest.main()
