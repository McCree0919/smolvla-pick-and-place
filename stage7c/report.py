"""Self-contained three-study report. Never combine denominators between studies."""
from __future__ import annotations

import argparse
from base64 import b64encode
import gzip
import json
from pathlib import Path
import re

from stage7 import score as first
from stage7.objects import MESHES
from stage7b import score as second
from stage7c import score as third

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVIDENCE = HERE / "evidence"
VIDEO = ROOT / "runs/stage7c/confirm/demo.mp4"
TOTALS = (28160, 15360, 38400)
FIELDS = ("cases", "scored", "physical", "steps", "reuse", "unique_queries")
PILOT_ARMS = ("fixed", "direct", "script", "grasp", "raw", "prior", "full")
PARAMS = (0., .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)


def _require(value, reason):
    if not value:
        raise ValueError(reason)


def _json(data):
    return json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _read(path):
    return json.loads(path.read_bytes())


def load(folder):
    """Read one archived result, its physical audit and its complete logical grid."""
    return (_read(folder / "results.json"), _read(folder / "audit.json"),
            json.loads(gzip.decompress((folder / "rows.json.gz").read_bytes())))


def _study(index, result, audit, rows):
    _require(audit.get("ok") is True, "Incomplete trajectory audit")
    _require(len(rows) == TOTALS[index], "Incomplete score archive")
    if index == 0:
        scored = first.analyze(rows, third.ARMS, _read(ROOT / "stage7/protocol.json"))
    else:
        scored = (second if index == 1 else third).analyze(rows)
    _require(_json(result) == _json(scored), "Archived scores disagree with rescore")
    # The scorer enforces one plain boolean per arm and exact coverage.
    order = {arm: bit for bit, arm in enumerate(scored["arms"])}
    cases = {}
    for row in rows:
        key = (row["panel"], row["task"], row["init"], row["seed"])
        cases[key] = cases.get(key, 0) | (int(row["success"]) << order[row["arm"]])
    counts = {k: audit[k] for k in FIELDS}
    _require(all(type(v) is int and v >= 0 for v in counts.values())
             and counts["cases"] == len(cases) and counts["scored"] == len(rows)
             and counts["physical"] + counts["reuse"] == len(rows)
             and len(cases) <= counts["physical"] <= counts["steps"] <= 280 * counts["physical"]
             and 0 < counts["unique_queries"] <= counts["steps"]
             and re.fullmatch(r"[0-9a-f]{64}", audit["lock"]), "Audit counts or hash mismatch")
    return dict(result=scored, audit=counts, lock=audit["lock"],
                cases=[[*k, cases[k]] for k in sorted(cases)])


def _development(fit, pilot):
    required = {"n", "carry", "both", "selected_mm", "all_held_mm", "carry_brier"}
    _require(len(fit["train"]) == 320 and len(fit["calibration"]) == 80
             and tuple(m["weight"] for m in fit["grid"]) == PARAMS, "Unexpected calibration grid")
    def metrics(m):
        row = {field: m[field] for field in required}
        _require(row["n"] == 80 and 0 <= row["both"] <= row["carry"] <= 80 and
                 all(type(v) in (float, int) and v >= 0 for v in row.values()),
                 "Invalid development measure")
        return row
    choice = min((x for x in fit["grid"] if x["weight"] > 0),
                 key=lambda m: (-m["both"], -m["carry"], m["selected_mm"], m["weight"]))
    _require(choice == fit["selected"] and choice["weight"] == .2,
             "Calibration choice differs from study design")
    _require(pilot["development_only"] is True, "Only development pilot data permitted")
    table = pilot["table"]
    parts = {"clean": 60, "delay": 60, "random": 40}
    for panel, n in (("total", 160), *parts.items()):
        row = table[panel]
        hits, w = row["successes"], row["vs_raw"]
        _require(row["n"] == n and set(hits) == set(PILOT_ARMS)
                 and all(type(x) is int and 0 <= x <= n for x in hits.values())
                 and all(type(w[k]) is int and 0 <= w[k] <= n for k in ("wins", "losses"))
                 and w["wins"] - w["losses"] == hits["full"] - hits["raw"]
                 and w["wins"] <= min(hits["full"], n-hits["raw"])
                 and w["losses"] <= min(hits["raw"], n-hits["full"]), "Invalid development comparison")
    for field in ("successes", "vs_raw"):
        for key, total in table["total"][field].items():
            _require(total == sum(table[k][field][key] for k in parts), "Pilot total mismatch")
    return dict(raw=metrics(fit["raw"]), empirical=metrics(fit["empirical"]), selected=metrics(choice),
                weight=choice["weight"], pilot=table,
                grid=[dict(weight=m["weight"], **metrics(m)) for m in fit["grid"]])


def render(studies, fit, pilot, video: bytes) -> str:
    """Each study is a separate (results, audit, rows) tuple, in chronological order."""
    _require(len(studies) == 3, "Need three separate studies")
    _require(isinstance(video, bytes) and video[4:8] == b"ftyp", "Missing third-study MP4")
    data = dict(studies=[_study(i, *s) for i, s in enumerate(studies)],
                development=_development(fit, pilot), meshes=MESHES)
    template = (HERE / "dashboard.html").read_text(encoding="utf-8")
    _require(template.count("__DATA__") == template.count("__VIDEO__") == 1, "Broken template")
    return template.replace("__DATA__", _json(data).replace("<", r"\u003c")).replace(
        "__VIDEO__", b64encode(video).decode("ascii"))


def build():
    from stage7c import recheck
    confirmed = recheck.check()
    studies = [load(ROOT / name / "evidence") for name in ("stage7", "stage7b", "stage7c")]
    _require(_json(confirmed) == _json(studies[2][0]), "Third study changed after verification")
    return render(studies, _read(EVIDENCE / "fit.json"), _read(EVIDENCE / "pilot.json"), VIDEO.read_bytes())


def main():
    parser = argparse.ArgumentParser(description="验证三轮实验，制作离线报告")
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out
    if path.suffix.lower() != ".html":
        parser.error("请选择 HTML 输出文件")
    page = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(page)
    print(path)


if __name__ == "__main__":
    main()
