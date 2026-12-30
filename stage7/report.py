"""Build an offline dashboard only from a complete audited Stage 7 study.

No policy imports or simulator runs. The CLI checks case receipts against the
audit and re-scores the full matched grid. It does not replace trajectory audit.
"""
from __future__ import annotations

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import re

from stage7.objects import MESHES
from stage7.score import analyze

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "runs/stage7"
ARMS = ("fixed", "direct", "script", "prior", "grasp", "transport", "shuffle", "full")


def _require(test, what):
    if not test:
        raise ValueError(what)


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _read(path):
    return json.loads(path.read_bytes())


def _data(results, audit, rows, fit):
    _require(audit.get("ok") is True, "Missing successful trajectory audit")
    scores = analyze(rows, ARMS, _read(HERE / "protocol.json"))
    _require(_json(scores) == _json(results), "Full-grid rescore mismatch")
    # A compact byte per case records all eight successes, including ties.
    cases = {}
    for r in rows:
        key = tuple(r[k] for k in ("panel", "task", "init", "seed"))
        cases[key] = cases.get(key, 0) | (int(r["success"]) << ARMS.index(r["arm"]))
    n = len(cases)
    counts = {k: audit[k] for k in ("cases", "scored", "physical", "reuse", "steps", "unique_queries")}
    _require(all(type(v) is int and v >= 0 for v in counts.values())
             and counts["scored"] == len(rows) and counts["cases"] == n
             and counts["physical"] + counts["reuse"] == len(rows)
             and n <= counts["physical"] <= counts["steps"] <= 280 * counts["physical"]
             and 0 < counts["unique_queries"] <= counts["steps"], "Incomplete audit counts")
    _require(re.fullmatch("[a-f0-9]{64}", audit["lock"]) and
             re.fullmatch("[a-f0-9]{64}", fit["model_sha256"]), "Missing evidence hash")
    validation = fit["validation"]
    _require(validation["prefixes"] == len(fit["validation_rows"]) and
             len(fit["train_rows"]) + validation["prefixes"] + len(fit["skips"]) == 400,
             "Inconsistent development split")
    development = dict(train=len(fit["train_rows"]), validation=validation["prefixes"],
                       skips=len(fit["skips"]), parameters=fit["fit"]["parameters"],
                       ensemble=fit["ensemble"], updates=fit["updates"],
                       errors=[validation[k]["attached_mm"]
                               for k in ("model", "prior", "scrambled", "no_action")])
    _require(all(type(v) in (int, float) and v >= 0
                 for v in (*development["errors"], *list(development.values())[:-1])),
             "Invalid training summary")
    return dict(results=scores, audit=counts, lock=audit["lock"], model=fit["model_sha256"],
                fit=development, meshes=MESHES, cases=[[*key, cases[key]] for key in sorted(cases)])


def render(results: dict, audit: dict, rows: list, fit: dict, video: bytes | None = None) -> str:
    data = _data(results, audit, rows, fit)
    media = ""
    if video is not None:
        _require(isinstance(video, bytes) and video[4:8] == b"ftyp", "Expected MP4")
        media = ('<section id="demo"><h2>同一起点的动作回放</h2>'
                 '<p>演示从已计分的仿真中选取。完整结论依据全部配对案例。</p>'
                 '<video controls playsinline preload="metadata" aria-label="配对仿真回放" '
                 'src="data:video/mp4;base64,' + b64encode(video).decode("ascii") +
                 '">请用支持视频播放的浏览器打开本页。</video></section>')
    template = (HERE / "dashboard.html").read_text(encoding="utf-8")
    _require(template.count("__DATA__") == template.count("__VIDEO__") == 1, "Invalid dashboard")
    return template.replace("__DATA__", _json(data).replace("<", r"\u003c")).replace("__VIDEO__", media)


def _receipts(run: Path, audit, rows, lock_path: Path):
    """Bind each CSV row to its per-case record and the audited lock."""
    folder = run / "confirm"
    lockbytes = lock_path.read_bytes()
    frozen = json.loads(lockbytes)
    _require(sha256(lockbytes).hexdigest() == audit["lock"] and set(frozen["arms"]) == set(ARMS)
             and _read(folder / "setup.json") == dict(arms=list(ARMS), lock=audit["lock"]),
             "Candidate / audit lock mismatch")
    for label, file in (("runs/stage7/fit.json", run / "fit.json"),
                        ("stage7/protocol.json", HERE / "protocol.json")):
        _require(frozen["files"][label] == sha256(file.read_bytes()).hexdigest(), "Changed " + label)
    cases = {}
    for row in rows:
        key = tuple(row[k] for k in ("panel", "task", "init", "seed"))
        cases.setdefault(key, {})[row["arm"]] = row["success"]
    hashes = audit["case_sha256"]
    _require(len(hashes) == len(cases), "Missing case receipts")
    for (panel, t, i, s), observed in cases.items():
        raw = (folder / panel / "cases" / f"t{t}_i{i}_s{s}.json").read_bytes()
        _require(sha256(raw).hexdigest() == hashes[f"{panel}/{t}/{i}/{s}"], "Changed case receipt")
        r = json.loads(raw)
        _require((r["panel"], r["task"], r["init"], r["seed"], r["lock"])
                 == (panel, t, i, s, audit["lock"]) and
                 _json({a: v["success"] for a, v in r["arms"].items()}) == _json(observed),
                 "Receipt / scored row mismatch")


def build(run: Path = RUN, lock: Path = HERE / "candidate.json") -> str:
    folder = run / "confirm"
    audit = _read(folder / "audit.json")
    _require(audit.get("ok") is True, "Audit required")
    results = _read(folder / "results.json")
    rows = _read(folder / "rows.json")
    fit = _read(run / "fit.json")
    video = folder / "demo.mp4"
    page = render(results, audit, rows, fit, video.read_bytes() if video.exists() else None)
    _receipts(run, audit, rows, lock)
    return page


def main():
    parser = argparse.ArgumentParser(description="复算完整配对结果并生成本地交互报告")
    parser.add_argument("--out", type=Path, default=RUN / "confirm/dashboard.html")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".html":
        parser.error("输出必须是 HTML 文件")
    page = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        out.write(page)
    print(args.out)


if __name__ == "__main__":
    main()
