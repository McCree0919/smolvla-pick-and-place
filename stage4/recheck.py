"""Recompute success and efficiency solely from the small Git evidence, no PyTorch required."""
import argparse
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path
from statistics import fmean

from stage4.analysis import analyze, compare, task_interval

HERE = Path(__file__).resolve().parent
LIVE = HERE.parent / "runs/stage4"
ARCHIVE = HERE / "evidence"
SPLITS = ("final", "stress", "holdout/final", "holdout/stress")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def costs(r):
    """Per-episode query differences with paired whole-task resampling."""
    result = {}
    for k in r["plan"]["arms"]:
        changes = [t[k]["mean_queries"]-t["fixed10"]["mean_queries"] for t in r["by_task"].values()]
        diffs = [p["arms"][k]["queries"]-p["arms"]["fixed10"]["queries"] for p in r["pairs"]]
        if abs(fmean(changes)-fmean(diffs)) > 1e-8:
            raise ValueError("Unbalanced pairs")
        result[k] = dict(mean_delta=fmean(diffs), ci=task_interval(changes),
                         fewer=sum(x < 0 for x in diffs), equal=sum(x == 0 for x in diffs),
                         more=sum(x > 0 for x in diffs))
    return result


def derive(directory, split):
    setup = read(directory / "setup.json")
    trial = "holdout" if split.startswith("holdout/") else "protocol"
    proto = read(HERE / f"{trial}.json")
    condition = proto["variants"][split.split("/")[-1]]
    for k in ("tasks", "seeds", "arms", "starts", "stress"):
        if setup[k] != (condition if k in condition else proto)[k]:
            raise ValueError(f"Mismatch with registered {k}")
    for name, digest in setup["files"].items():
        if name == "data/stats.json" and not (HERE.parent/name).exists():
            # Offline log analysis needs no upstream data. Full trace verification requires it.
            continue
        if sha(HERE.parent / name) != digest:
            raise ValueError(f"Recorded source differs from this checkout: {name}")
    r = analyze(directory, setup["tasks"], setup["starts"], setup["seeds"], setup["arms"],
                proto["reference"], proto["primary"])
    audit = read(directory / "audit.json")
    if (not audit["ok"] or audit["episodes"] != r["n_rows"] or audit["rollouts_sha256"] != r["sha256"]
            or audit["setup_sha256"] != sha(directory / "setup.json")):
        raise ValueError(f"Audit record mismatch in {split}")
    return r


def summaries(base):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["split", "arm", "successes", "episodes", "success_pct", "queries", "calls_per_episode",
                     "steps_per_episode", "retries", "p50_ms", "p95_ms", "wins_vs_fixed10", "losses_vs_fixed10",
                     "delta_pp", "ci_lower_pp", "ci_upper_pp", "query_change_pct", "delta_calls_per_episode",
                     "delta_calls_ci_lower", "delta_calls_ci_upper"])
    for split in SPLITS:
        d = base/split
        r = derive(d, split)
        stats = costs(r)
        v = r["arms"]["fixed10"]["total_queries"]
        for k, a in r["arms"].items():
            c = compare("fixed10", k, r["pairs"], r["arms"], r["by_task"])
            q = stats[k]
            values = [split, k, a["successes"], a["n"], a["success_rate"]*100, a["total_queries"],
                      a["mean_queries"], a["mean_steps"], a["total_retries"], a["p50_ms"], a["p95_ms"],
                      c["gain"], c["loss"], c["delta_pp"], *c["ci95_pp"], (a["total_queries"]/v-1)*100,
                      q["mean_delta"], *q["ci"]]
            writer.writerow([round(x, 4) if isinstance(x, float) else x for x in values])
        c = r["comparisons"][r["primary"]]
        print(split, r["n_rows"], r["primary"], "vs", r["reference"], "wins/losses", c["gain"], c["loss"])
    return buf.getvalue().encode("utf-8")


def manifest(base):
    return {p.relative_to(base).as_posix(): sha(p) for p in sorted(base.rglob("*"))
            if p.is_file() and p != base / "manifest.json"}


def export():
    # Use a new destination. Never replace the committed experiment.
    if ARCHIVE.exists():
        raise FileExistsError(ARCHIVE)
    files = ["world_v2/metrics.json"]
    for seed in (42, 137):
        files += [f"multi/s{seed}/step-3000/training.json", f"graph_equivalence_{seed}.json",
                  f"holdout/graph_equivalence_{seed}.json"]
    files += [f"clips/{p.name}" for p in sorted((LIVE/"clips").glob("*.json"))]
    for split in SPLITS:
        r = derive(LIVE/split, split)
        if r != read(LIVE/split/"report.json"):
            raise ValueError(f"Recomputed summary differs in {split}")
        files += [f"{split}/{f}" for f in ("setup.json", "rollouts.jsonl", "audit.json", "decisions.json", "policy_forecasts.json")]
    data = summaries(LIVE)
    for name in files:
        target = ARCHIVE/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(LIVE/name, target)
    (ARCHIVE/"summary.csv").write_bytes(data)
    (ARCHIVE/"manifest.json").write_bytes((json.dumps(manifest(ARCHIVE), indent=2)+"\n").encode())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    if parser.parse_args().export:
        export()
    if manifest(ARCHIVE) != read(ARCHIVE/"manifest.json"):
        raise ValueError("File list or evidence hash mismatch")
    if summaries(ARCHIVE) != (ARCHIVE/"summary.csv").read_bytes():
        raise ValueError("Summary does not match the evidence")
    print("Reproduced the summaries from the recorded logs. Model and trace checks require stage4.verify.")
