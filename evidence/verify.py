"""Verify the published Stage 8-10 tables with Python's standard library."""
import argparse
import csv
import hashlib
import io
import itertools
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MESH = ("can", "bread", "bottle", "lemon", "bottle",
        "can", "lemon", "cereal", "bread", "cereal")
SEEDS = (42, 137)


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def encode(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def interval(deltas, n):
    """Exact empirical bootstrap within each task, drawing layouts with both seeds."""
    counts = {0: 1}
    for task in deltas:
        outcomes = Counter(task)
        for _ in task:
            updated = Counter()
            for val, weight in counts.items():
                for increment, multiplicity in outcomes.items():
                    updated[val + increment] += weight * multiplicity
            counts = updated
    total, cumulative, low = sum(counts.values()), 0, None
    for val, weight in sorted(counts.items()):
        cumulative += weight
        if low is None and 40 * cumulative >= total:
            low = val
        if 40 * cumulative >= 39 * total:
            return 100 * low / n, 100 * val / n


def read_panel(blob, stage, panel, tasks, inits, arms):
    rows = list(csv.DictReader(io.StringIO(blob.decode("utf-8")), strict=True))
    require(rows and encode(rows) == blob, f"Unexpected CSV format in {stage}/{panel}")
    expected = set(itertools.product(tasks, inits, SEEDS, arms))
    index = {}
    for row in rows:
        key = tuple(int(row[x]) for x in ("task", "init", "seed")) + (row["arm"],)
        require(key in expected and key not in index, f"Bad or repeated key {key}")
        require(row.get("panel", "object") == ("object" if panel == "focus" else panel),
                f"Wrong condition for {key}")
        require(row["success"] in ("0", "1") and row["reused"] in ("0", "1"),
                f"Invalid flag at {key}")
        hit, steps, reused = (int(row[k]) for k in ("success", "steps", "reused"))
        require(1 <= steps <= 280 and (hit or steps == 280), f"Invalid termination at {key}")
        index[key] = hit, steps, reused
    require(set(index) == expected, f"Missing cases in {stage}/{panel}")
    for key, (hit, steps, reused) in index.items():
        if reused:
            j = arms.index(key[-1])
            require(j > 0, f"Unexpected baseline reuse at {key}")
            parent = {"center": "place", "slow": "place", "both": "center"}.get(key[-1], arms[j-1])
            require(index[key[:3] + (parent,)][:2] == (hit, steps), f"Replay mismatch at {key}")
    return rows, index


def summarize(index, stage, panel, tasks, inits, arms, totals, comparisons):
    scopes = {"all": tasks}
    if panel in ("focus", "object"):
        for task in tasks:
            scopes.setdefault(MESH[task], []).append(task)
    scopes.update({f"t{t}": [t] for t in sorted(tasks)})
    for group, selected in scopes.items():
        keys = list(itertools.product(selected, inits, SEEDS))
        n = len(keys)
        hits = {}
        for arm in arms:
            hits[arm] = {k: index[k + (arm,)][0] for k in keys}
            wins = sum(hits[arm].values())
            reused = sum(index[k + (arm,)][2] for k in keys)
            totals.append(dict(stage=stage, panel=panel, group=group, arm=arm,
                               layouts=n//2, cases=n, successes=wins, failures=n-wins,
                               success_pct=100*wins/n, executions=n-reused, reused=reused))
        for old, new in itertools.combinations(arms, 2):
            diff = {k: hits[new][k] - hits[old][k] for k in keys}
            count = Counter(diff.values())
            by_task = [[sum(diff[t, i, s] for s in SEEDS) for i in inits] for t in selected]
            lo, hi = interval(by_task, n)
            comparisons.append(dict(stage=stage, panel=panel, group=group, baseline=old,
                                    candidate=new, cases=n, wins=count[1], losses=count[-1],
                                    ties=count[0], delta_pp=100*sum(diff.values())/n,
                                    low95_pp=lo, high95_pp=hi))


def tables(manifest):
    totals, comparisons = [], []
    for stage in (8, 9, 10):
        folder = HERE / f"stage{stage}"
        lock = (folder / "lock.json").read_bytes()
        require(sha(lock) == manifest["source_sha256"][f"runs/stage{stage}/lock.json"],
                f"Stage {stage} lock changed")
        protocol = json.loads(lock)["protocol"]
        require(protocol["policy_checkpoints"] == list(SEEDS), "Unexpected seed set")
        width = protocol["layouts_per_task"]
        for step, run in enumerate(protocol["run_ids"]):
            arms = protocol["paired_arm_ids"]
            if step == 0:
                arms = arms[1:3] if stage == 9 else arms[:2]
            elif stage == 9 and step == 1:
                arms = arms[1:]
            grid = [("focus", protocol["physical_tasks"], range(width))]
            if step == 2:
                native = range(2*width, 2*width + 16)
                grid = [("object", range(10), range(width, 2*width)),
                        ("clean", range(10), native), ("delay", range(10), native)]
            run_rows = []
            for panel, tasks, inits in grid:
                blob = (folder / f"{panel}.csv").read_bytes()
                if step == 0:  # B retains A verbatim in the same order.
                    raw = csv.DictReader(io.StringIO(blob.decode("utf-8")))
                    blob = encode([r for r in raw if r["arm"] in arms])
                condition = "object" if panel == "focus" else panel
                suffix = "rows.csv" if stage == 8 else f"{condition}/rows.csv"
                origin = f"runs/stage{stage}/{run}/{suffix}"
                require(sha(blob) == manifest["source_sha256"][origin], f"Changed source {origin}")
                rows, index = read_panel(blob, stage, panel, tasks, inits, arms)
                run_rows.extend(rows)
                if step:
                    summarize(index, stage, panel, tasks, inits, arms, totals, comparisons)
            audit = manifest["runs"][run]
            independent = [row for row in run_rows if row["reused"] == "0"]
            observed = (len(run_rows), len(independent), sum(int(r["steps"]) for r in independent))
            require(observed == (audit["scores"], audit["physical"], audit["steps"]),
                    f"Run counts differ in {run}")
            require(audit["reused"] == len(run_rows)-len(independent), f"Bad reuse count in {run}")
    return totals, comparisons


def verify_sources():
    checked = 0
    for n in (8, 9, 10):
        folder = f"stage{n}"
        lock = json.loads((HERE / folder / "lock.json").read_bytes())
        files = {k: v for k, v in lock["files"].items() if k.startswith(folder + "/")}
        paths = {p.relative_to(HERE.parent).as_posix()
                 for p in (HERE.parent / folder).iterdir() if p.suffix in (".py", ".json")}
        require(paths == set(files), f"Source list changed for {folder}")
        for path, digest in files.items():
            require(sha((HERE.parent / path).read_bytes()) == digest, f"Source mismatch at {path}")
        require(lock["protocol"] == json.loads((HERE.parent / folder / "protocol.json").read_bytes()),
                f"Protocol mismatch in {folder}")
        checked += len(files)
    print(f"PASS  {checked} frozen source and protocol files for stages 8-10")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Optional original workspace containing runs/")
    parser.add_argument("--sources", action="store_true", help="Also match stage 8-10 code to its locks")
    args = parser.parse_args()
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    totals, comparisons = tables(manifest)
    if args.sources:
        verify_sources()
    for name, rows in (("summary.csv", totals), ("contrasts.csv", comparisons)):
        require(encode(rows) == (HERE / name).read_bytes(), f"Recalculated {name} differs")
    if args.archive:
        folder = args.archive.resolve()
        for name, digest in manifest["source_sha256"].items():
            require(name.startswith("runs/stage") and ".." not in Path(name).parts,
                    "Unexpected archive path")
            require(sha((folder / name).read_bytes()) == digest, f"Archive mismatch at {name}")
    all_groups = [r for r in totals if r["group"] == "all"]
    for row in all_groups:
        print(f"{row['stage']:>2} {row['panel']:6} {row['arm']:8} "
              f"{row['successes']:>3}/{row['cases']:<3}  {row['success_pct']:>9.5f}%")
    scores = sum(r["cases"] for r in all_groups)
    live = sum(r["executions"] for r in all_groups)
    print(f"PASS  {scores:,} scores, {live:,} executions, {scores-live:,} reused trajectories")


if __name__ == "__main__":
    main()
