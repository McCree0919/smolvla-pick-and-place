"""Paired, descriptive Stage 8 analysis. Python 3.14, standard library only.

Example: python -B stage8_score.py input.csv report.json --inits 112:127
Ranges include both endpoints. CSV must contain task,init,seed,arm,success.
A layout is (task,init). Its seeds are kept together for all resampling.
"""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path


TASKS = (3, 6, 9, 7)
GROUPS = {**{f"t{t}": (t,) for t in TASKS}, "lemon": (3, 6),
          "cereal": (9, 7), "problem": (3, 9), "all": TASKS}
ARMS = ("base", "height", "path")
FIELDS = ("task", "init", "seed", "arm", "success")


def indices(value):
    """Parse a nonempty, duplicate-free list of IDs or inclusive ranges."""
    ids = []
    for part in value.split(","):
        first, sep, last = part.partition(":")
        lo, hi = int(first), int(last) if sep else int(first)
        if not 0 <= lo <= hi:
            raise ValueError(f"Invalid range: {part}")
        ids.extend(range(lo, hi + 1))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"Empty or overlapping indices: {value}")
    return tuple(sorted(ids))


def grid(content, seeds, inits=None):
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or not set(FIELDS).issubset(fields):
        raise ValueError(f"Expected unique column names including {FIELDS}")
    records = {}
    for row in reader:
        if None in row or any(row[k] is None for k in FIELDS):
            raise ValueError(f"Malformed CSV row at line {reader.line_num}")
        try:
            task, init, seed = (int(row[k]) for k in FIELDS[:3])
        except ValueError as err:
            raise ValueError(f"Invalid numeric ID at line {reader.line_num}") from err
        arm, hit = row["arm"].strip(), row["success"].strip()
        key = (task, init, seed, arm)
        if task not in TASKS or init < 0 or seed not in seeds or arm not in ARMS:
            raise ValueError(f"Unexpected key at line {reader.line_num}: {key}")
        if hit not in ("0", "1"):
            raise ValueError(f"Expected 0 or 1 at line {reader.line_num}: {hit!r}")
        if key in records:
            raise ValueError(f"Duplicate key: {key}")
        records[key] = int(hit)

    if not records:
        raise ValueError("Empty data")
    arms = ARMS if any(k[3] == "path" for k in records) else ARMS[:2]
    observed = {k[1] for k in records}
    if inits is None:
        inits = tuple(sorted(observed))
    if observed - set(inits):
        raise ValueError(f"Unexpected layout IDs: {sorted(observed - set(inits))}")
    for t in TASKS:
        for i in inits:
            for s in seeds:
                for a in arms:
                    if (t, i, s, a) not in records:
                        raise ValueError(f"Missing key: {(t, i, s, a)}")
    return records, inits, arms


def convolve(a, b):
    """Integer multiplicities preserve exact tail probabilities and quantiles."""
    out = {}
    for x, m in a.items():
        for y, n in b.items():
            out[x + y] = out.get(x + y, 0) + m * n
    return out


def paired_stats(by_task, n):
    """Exact layout exchange and stratified empirical bootstrap of the net."""
    null, boot = {0: 1}, {0: 1}
    observed = 0
    for deltas in by_task.values():
        population = Counter(deltas)
        for delta in deltas:
            observed += delta
            if delta:
                null = convolve(null, {delta: 1, -delta: 1})
            # One draw from this task's layouts for each original layout.
            boot = convolve(boot, population)
    greater = sum(m for x, m in null.items() if x >= observed)
    total = sum(boot.values())
    lo = hi = None
    cumulative = 0
    for x, m in sorted(boot.items()):
        cumulative += m
        if lo is None and 40 * cumulative >= total:
            lo = x
        if 40 * cumulative >= 39 * total:
            hi = x
            break
    return greater / sum(null.values()), [100 * lo / n, 100 * hi / n]


def group(records, tasks, inits, seeds, arms):
    cases = [(t, i, s) for t in tasks for i in inits for s in seeds]
    n = len(cases)
    counts = {a: sum(records[k + (a,)] for k in cases) for a in arms}
    rates = {a: {"success": v, "failures": n - v, "n": n, "pct": 100 * v / n}
             for a, v in counts.items()}
    contrasts = {}
    for new, old in (("height", "base"), ("path", "height"), ("path", "base")):
        if new not in arms:
            continue
        delta = {k: records[k + (new,)] - records[k + (old,)] for k in cases}
        by_task = {t: [sum(delta[t, i, s] for s in seeds) for i in inits] for t in tasks}
        wins, losses = sum(d > 0 for d in delta.values()), sum(d < 0 for d in delta.values())
        net = wins - losses
        prob, ci = paired_stats(by_task, n)
        contrasts[f"{new}_minus_{old}"] = {
            "wins": wins, "losses": losses, "ties": n - wins - losses,
            "net": net, "pp": 100 * net / n, "p_greater": prob, "ci95_pp": ci,
            "seed_net": {str(s): sum(delta[t, i, s] for t in tasks for i in inits)
                         for s in seeds},
            "task_net": {str(t): sum(v) for t, v in by_task.items()},
            "layout_net": {str(t): v for t, v in by_task.items()},
        }
    return {"tasks": tasks, "n": n, "layouts": len(tasks) * len(inits),
            "arms": rates, "comparisons": contrasts}


def analyze(content, seeds=(42, 137), inits=None):
    specified = inits is not None
    records, inits, arms = grid(content, seeds, inits)
    return {
        "descriptive_only": True, "input_sha256": hashlib.sha256(content).hexdigest(),
        "n_scored": len(records), "arms": arms, "seeds": seeds, "inits": inits,
        "inits_explicit": specified,
        "methods": {
            "pair": "Same task, init and seed. Positive differences favor the first arm.",
            "layout_net": "One net count per layout in inits order, summed over seeds.",
            "p_greater": "Exact one-sided paired label exchange by layout, inclusive upper tail.",
            "ci95_pp": "Percentile interval in percentage points. Exact discrete bootstrap "
                       "of layouts within each task with original sample sizes and seeds together. "
                       "Quantiles use the inverse CDF at 0.025 and 0.975.",
            "scope": "Descriptive only, unadjusted comparisons conditional on these tasks. "
                     "Uniform layout changes can give degenerate bootstrap intervals.",
        },
        "groups": {k: group(records, ts, inits, seeds, arms) for k, ts in GROUPS.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("1", "2"), help="Require exactly base,height "
                        "(1) or base,height,path (2). Default infers stage from arm labels.")
    parser.add_argument("--seeds", default="42,137", type=indices)
    parser.add_argument("--inits", type=indices,
                        help="Expected IDs for every task, e.g. 112:127. Default is the union "
                             "of observed IDs, which cannot detect globally absent IDs.")
    args = parser.parse_args()
    try:
        report = analyze(args.input.read_bytes(), args.seeds, args.inits)
        if args.stage and report["arms"] != ARMS[:1 + int(args.stage)]:
            raise ValueError(f"Unexpected arm set for stage {args.stage}: {report['arms']}")
        data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
        if args.output.exists():
            if args.output.read_bytes() != data:
                raise ValueError(f"Refusing to replace a different file: {args.output}")
        else:
            with args.output.open("xb") as f:
                f.write(data)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print("Verified", report["n_scored"], "scores in", len(report["groups"]), "views.")


if __name__ == "__main__":
    main()
