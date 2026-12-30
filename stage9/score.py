"""Stage 9 descriptive, paired analysis. Standard library only.

analyze(csv_bytes, ("object",), range(10), range(16), ("base", "placement"))
Each key is (panel, task, init, seed, arm). All axes are supplied independently
of the observed CSV so even entire missing groups are detected. Results remain
separate for each panel, even when they share physical starts.
"""
import csv
import hashlib
import io
import itertools
import operator
from collections import Counter


# stage7/objects.py, in the original LIBERO-Object task order.
MESHES = ("can", "bread", "bottle", "lemon", "bottle",
          "can", "lemon", "cereal", "bread", "cereal")
PANELS = ("object", "clean", "delay")
FIELDS = ("panel", "task", "init", "seed", "arm", "success")


def _axis(values, name, numeric=False):
    if isinstance(values, str):
        values = [values]
    if isinstance(values, (set, frozenset)):
        raise ValueError(f"{name} must be ordered")
    values = list(values)
    if numeric:
        if any(isinstance(x, bool) for x in values):
            raise ValueError(f"Boolean {name} index")
        try:
            values = [operator.index(x) for x in values]
        except TypeError as exc:
            raise ValueError(f"Expected integers for {name}") from exc
        if any(x < 0 for x in values):
            raise ValueError(f"Negative {name} index")
    elif any(not isinstance(x, str) or not x or x.strip() != x for x in values):
        raise ValueError(f"Invalid {name} label")
    if not values or len(values) != len(set(values)):
        raise ValueError(f"Empty or duplicated {name} axis")
    return values


def _read(content, axes):
    allowed = [set(values) for values in axes]
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""),
                            strict=True)
    records = {}
    try:
        fields = reader.fieldnames or []
        if (any(not x.strip() for x in fields) or len(set(fields)) != len(fields)
                or not set(FIELDS).issubset(fields)):
            raise ValueError(f"Expected unique headers including {FIELDS}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed record at line {reader.line_num}")
            ids = [row[name] for name in ("task", "init", "seed")]
            if not all(v.isascii() and v.isdecimal() for v in ids):
                raise ValueError(f"Invalid task/init/seed at line {reader.line_num}")
            key = (row["panel"], *map(int, ids), row["arm"])
            if any(x not in axis for x, axis in zip(key, allowed)):
                raise ValueError(f"Unexpected key {key}")
            if key in records:
                raise ValueError(f"Duplicate key {key}")
            if row["success"] not in ("0", "1"):
                raise ValueError(f"Expected success 0 or 1 at {key}")
            records[key] = int(row["success"])
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV at line {reader.line_num}") from exc
    for key in itertools.product(*axes):
        if key not in records:
            raise ValueError(f"Missing key {key}")
    return records


def _convolve(a, b):
    out = {}
    for x, m in a.items():
        for y, n in b.items():
            out[x+y] = out.get(x+y, 0) + m*n
    return out


def _paired(by_task, n):
    """Integer convolutions keep exact multiplicities until final display."""
    observed = 0
    null, boot = {0: 1}, {0: 1}
    for changes in by_task.values():
        counts = Counter(changes)
        for delta in changes:
            observed += delta
            # For a zero-net layout both exchanges give zero. Drop that common
            # factor from the numerator and denominator of the tail probability.
            if delta:
                null = _convolve(null, {delta: 1, -delta: 1})
            # Draw the original number of layouts within each task.
            boot = _convolve(boot, counts)
    tail = sum(w for k, w in null.items() if k >= observed)
    total = sum(boot.values())
    low = high = None
    cumulative = 0
    for x, count in sorted(boot.items()):
        cumulative += count
        if low is None and 40*cumulative >= total:
            low = x
        if 40*cumulative >= 39*total:
            high = x
            break
    return tail / sum(null.values()), [100*low/n, 100*high/n]


def _group(records, panel, tasks, inits, seeds, arms):
    keys = list(itertools.product(tasks, inits, seeds))
    n = len(keys)
    outcomes = {a: {k: records[(panel, *k, a)] for k in keys} for a in arms}
    rates = {}
    for a, values in outcomes.items():
        count = sum(values.values())
        rates[a] = {"success": count, "failures": n-count, "n": n, "pct": 100*count/n}
    comparisons = {}
    for old, new in itertools.combinations(arms, 2):
        changes = {k: outcomes[new][k]-outcomes[old][k] for k in keys}
        by_task = {str(t): [sum(changes[t, i, s] for s in seeds) for i in inits]
                   for t in tasks}
        wins = sum(d == 1 for d in changes.values())
        losses = sum(d == -1 for d in changes.values())
        p, ci = _paired(by_task, n)
        name = f"{new}_minus_{old}"
        if name in comparisons:
            raise ValueError(f"Ambiguous contrast name {name}")
        comparisons[name] = {
            "wins": wins, "losses": losses, "ties": n-wins-losses,
            "net": wins-losses, "pp": 100*(wins-losses)/n,
            "p_greater": p, "ci95_pp": ci,
            "seed_net": {str(s): sum(changes[t, i, s] for t in tasks for i in inits)
                         for s in seeds},
            "task_net": {k: sum(v) for k, v in by_task.items()},
            "layout_net": by_task,
        }
    return {"tasks": tasks, "n": n, "layouts": len(tasks)*len(inits),
            "arms": rates, "comparisons": comparisons}


def analyze(content: bytes, panels, tasks, inits, arms, seeds=(42, 137)):
    """Return a JSON-compatible dict. Axes include only the intended experiment.

    The order of arms defines the direction of every contrast (later minus
    earlier). Only tasks and meshes represented by this design have groups.
    """
    panels = _axis(panels, "panel")
    tasks = _axis(tasks, "task", numeric=True)
    inits = _axis(inits, "init", numeric=True)
    seeds = _axis(seeds, "seed", numeric=True)
    arms = _axis(arms, "arm")
    if set(panels)-set(PANELS) or max(tasks) >= len(MESHES):
        raise ValueError("Unsupported panel or task")
    records = _read(content, (panels, tasks, inits, seeds, arms))
    views = {}
    for panel in panels:
        scopes = {"all": tasks, **{f"t{t}": [t] for t in tasks}}
        if panel == "object":
            for t in tasks:
                scopes.setdefault(MESHES[t], []).append(t)
        groups = {name: _group(records, panel, subset, inits, seeds, arms)
                  for name, subset in scopes.items()}
        views[panel] = {"n_scored": groups["all"]["n"]*len(arms), "groups": groups}
    return {
        "descriptive_only": True, "input_sha256": hashlib.sha256(content).hexdigest(),
        "n_scored": len(records), "arms": arms, "tasks": tasks, "seeds": seeds,
        "inits": inits, "panels": views,
        "methods": {
            "pair": "Within panel, task, layout and seed. Later arm minus earlier arm.",
            "layout_net": "One net count per layout in inits order, summed over seeds.",
            "p_greater": "Exact one-sided label exchange by layout, inclusive upper tail.",
            "ci95_pp": "Exact empirical percentile bootstrap by layout within each task, "
                       "retaining seeds together. Inverse CDF at 0.025 and 0.975 in "
                       "percentage points. Constant differences can yield a point interval.",
            "scope": "Descriptive, conditional on these tasks. Comparisons are unadjusted. "
                     "Groups overlap and panels are separate.",
        }
    }
