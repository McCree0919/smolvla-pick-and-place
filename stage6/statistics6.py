"""Paired inference for the Stage 6 world model and three frozen comparators.

Run as python -S -m stage6.statistics6 RUN_DIRECTORY [--protocol FILE].
Requires only the standard library and the Stage 5 stats module.
Checks the log grid, not trajectories or cache equivalence.
"""
import argparse
import csv
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import re

from stage5.stats import summary_rows, task_interval, unique_fields


TASKS = tuple(range(10))
BLOCKS = {"A": (10, 15, 25, 31, 43), "B": (11, 16, 29, 39, 46)}
STARTS = tuple(sorted(BLOCKS["A"] + BLOCKS["B"]))
SEEDS = (42, 137)
ARMS = ("servo", "fixed", "prior", "wam")
CONDITIONS = ("final", "stress")
CONTRASTS = (("wam", "servo"), ("wam", "fixed"), ("wam", "prior"),
             ("fixed", "servo"), ("prior", "servo"), ("prior", "fixed"))
PRIMARY = "wam_minus_servo"
HISTORICAL = (39, 40)  # 234 successes / 240 Stage 5 servo rollouts


def _decode(raw):
    def reject(token):
        raise ValueError(f"nonfinite JSON number {token}")
    return json.loads(raw, object_pairs_hook=unique_fields, parse_constant=reject)


def _design(folder, protocol):
    if protocol is None:
        local = folder / "protocol.json"
        protocol = local if local.is_file() else Path(__file__).with_name("protocol.json")
    p = protocol if isinstance(protocol, dict) else _decode(Path(protocol).read_text(encoding="utf-8-sig"))
    if not isinstance(p, dict):
        raise ValueError("expected protocol object")

    def same(name, values, expected):
        if not isinstance(values, (tuple, list)) or len(values) != len(expected) or not all(
            type(x) is type(expected[0]) for x in values
        ) or set(values) != set(expected):
            raise ValueError(f"protocol {name} mismatch, expected {expected}")

    for name, expected in (("tasks", TASKS), ("starts", STARTS), ("seeds", SEEDS),
                           ("arms", ARMS), ("splits", CONDITIONS)):
        same(name, p.get(name), expected)
    if not isinstance(p.get("blocks"), dict) or set(p["blocks"]) != set(BLOCKS):
        raise ValueError("expected blocks A and B")
    for name, starts in BLOCKS.items():
        same(f"block {name}", p["blocks"][name], starts)
    for name, expected in (("primary", "wam"), ("reference", "servo"), ("ablation", "fixed")):
        if p.get(name) != expected:
            raise ValueError(f"protocol {name} must be {expected}")


def _check_reuse(rows):
    """Resolve each logical result to a directly executed arm of the same case."""
    for key, row in rows.items():
        if row.get("reuse") is None:
            continue
        seen = {key[-1]}
        source = row
        while source.get("reuse") is not None:
            donor = source["reuse"]
            if donor not in ARMS or donor in seen:
                raise ValueError(f"{key}: invalid or cyclic reuse donor {donor!r}")
            seen.add(donor)
            source = rows[(*key[:-1], donor)]
            for field in ("success", "steps", "queries", "initial_hash", "retries"):
                if source[field] != row[field]:
                    raise ValueError(f"{key}: reuse {field} mismatch with {donor}")


def read_logs(folder, protocol=None):
    """Reject incomplete grids and mismatched scenes, retaining shared trajectories."""
    folder = Path(folder)
    _design(folder, protocol)
    rows, images, sources = {}, {}, {}
    expected = set(product(TASKS, STARTS, SEEDS, ARMS))
    for condition in CONDITIONS:
        path = folder / condition / "rollouts.jsonl"
        raw = path.read_bytes()
        seen = set()
        for line_no, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
            try:
                row = _decode(line)
                if not isinstance(row, dict):
                    raise ValueError("expected rollout object")
                for name in ("task", "init", "seed", "steps", "queries", "retries"):
                    if type(row.get(name)) is not int:
                        raise ValueError(f"expected integer {name}")
                if not 1 <= row["queries"] <= row["steps"] <= 280:
                    raise ValueError("invalid queries or steps")
                if not 0 <= row["retries"] <= row["steps"]:
                    raise ValueError("invalid retries")
                if type(row.get("success")) is not bool:
                    raise ValueError("expected boolean success")
                if row.get("stress") is not (condition == "stress"):
                    raise ValueError("stress flag disagrees with condition")
                key = row["task"], row["init"], row["seed"], row.get("arm")
                if not isinstance(key[-1], str) or key not in expected:
                    raise ValueError(f"unexpected rollout {key}")
                if key in seen:
                    raise ValueError(f"duplicate rollout {key}")
                digest = row.get("initial_hash")
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError("invalid initial_hash")
                if images.setdefault(key[:2], digest) != digest:
                    raise ValueError(f"initial_hash mismatch for task/init {key[:2]}")
                seen.add(key)
                rows[(condition, *key)] = row
            except ValueError as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error
        missing = expected - seen
        if missing:
            raise ValueError(f"{path}: missing {len(missing)} rollouts, e.g. {min(missing)}")
        sources[condition] = dict(sha256=hashlib.sha256(raw).hexdigest(), rows=len(seen))
    _check_reuse(rows)
    return rows, sources


def summarize(rows, conditions, starts, seeds):
    """Equal numbers of matched cases per task. Reused arms count as paired outcomes."""
    keys = list(product(conditions, TASKS, starts, seeds))
    n = len(keys)
    metrics, comparisons = {}, {}
    for arm in ARMS:
        records = [rows[(*key, arm)] for key in keys]
        by_task = [0] * len(TASKS)
        for row in records:
            by_task[row["task"]] += row["success"]
        successes = sum(by_task)
        queries = sum(r["queries"] for r in records)
        steps = sum(r["steps"] for r in records)
        metrics[arm] = dict(n=n, successes=successes, success_rate=successes / n,
                            task_successes=by_task, ci95_pct=task_interval(by_task, n),
                            reused=sum(bool(r.get("reuse")) for r in records),
                            total_queries=queries, mean_queries=queries / n,
                            total_steps=steps, mean_steps=steps / n)
    for candidate, reference in CONTRASTS:
        a, b = metrics[candidate], metrics[reference]
        net = [x - y for x, y in zip(a["task_successes"], b["task_successes"])]
        both = sum(rows[(*k, candidate)]["success"] and rows[(*k, reference)]["success"] for k in keys)
        win, loss = a["successes"] - both, b["successes"] - both
        costs = {f"delta_{name}": a[name] - b[name] for name in
                 ("total_queries", "total_steps", "mean_queries", "mean_steps")}
        comparisons[f"{candidate}_minus_{reference}"] = dict(
            candidate=candidate, reference=reference, n_pairs=n, win=win, loss=loss,
            tie=n - win - loss, both_success=both, both_failure=n - win - loss - both,
            delta_pp=100 * (win - loss) / n, ci95_pp=task_interval(net, n),
            task_net=net, **costs,
        )
    return dict(arms=metrics, comparisons=comparisons)


def stability(groups):
    """Gate the primary comparison independently of the mechanism checks."""
    def net(group):
        pair = group["comparisons"][PRIMARY]
        return pair["win"] - pair["loss"]

    equal = groups["equal"]
    wam = equal["arms"]["wam"]
    num, den = HISTORICAL
    lower = equal["comparisons"][PRIMARY]["ci95_pp"][0]
    conditions = {c: net(groups[c]) for c in CONDITIONS}
    seeds = {s: net(subset) for s, subset in equal["by_seed"].items()}
    blocks = {b: net(subset) for b, subset in equal["by_block"].items()}
    checks = {
        "above_historical_97_5": den * wam["successes"] > num * wam["n"],
        "strict_gain_each_seed": min(seeds.values()) > 0,
        "strict_gain_each_block": min(blocks.values()) > 0,
        "nonnegative_each_condition": min(conditions.values()) >= 0,
        "positive_equal_ci95_lower": lower > 0,
    }
    return dict(comparison=PRIMARY, passed=all(checks.values()), checks=checks,
                condition_net=conditions, equal_seed_net=seeds, equal_block_net=blocks,
                equal_ci95_lower_pp=lower, absolute_rate_pct=100 * wam["successes"] / wam["n"],
                absolute_ci95_pct=wam["ci95_pct"])


def attribution(groups):
    """Secondary comparisons cannot alter the primary pass criterion."""
    contrasts = groups["equal"]["comparisons"]
    checks = {key: contrasts[key]["ci95_pp"][0] > 0
              for key in ("wam_minus_fixed", "wam_minus_prior")}
    return dict(positive_ci95_lower=checks, both_positive=all(checks.values()))


def analyze(folder, protocol=None):
    rows, sources = read_logs(folder, protocol)
    groups = {}
    for label, conditions in (("final", ("final",)), ("stress", ("stress",)), ("equal", CONDITIONS)):
        def stratify(starts):
            result = summarize(rows, conditions, starts, SEEDS)
            result["by_seed"] = {str(s): summarize(rows, conditions, starts, (s,)) for s in SEEDS}
            return result

        groups[label] = stratify(STARTS)
        groups[label]["by_block"] = {name: stratify(ids) for name, ids in BLOCKS.items()}
    design = dict(tasks=list(TASKS), starts=list(STARTS), seeds=list(SEEDS), arms=list(ARMS),
                  blocks={name: list(ids) for name, ids in BLOCKS.items()},
                  equal_weights={"final": .5, "stress": .5}, primary=PRIMARY,
                  historical_pct=97.5, historical_counts=[234, 240],
                  interval="Paired task-cluster percentile bootstrap, exact inverse CDF at 2.5% and 97.5%",
                  bootstrap_ordered_draws=len(TASKS)**len(TASKS))
    return dict(design=design, sources=sources, groups=groups, stability=stability(groups),
                attribution=attribution(groups))


def csv_bytes(result):
    stream = io.StringIO(newline="")
    rows = list(summary_rows(result))
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args(argv)
    try:
        result = analyze(args.folder, args.protocol)
        (args.folder / "summary.csv").write_bytes(csv_bytes(result))
        report = json.dumps(result, indent=2, allow_nan=False) + "\n"
        (args.folder / "results.json").write_bytes(report.encode("utf-8"))
        print(json.dumps({key: result[key] for key in ("stability", "attribution")}, indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
