"""Paired statistics for the balanced stage-five study. Standard library only.

    python -m stage5.stats runs/stage5/confirm --arms heuristic hold guided servo

Every cell includes both conditions with equal weight in the "equal" group.
Resample whole tasks, preserving the matched actions of the four controllers,
the two seeds, every start and both conditions within each sampled task.
"""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re


TASKS = tuple(range(10))
BLOCKS = {"A": (14, 27, 32), "B": (19, 28, 35)}
STARTS = tuple(sorted(BLOCKS["A"] + BLOCKS["B"]))
SEEDS = (42, 137)
ARMS = ("heuristic", "hold", "guided", "servo")
CONDITIONS = ("final", "stress")
CONTRASTS = (("hold", "heuristic"), ("guided", "heuristic"), ("servo", "heuristic"),
             ("guided", "hold"), ("guided", "servo"))
PRIMARY = "guided_minus_heuristic"


def unique_fields(items):
    row = {}
    for name, value in items:
        if name in row:
            raise ValueError(f"duplicate JSON field {name}")
        row[name] = value
    return row


def read_logs(folder, arms=ARMS):
    if sorted(arms) != sorted(ARMS):
        raise ValueError(f"expected exactly these four arms: {ARMS}")
    rows, images, sources = {}, {}, {}
    expected = set(itertools.product(TASKS, STARTS, SEEDS, ARMS))
    for condition in CONDITIONS:
        path = folder / condition / "rollouts.jsonl"
        raw = path.read_bytes()
        seen = set()
        for line_no, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
            try:
                row = json.loads(line, object_pairs_hook=unique_fields)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                for field in ("task", "init", "seed", "steps", "queries"):
                    if type(row.get(field)) is not int:
                        raise ValueError(f"expected integer {field}")
                if not 1 <= row["queries"] <= row["steps"] <= 280:
                    raise ValueError("invalid queries or steps")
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
        sources[condition] = {"sha256": hashlib.sha256(raw).hexdigest(), "rows": len(seen)}
    return rows, sources


def task_interval(task_net, n_pairs):
    """Exact percentile bootstrap for equal-size clusters of paired binary outcomes.

    A draw contributes the selected task's integer win-minus-loss count. Convolve
    the count histogram N times to account for all N**N ordered draws with
    replacement. Empirical quantiles are inverse CDFs, with no normal approximation.
    """
    n = len(task_net)
    if not n or n_pairs <= 0 or n_pairs % n:
        raise ValueError("expected nonempty, equally weighted tasks")
    weights = Counter(task_net)
    mass = Counter({0: 1})
    for _ in range(n):
        updated = Counter()
        for subtotal, count in mass.items():
            for step, multiplicity in weights.items():
                updated[subtotal + step] += count * multiplicity
        mass = updated
    # The lower and upper ranks are ceil(N**N / 40) and ceil(39*N**N / 40).
    cumulative, bounds = 0, []
    for total, count in sorted(mass.items()):
        cumulative += count
        while len(bounds) < 2 and 40 * cumulative >= (1, 39)[len(bounds)] * n**n:
            bounds.append(100 * total / n_pairs)
    return bounds


def summarize(rows, conditions, starts, seeds, arms):
    keys = list(itertools.product(conditions, TASKS, starts, seeds))
    n = len(keys)
    metrics, comparisons = {}, {}
    for arm in arms:
        records = [rows[(*key, arm)] for key in keys]
        successes = sum(r["success"] for r in records)
        queries = sum(r["queries"] for r in records)
        steps = sum(r["steps"] for r in records)
        metrics[arm] = dict(n=n, successes=successes, success_rate=successes / n,
                            total_queries=queries, mean_queries=queries / n,
                            total_steps=steps, mean_steps=steps / n)
    for candidate, reference in CONTRASTS:
        net = [0] * len(TASKS)
        win = loss = both = 0
        for key in keys:
            hit = rows[(*key, candidate)]["success"]
            baseline = rows[(*key, reference)]["success"]
            win += hit and not baseline
            loss += baseline and not hit
            both += hit and baseline
            net[key[1]] += hit - baseline
        a, b = metrics[candidate], metrics[reference]
        costs = {f"delta_{field}": a[field] - b[field] for field in
                 ("total_queries", "total_steps", "mean_queries", "mean_steps")}
        comparisons[f"{candidate}_minus_{reference}"] = dict(
            candidate=candidate, reference=reference, n_pairs=n, win=win, loss=loss,
            tie=n - win - loss, both_success=both, both_failure=n - win - loss - both,
            delta_pp=100 * (win - loss) / n, ci95_pp=task_interval(net, n),
            task_net=net, **costs,
        )
    return {"arms": metrics, "comparisons": comparisons}


def stability(groups):
    """Apply all predeclared inequalities to guided minus heuristic only."""
    def net(group):
        comparison = group["comparisons"][PRIMARY]
        return comparison["win"] - comparison["loss"]

    totals = {c: net(groups[c]) for c in CONDITIONS}
    seeds = {f"{c}/{s}": net(groups[c]["by_seed"][str(s)]) for c in CONDITIONS for s in SEEDS}
    blocks = {f"{b}/{s}": net(groups["equal"]["by_block"][b]["by_seed"][str(s)])
              for b in BLOCKS for s in SEEDS}
    lower = groups["equal"]["comparisons"][PRIMARY]["ci95_pp"][0]
    checks = {
        "strict_gain_each_condition": min(totals.values()) > 0,
        "nonnegative_each_condition_seed": min(seeds.values()) >= 0,
        "strict_gain_each_equal_block_seed": min(blocks.values()) > 0,
        "positive_equal_ci95_lower": lower > 0,
    }
    return dict(comparison=PRIMARY, passed=all(checks.values()), checks=checks,
                condition_net=totals, condition_seed_net=seeds, equal_block_seed_net=blocks,
                equal_ci95_lower_pp=lower)


def analyze(folder, arms=ARMS):
    rows, sources = read_logs(Path(folder), arms)
    groups = {}
    for label, conditions in (("final", ("final",)), ("stress", ("stress",)), ("equal", CONDITIONS)):
        def stratify(starts):
            result = summarize(rows, conditions, starts, SEEDS, arms)
            result["by_seed"] = {str(s): summarize(rows, conditions, starts, (s,), arms) for s in SEEDS}
            return result

        groups[label] = stratify(STARTS)
        groups[label]["by_block"] = {name: stratify(ids) for name, ids in BLOCKS.items()}
    design = dict(tasks=TASKS, starts=STARTS, seeds=SEEDS, arms=arms, blocks=BLOCKS,
                  equal_weights={"final": .5, "stress": .5}, primary=PRIMARY,
                  interval="Paired task-cluster percentile bootstrap, exact inverse CDF at 2.5% and 97.5%",
                  bootstrap_ordered_draws=len(TASKS)**len(TASKS))
    return dict(design=design, sources=sources, groups=groups, stability=stability(groups))


def summary_rows(results):
    for condition, group in results["groups"].items():
        for block, subset in [("all", group), *group["by_block"].items()]:
            for seed, scope in [("all", subset), *subset["by_seed"].items()]:
                for comparison in scope["comparisons"].values():
                    a, b = comparison["candidate"], comparison["reference"]
                    m, ref = scope["arms"][a], scope["arms"][b]
                    yield dict(
                        condition=condition, block=block, seed=seed, candidate=a, reference=b,
                        n_pairs=comparison["n_pairs"], successes=m["successes"],
                        reference_successes=ref["successes"], win=comparison["win"], loss=comparison["loss"],
                        tie=comparison["tie"], delta_pp=comparison["delta_pp"],
                        ci95_low_pp=comparison["ci95_pp"][0], ci95_high_pp=comparison["ci95_pp"][1],
                        total_queries=m["total_queries"], reference_queries=ref["total_queries"],
                        delta_total_queries=comparison["delta_total_queries"], total_steps=m["total_steps"],
                        reference_steps=ref["total_steps"], delta_total_steps=comparison["delta_total_steps"],
                    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--arms", nargs="+", default=ARMS)
    args = parser.parse_args(argv)
    try:
        result = analyze(args.folder, args.arms)
        csv_rows = list(summary_rows(result))
        with (args.folder / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        (args.folder / "results.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(result["stability"], indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
