"""Paired inference for 240 independent native LIBERO-Object scene draws.

Run as python -S -m stage6c.statistics_c RUN_DIRECTORY [--protocol FILE].
A start is a local row index in the task's new bank. The two policy seeds,
two conditions and five arms must share exactly one initial observation.
"""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import re

from stage6.statistics6 import (CONDITIONS, PRIMARY, SEEDS, TASKS, _decode,
                                csv_bytes, stability, summary_rows, task_interval)
from stage6b.statistics_b import ARMS, CONTRASTS, _check_reuse, attribution, summarize


STARTS = tuple(range(24))
BLOCKS = {"A": STARTS[::2], "B": STARTS[1::2]}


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
    if len(set(images.values())) != len(TASKS) * len(STARTS):
        raise ValueError("duplicate initial observation across task/start pairs")
    _check_reuse(rows)
    return rows, sources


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
                  initial_observations=len(TASKS) * len(STARTS),
                  population="Fresh native reset states. Start IDs are local to this bank.",
                  interval="Paired task-cluster percentile bootstrap, exact inverse CDF at 2.5% and 97.5%",
                  bootstrap_ordered_draws=len(TASKS)**len(TASKS))
    return dict(design=design, sources=sources, groups=groups, stability=stability(groups),
                attribution=attribution(groups))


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
