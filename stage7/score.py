"""Offline Stage 7 replication 1 scoring on a complete, audited logical grid.

This module reads no results files, trajectories, simulator or models. Its caller
must authenticate the frozen arm list and verify actual start identities,
trajectories, reused records and freeze hashes before accepting the statistical
decision. A boolean success alone cannot establish any of those facts.
"""
from collections import Counter
from hashlib import sha256
import json

import numpy as np

from stage7.objects import MESHES
from stage7.stats import contrast


# SHA256 of compact, sorted JSON for the entire registered replication 1 design.
# Changing the design requires a new, independently registered scorer.
PROTOCOL_SHA256 = "7bc7d2ff94e38b94d93af13da283e9c5c5300449d9a4d219b4c9c53ce56ca27c"
FIELDS = {"panel": str, "task": int, "init": int, "seed": int, "arm": str, "success": bool}


def _protocol(protocol):
    if type(protocol) is not dict:
        raise ValueError("Expected the replication 1 protocol dictionary")
    try:
        raw = json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (ValueError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError("Invalid protocol JSON") from error
    if sha256(raw).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Protocol differs from registered replication 1")
    design = json.loads(raw)
    if design != protocol:
        raise ValueError("Protocol requires ordinary JSON lists and dictionaries")
    return design


def _grid(rows, arms, design):
    """Validate strict identity and success types before any array conversion."""
    if (type(arms) is not tuple or not arms
            or any(type(a) is not str or not a or a != a.strip() for a in arms)
            or len(set(arms)) != len(arms) or not {"full", "fixed", "direct"} <= set(arms)):
        raise ValueError("Expected unique frozen arm names including full, fixed and direct")
    if type(rows) is not list or not rows:
        raise ValueError("Expected nonempty list of scored rows")
    ranges = design["confirmation"]["rows_inclusive"]
    seeds = {seed: i for i, seed in enumerate(design["paired"]["seeds"])}
    tasks = design["paired"]["tasks"]
    grids = {panel: {arm: np.zeros((len(tasks), end-start+1, len(seeds), 1), dtype=bool)
                     for arm in arms} for panel, (start, end) in ranges.items()}
    expected = sum(arr.size for grid in grids.values() for arr in grid.values())
    if len(rows) != expected:
        raise ValueError(f"Expected exactly {expected} scored rows, got {len(rows)}")
    seen = set()
    for index, row in enumerate(rows):
        if type(row) is not dict:
            raise ValueError(f"Row {index} must be a dictionary")
        for field, kind in FIELDS.items():
            if field not in row or type(row[field]) is not kind:
                raise ValueError(f"Row {index} requires plain {kind.__name__} {field}")
        key = panel, task, init, seed, arm = tuple(row[k] for k in ("panel", "task", "init", "seed", "arm"))
        if panel not in grids or task not in tasks or seed not in seeds or arm not in grids[panel]:
            raise ValueError(f"Unexpected confirmation case {key!r}")
        start, end = ranges[panel]
        if not start <= init <= end:
            raise ValueError(f"Invalid global start index {key!r}")
        if key in seen:
            raise ValueError(f"Duplicate confirmation case {key!r}")
        seen.add(key)
        grids[panel][arm][task, init-start, seeds[seed], 0] = row["success"]
    # The exact cardinality and uniqueness of a subset of the design imply a full grid.
    return grids


def _table(grid):
    table = {}
    for name, arr in grid.items():
        n, hits = int(arr.size), int(np.count_nonzero(arr))
        table[name] = dict(n=n, success=hits, failures=n-hits, rate=hits/n, pct=100*hits/n)
    return table


def _object_contrast(a, b, groups):
    """Descriptive differences only. Two scenes per mesh are not ten new assets."""
    diff = a.astype(np.int8) - b.astype(np.int8)
    n, net = int(diff.size), int(diff.sum())
    return dict(
        n=n, success=int(a.sum()), base_success=int(b.sum()),
        wins=int(np.count_nonzero(diff > 0)), losses=int(np.count_nonzero(diff < 0)),
        net=net, pp=100*net/n, seed_net=diff.sum(axis=(0, 1, 3)).tolist(),
        block_net=[int(diff[:, i::2].sum()) for i in (0, 1)],
        condition_net=[net],
        mesh_net={name: int(diff[slots].sum()) for name, slots in groups.items()},
    )


def _summary(grid, *, primary=False, objects=False):
    comparisons = {}
    result = dict(n=int(grid["full"].size), arms=_table(grid), comparisons=comparisons,
                  descriptive_only=not primary)
    if objects:
        if len(MESHES) != 10 or len(set(MESHES)) != 5 or set(Counter(MESHES).values()) != {2}:
            raise ValueError("Expected five distinct meshes, each in two scene slots")
        groups = {key: [i for i, value in enumerate(MESHES) if value == key] for key in sorted(set(MESHES))}
        result["meshes"] = {
            key: dict(slots=slots, arms=_table({arm: x[slots] for arm, x in grid.items()}))
            for key, slots in groups.items()
        }
    pairs = [("full", other) for other in grid if other != "full"] + [("direct", "fixed")]
    for arm, other in pairs:
        a, b = grid[arm], grid[other]
        if objects:
            record = _object_contrast(a, b, groups)
        else:
            record = contrast(a, b)
        # Only the two predeclared joint primary requirements can affect the decision.
        record["confirmatory"] = primary and arm == "full" and other in ("fixed", "direct")
        comparisons[f"{arm}_minus_{other}"] = record
    return result


def analyze(rows: list[dict], arms: tuple[str, ...], protocol: dict) -> dict:
    """Validate and score a frozen replication 1 grid, without intermediate looks.

    `passed` is conditional on the caller's independent physical and provenance
    audit. The primary contains clean and delay, joined on task / global start /
    seed, in that order. Each of the five panels is also reported separately.
    Rates are fractions, pct values are percentages and pp values are percentage
    points. Secondary and ablation contrasts cannot rescue a failed gate.
    """
    design = _protocol(protocol)
    grids = _grid(rows, arms, design)
    study = design["confirmation"]
    order = study["primary"] + study["secondary"]
    panels = {name: _summary(grids[name], objects=name == "object") for name in order}
    paired = {arm: np.concatenate([grids[name][arm] for name in study["primary"]], axis=3)
              for arm in arms}
    primary = _summary(paired, primary=True)
    fixed = primary["comparisons"]["full_minus_fixed"]
    direct = primary["comparisons"]["full_minus_direct"]
    alpha = design["inference"]["alpha"]
    gates = dict(
        complete_grid=True,
        above_historical=fixed["success"] * 960 > 945 * fixed["n"],
        both_seeds=all(x > 0 for x in fixed["seed_net"]),
        both_blocks=all(x > 0 for x in fixed["block_net"]),
        both_conditions=all(x >= 0 for x in fixed["condition_net"]),
        fixed_p=fixed["p_greater"] <= alpha,
        fixed_interval=fixed["ci95_pp"][0] > 0,
        direct_p=direct["p_greater"] <= alpha,
        direct_interval=direct["ci95_pp"][0] > 0,
    )
    return dict(
        passed=all(gates.values()), gates=gates, primary=primary, panels=panels,
        protocol_sha256=PROTOCOL_SHA256, bank=study["bank"], alpha=alpha,
        arms=list(arms), seeds=design["paired"]["seeds"], conditions=study["primary"],
        n_scored=len(rows), requires_external_audit=True,
    )
