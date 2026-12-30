"""Scoring for the independent Stage 7B attribution study, after trajectory audit.

Each physical layout contributes all four combinations of seed and condition
as a single exchangeable cluster in the primary sign-flip tests. The two
required comparisons form a conjunction at the second study's allocated alpha.
The prior and individual conditions are descriptive. The external audit must
verify identities, provenance, control budgets and any trajectory reuse.
"""
import numpy as np

from stage7.stats import contrast


ARMS = ("fixed", "script", "prior", "full")
PANELS = ("clean", "delay")
SEEDS = (42, 137)
TASKS = range(10)
STARTS = range(96)
ALPHA = .0125
REQUIRED = ("fixed", "script")
N_CASES = len(TASKS) * len(STARTS) * len(SEEDS) * len(PANELS)
N_SCORED = N_CASES * len(ARMS)


def _grid(rows):
    """Convert a complete unordered list into task/start/seed/condition arrays."""
    if type(rows) is not list or len(rows) != N_SCORED:
        raise ValueError(f"Expected exactly {N_SCORED} arm outcomes")
    shape = len(TASKS), len(STARTS), len(SEEDS), len(PANELS)
    data = {name: np.zeros(shape, dtype=bool) for name in ARMS}
    seen = set()
    for idx, row in enumerate(rows):
        if type(row) is not dict:
            raise ValueError(f"Row {idx} is not a dictionary")
        for field, allowed, kind in (("panel", PANELS, str), ("task", TASKS, int),
                                     ("init", STARTS, int), ("seed", SEEDS, int),
                                     ("arm", ARMS, str)):
            value = row.get(field)
            if type(value) is not kind or value not in allowed:
                raise ValueError(f"Invalid {field} at row {idx}")
        if type(row.get("success")) is not bool:
            raise ValueError(f"Expected a plain boolean success at row {idx}")
        arm = row["arm"]
        index = row["task"], row["init"], SEEDS.index(row["seed"]), PANELS.index(row["panel"])
        key = (arm, *index)
        if key in seen:
            raise ValueError(f"Duplicate outcome at row {idx}")
        seen.add(key)
        data[arm][index] = row["success"]
    # Every key belongs to the design. Uniqueness plus exact size proves completeness.
    return data


def _summary(grid, *, primary):
    n = int(grid["full"].size)
    table = {}
    for name, a in grid.items():
        hits = int(np.count_nonzero(a))
        table[name] = dict(n=n, success=hits, failures=n-hits, rate=hits/n, pct=100*hits/n)
    comparisons = {}
    for name in ARMS[:-1]:
        rec = contrast(grid["full"], grid[name])
        rec["confirmatory"] = primary and name in REQUIRED
        comparisons["full_minus_" + name] = rec
    return dict(n=n, arms=table, comparisons=comparisons, descriptive_only=not primary)


def analyze(rows: list[dict]) -> dict:
    """Return JSON-native results for the exact Stage 7B grid.

    Each record has panel, task, init, seed, arm and success. Extra metadata is
    ignored. The prior cannot affect any statistical gate. passed is conditional
    on separate successful verification of the underlying physical episodes.
    """
    grid = _grid(rows)
    primary = _summary(grid, primary=True)
    panels = {name: _summary({a: x[..., j:j+1] for a, x in grid.items()}, primary=False)
              for j, name in enumerate(PANELS)}
    hits = primary["arms"]["full"]["success"]
    gates = dict(complete_grid=True, above_historical=hits * 960 > 945 * N_CASES)
    for name in REQUIRED:
        c = primary["comparisons"]["full_minus_" + name]
        gates[name + "_p"] = c["p_greater"] <= ALPHA
        gates[name + "_interval"] = c["ci95_pp"][0] > 0
        gates[name + "_both_seeds"] = all(x > 0 for x in c["seed_net"])
        gates[name + "_both_blocks"] = all(x > 0 for x in c["block_net"])
        gates[name + "_both_conditions"] = all(x >= 0 for x in c["condition_net"])
    return dict(passed=all(gates.values()), gates=gates, primary=primary, panels=panels,
                arms=list(ARMS), n_scored=len(rows), alpha=ALPHA, seeds=list(SEEDS),
                conditions=list(PANELS), requires_external_audit=True)
