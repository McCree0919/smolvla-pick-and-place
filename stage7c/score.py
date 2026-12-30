"""Portable Stage 7C scorer. The entire registered grid is scored at once.

The frozen Stage 7 routines validate the logical inventory and compare paired
outcomes. Four outcomes from one primary layout form one sign-flip cluster.
Physical identity, donor consistency and trajectory verification are the
responsibility of the independent audit.
"""
from hashlib import sha256
import json

import numpy as np

from stage7.score import _grid, _summary


ARMS = ("fixed", "direct", "script", "prior", "grasp", "transport", "shuffle", "full")
PANELS = ("clean", "delay", "random", "object", "platform")
SEEDS = (42, 137)
TASKS = tuple(range(10))
ALPHA = .00625
REQUIRED = ("fixed", "direct", "script")
STABILITY = ("fixed", "script")
DESIGN = {
    "paired": {"tasks": list(TASKS), "seeds": list(SEEDS), "steps": 280, "arms": list(ARMS)},
    "confirmation": {
        "bank": "runs/stage7c/bank",
        "primary": list(PANELS[:2]),
        "secondary": list(PANELS[2:]),
        "rows_inclusive": {
            "clean": [0, 95], "delay": [0, 95], "random": [96, 111],
            "object": [112, 127], "platform": [128, 143],
        },
        "per_task": 144,
    },
    "inference": {
        "alpha": ALPHA, "primary_arm": "full", "controls": list(REQUIRED),
        "stability_controls": list(STABILITY), "historical": [945, 960],
        "decision": "All primary start p <= alpha and task CI lower > 0. Strictly above historical. "
                    "Stability controls require both seed and even/odd block gains > 0, "
                    "both condition gains >= 0.",
    },
}
N_CASES = len(TASKS) * len(SEEDS) * sum(
    hi-lo+1 for lo, hi in DESIGN["confirmation"]["rows_inclusive"].values())
N_SCORED = N_CASES * len(ARMS)


def _digest():
    return sha256(json.dumps(DESIGN, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


PROTOCOL_SHA256 = _digest()


def analyze(rows: list[dict]) -> dict:
    """Return the Stage 7 results schema. protocol_sha256 identifies DESIGN.

    Each row is one binary outcome identified by panel, task, global init,
    checkpoint seed and arm. All three primary contrasts must pass together.
    Neither a descriptive panel nor any other comparator can affect the gates.
    """
    if _digest() != PROTOCOL_SHA256:
        raise ValueError("Stage 7C scoring design changed in memory")
    grids = _grid(rows, ARMS, DESIGN)
    study = DESIGN["confirmation"]
    conditions = study["primary"]
    panels = {p: _summary(grids[p], objects=p == "object") for p in PANELS}
    combined = {arm: np.concatenate([grids[p][arm] for p in conditions], axis=3) for arm in ARMS}
    primary = _summary(combined, primary=True)
    comparisons = primary["comparisons"]
    # Replication 1 had two required contrasts. This study also requires script.
    comparisons["full_minus_script"]["confirmatory"] = True
    hits, n = primary["arms"]["full"]["success"], primary["n"]
    historical, total = DESIGN["inference"]["historical"]
    gates = dict(complete_grid=True, above_historical=hits * total > historical * n)
    for name in REQUIRED:
        c = comparisons["full_minus_" + name]
        gates[name + "_p"] = c["p_greater"] <= ALPHA
        gates[name + "_interval"] = c["ci95_pp"][0] > 0
        if name in STABILITY:
            gates[name + "_both_seeds"] = all(x > 0 for x in c["seed_net"])
            gates[name + "_both_blocks"] = all(x > 0 for x in c["block_net"])
            gates[name + "_both_conditions"] = all(x >= 0 for x in c["condition_net"])
    return dict(
        passed=all(gates.values()), gates=gates, primary=primary, panels=panels,
        protocol_sha256=PROTOCOL_SHA256, bank=study["bank"], alpha=ALPHA,
        arms=list(ARMS), seeds=list(SEEDS), conditions=conditions.copy(),
        n_scored=len(rows), requires_external_audit=True,
    )
