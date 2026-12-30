"""CPU-only, retrospective diagnostics for the four completed Stage 4 splits.

Run from the repository root with python -B stage5/diagnose.py.
Only reads JSON/NPZ evidence. No simulator, learned policy, or GPU imports.
"""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs" / "stage4"
OUTPUT = ROOT / "runs" / "stage5" / "diagnostics.json"
SPLITS = ("final", "stress", "holdout/final", "holdout/stress")
OBJECTS = ("alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
           "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice")
ARMS = ("heuristic", "full", "adaptive")


def first(mask, start=0):
    hits = np.flatnonzero(mask[start:])
    return int(hits[0]) + start if len(hits) else None


def streak(closing):
    """Number of consecutive closing commands preceding state[t]."""
    t = np.arange(len(closing) + 1)
    last_open = np.maximum.accumulate(np.where(np.r_[True, ~closing], t, 0))
    return t - last_open


def observable_alarm(requested, state):
    """A causal latch. Each comparison uses commands before t and state at t."""
    half_gap = (state[:, 6] - state[:, 7]) * .5
    return first((streak(requested[:, 6] > 0) >= 4) & (half_gap >= .038))


def load_trace(folder, row):
    with np.load(folder / row["trace"], allow_pickle=False) as archive:
        data = {name: archive[name] for name in (
            "state", "requested", "action", "query_steps", "horizons", "retry_steps")}
    if len(data["requested"]) != row["steps"] or data["retry_steps"].tolist() != row["retry_steps"]:
        raise ValueError(f"Trace metadata mismatch in {row['trace']}")
    return data


def episode(row, data):
    state, req, act = (data[name] for name in ("state", "requested", "action"))
    requested = first(req[:, 6] > 0)
    executed = first(act[:, 6] > 0)
    retries = data["retry_steps"]
    retry = int(retries[0]) if len(retries) else None
    alarm = observable_alarm(req, state)
    # Only a signal that was available no later than the first decision to retreat.
    if retry is not None and alarm is not None and alarm > retry:
        alarm = None
    gap = (state[:, 6] - state[:, 7]) * .5
    narrow = (streak(act[:, 6] > 0) >= 8) & (gap < .0065)
    empty = first(narrow)
    end = reclose = empty_again = None
    if retry is not None:
        i = int(np.flatnonzero(data["query_steps"] == retry)[0])
        end = retry + int(data["horizons"][i])
        reclose = first(act[:, 6] > 0, end)
        empty_again = first(narrow, end)
    drift = lift = None
    if requested is not None and requested + 14 < len(state):
        move = state[requested + 14, :3] - state[requested, :3]
        drift = round(float(np.linalg.norm(move[:2])) * 1000, 3)
        lift = round(float(move[2]) * 1000, 3)
    return dict(success=row["success"], steps=row["steps"], queries=row["queries"],
                first_horizon=int(data["horizons"][0]), first_request=requested,
                first_executed_close=executed, alarm=alarm, first_empty_proxy=empty,
                retreat=retry, retreat_end=end, reclose=reclose, repeat_empty_proxy=empty_again,
                xy_drift_14_mm=drift, z_change_14_mm=lift)


def med(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return round(median(values), 3) if values else None


def summary(rows):
    narrow = [r for r in rows if r["first_empty_proxy"] is not None]
    other = [r for r in rows if r["first_empty_proxy"] is None]
    retried = [r for r in rows if r["retreat"] is not None]
    again = [r for r in retried if r["reclose"] is not None]
    hits = lambda group: sum(r["success"] for r in group)
    return dict(n=len(rows), successes=hits(rows), total_queries=sum(r["queries"] for r in rows),
                median_first_request=med(rows, "first_request"),
                median_first_executed_close=med(rows, "first_executed_close"),
                alarms=sum(r["alarm"] is not None for r in rows),
                early_alarms=sum(r["alarm"] is not None and r["alarm"] < r["first_request"] + 14 for r in rows),
                empty_proxy=len(narrow), successes_with_empty_proxy=hits(narrow),
                successes_without_empty_proxy=hits(other),
                retreats=len(retried), successes_after_retreat=hits(retried),
                alarms_before_retreat=sum(r["alarm"] is not None for r in retried),
                reclosed=len(again), successes_after_reclose=hits(again),
                repeat_empty_proxy=sum(r["repeat_empty_proxy"] is not None for r in again),
                median_xy_drift_14_mm_by_proxy={"narrow": med(narrow, "xy_drift_14_mm"),
                                                "other": med(other, "xy_drift_14_mm")})


def outcome(a, b, left, right):
    if a["success"] == b["success"]:
        return "both" if a["success"] else "neither"
    return left if a["success"] else right


def pair_details(key, rows, traces):
    h, f, a = (rows[name] for name in ARMS)
    ht, ft, at = (traces[name] for name in ARMS)
    length = min(h["steps"], f["steps"])
    divergence = first(np.any(ht["requested"][:length] != ft["requested"][:length], axis=1))
    # Unlike heuristic vs full, adaptive and full have the same schedule
    # until full elects to retreat. Check this before reusing either outcome.
    stop = f["steps"] if f["retreat"] is None else f["retreat"]
    for name in ("requested", "action", "state"):
        end = stop + int(name == "state")
        if not np.array_equal(ft[name][:end], at[name][:end]):
            raise ValueError(f"Unmatched full/adaptive {name} prefix at {key}")
    if f["retreat"] is None and (f["steps"], f["success"]) != (a["steps"], a["success"]):
        raise ValueError(f"Unexplained outcome difference without retreat at {key}")
    use_full = f["alarm"] is not None and f["retreat"] is not None
    return dict(task=key[0], init=key[1], seed=key[2], first_difference=divergence,
                outcome=outcome(h, f, "heuristic", "full"),
                recovery_outcome=outcome(f, a, "full", "adaptive"),
                retrospective_branch="full" if use_full else "adaptive", **rows)


def breakdown(pairs):
    counts = Counter(p["outcome"] for p in pairs)
    summary_by_arm = {arm: summary([p[arm] for p in pairs]) for arm in ARMS}
    return dict(n=len(pairs), outcomes={name: counts[name] for name in ("heuristic", "full", "both", "neither")},
                arms=summary_by_arm,
                retrospective_successes=sum(p[p["retrospective_branch"]]["success"] for p in pairs))


def split(path):
    setup = json.loads((path / "setup.json").read_text(encoding="utf-8-sig"))
    rows = {}
    for line in (path / "rollouts.jsonl").read_text(encoding="utf-8-sig").splitlines():
        r = json.loads(line)
        key = (r["task"], r["init"], r["seed"], r["arm"])
        if key in rows:
            raise ValueError(f"Duplicate in {path}: {key}")
        rows[key] = r
    keys = list(product(setup["tasks"], setup["starts"], setup["seeds"]))
    if set(rows) != {(*key, arm) for key in keys for arm in setup["arms"]}:
        raise ValueError(f"Unexpected experiment coverage in {path}")
    pairs, episodes = [], []
    for key in keys:
        matched = {name: rows[(*key, name)] for name in setup["arms"]}
        if len({r["initial_hash"] for r in matched.values()}) != 1:
            raise ValueError(f"Different initial states at {key}")
        traces = {name: load_trace(path, row) for name, row in matched.items()}
        results = {name: episode(row, traces[name]) for name, row in matched.items()}
        episodes.extend(results.values())
        pairs.append(pair_details(key, {a: results[a] for a in ARMS}, traces))
    wins = {}
    for name, other in (("heuristic", "full"), ("full", "heuristic")):
        subset = [p for p in pairs if p["outcome"] == name]
        wins[name] = dict(n=len(subset), only_loser_retreated=sum(
            p[name]["retreat"] is None and p[other]["retreat"] is not None for p in subset),
            actual_close_within_one_step=sum(
                p[name]["first_executed_close"] is not None and p[other]["first_executed_close"] is not None
                and abs(p[name]["first_executed_close"] - p[other]["first_executed_close"]) <= 1
                for p in subset))
    recovery = [p for p in pairs if p["full"]["retreat"] is not None]
    return dict(stress=setup["stress"], all_controllers=summary(episodes),
                heuristic_vs_full=breakdown(pairs), exclusive_wins=wins,
                first_difference_counts=dict(Counter(str(p["first_difference"]) for p in pairs)),
                differing_before_either_close=sum(p["first_difference"] is not None and all(
                    p[a]["first_request"] is not None and p["first_difference"] < p[a]["first_request"]
                    for a in ("heuristic", "full")) for p in pairs),
                full_vs_adaptive_on_retreat={k: sum(p["recovery_outcome"] == k for p in recovery)
                                             for k in ("full", "adaptive", "both", "neither")},
                by_object={OBJECTS[t]: breakdown([p for p in pairs if p["task"] == t]) for t in setup["tasks"]},
                pairs=pairs)


def main():
    splits = {name: split(BASE / name) for name in SPLITS}
    report = dict(
        episodes=sum(s["all_controllers"]["n"] for s in splits.values()),
        definitions={
            "scope": "Post-hoc diagnostics on existing Stage 4 evidence. Keep each study and split separate.",
            "time": "Zero-based. State t precedes command t. Gaps are half-apertures.",
            "outcome": "Only one controller succeeded, or both succeeded, or neither succeeded.",
            "first_difference": "First unequal requested command, heuristic vs full, before actuator injection.",
            "empty_proxy": "At least eight consecutive executed closes and measured half-gap below 6.5 mm. "
                           "This retrospective proxy can include a dropped object or an ordinary release.",
            "reclose": "First executed close after the retreat ends. It does not establish object contact.",
            "alarm": "At or before the first retreat, four consecutive requested closes followed by a "
                     "measured half-gap of at least 38 mm. No executed command or fault label is consulted.",
            "early_alarms": "Alarm by step 13 relative to first requested close. Diagnostic timing only.",
            "drift": "Planar displacement over 14 steps from the first requested close.",
            "retrospective_branch": "Use full if an alarm preceded its retreat, otherwise adaptive. "
                                    "Executed and requested command prefixes plus state history agree through "
                                    "the fork. This is an exploratory branch selection on existing outcomes. "
                                    "The threshold was explored on these data. No new simulation or validation.",
        }, splits=splits)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for name, result in splits.items():
        print(name, result["heuristic_vs_full"]["outcomes"], result["full_vs_adaptive_on_retreat"],
              "retrospective", result["heuristic_vs_full"]["retrospective_successes"])


if __name__ == "__main__":
    main()
