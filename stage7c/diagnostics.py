"""Descriptive diagnostics for the completed and exported Stage 7C study.

Run python -B -m stage7c.diagnostics after the physical audit and archive
export. The uncalibrated network supplies a recommendation on the recorded
pre-grasp prefix only. It is not a ninth arm and has no observed outcome.
"""
import csv
import gzip
import io
from collections import Counter
from pathlib import Path

import numpy as np

from stage4.common import ROOT, digest
from stage6c.draw import encoded, sha
from stage7 import diagnostics as base
from stage7.archive import paths, _install
from stage7.control import predict
from stage7.objects import MESHES
from stage7.recheck import _decode, _keys, _key, _require
from stage7.scenes import disturbance
from stage7.world import World as RawWorld
from stage7c.score import ARMS, DESIGN, N_CASES, N_SCORED, PANELS
from stage7c.world import World, BASE

HERE = ROOT / "stage7c"
EVIDENCE = HERE / "evidence"
OUT = BASE / "confirm"
OTHERS = tuple(a for a in ARMS if a != "full")
CSV_FIELDS = ("panel", "task", "init", "seed", "arm", "owner", "milestone_60mm",
              "milestone_40mm", "transfer_command", "decision", "retries")
STRATA = ("no_decision", "different_goal", "same_goal_different_offset", "same_goal_same_offset")


def _compact(decision):
    if decision is None:
        return None
    return {name: decision[name] for name in ("at", "index", "goal", "offset")}


def _recommend(arms, data, calibrated, original):
    """Only reveal observations through the full controller's first decision."""
    row = arms["full"]
    rec = row["decision"]
    for a in ARMS:
        other = arms[a]["decision"]
        _require((rec is None and other is None) or
                 (rec is not None and other is not None and rec["at"] == other["at"]),
                 "Inconsistent pre-grasp decision boundary")
    if rec is None:
        return None
    owner, tick = row["owner"], rec["at"]
    _require(type(tick) is int and 20 <= tick < row["steps"] and tick in data[owner+"_queries"],
             "Invalid pre-grasp query")
    prefix = data[owner+"_state"][:tick+1]
    x = (np.asarray(row["target"], np.float32), np.asarray(row["visual"], np.float32), prefix)
    _, _, repeated = predict("full", calibrated, *x)
    _require(encoded(repeated) == encoded(rec), "Calibrated decision replay mismatch")
    _, _, suggested = predict("full", original, *x)
    return _compact(suggested)


def classify(record):
    suggestion = record["raw_recommendation"]
    chosen = record["choices"]["full"]
    if chosen is None:
        _require(suggestion is None, "No decision point for a recommendation")
        return "no_decision"
    _require(suggestion is not None and suggestion["at"] == chosen["at"], "Different decision times")
    if chosen["goal"] != suggestion["goal"]:
        return "different_goal"
    if chosen["offset"] != suggestion["offset"]:
        return "same_goal_different_offset"
    return "same_goal_same_offset"


def extract(key, doc, trace, calibrated, original):
    """Logical outcomes stay associated with their own arm, including reused traces."""
    row, timeouts = base.extract(key, doc, trace, ARMS)
    arms = doc["arms"]
    row["choices"] = {a: _compact(arms[a]["decision"]) for a in ARMS}
    row["carry_issued"] = {a: base.carry(arms[a]) for a in ARMS}
    row["owners"] = {a: arms[a]["owner"] for a in ARMS}
    with np.load(trace, allow_pickle=False) as data:
        row["raw_recommendation"] = _recommend(arms, data, calibrated, original)
        commands = {}
        for a in ARMS:
            owner = arms[a]["owner"]
            _require(owner in ARMS and arms[owner]["owner"] == owner, "Invalid trace owner")
            if owner not in commands:
                commands[owner] = data[owner+"_action"]
            _require(commands[owner].shape == (arms[a]["steps"], 7), "Action count mismatch")
        actual = commands[arms["full"]["owner"]]
        row["same_applied_as_full"] = {
            a: np.array_equal(actual, commands[arms[a]["owner"]]) for a in OTHERS}
    for arm, same in row["same_applied_as_full"].items():
        _require(not same or row[arm] == row["full"], "Equal applied controls, different outcome")
    row["raw_stratum"] = classify(row)
    return row, timeouts


def _observed(rows):
    """Report outcomes only for the eight physically evaluated controllers."""
    return dict(n=len(rows), successes={a: sum(e[a] for e in rows) for a in ARMS},
                full_minus={a: base.difference(rows, "full", a) for a in OTHERS})


def _decisions(rows, arm):
    selected = [e for e in rows if e["choices"][arm] is not None]
    counts = Counter(str(e["choices"][arm]["index"]) for e in selected)
    return dict(decisions=len(selected), no_decision=len(rows)-len(selected),
                indices=dict(counts), carry_issued=sum(e["carry_issued"][arm] for e in rows))


def summarize(rows):
    group = base.summarize(rows, ARMS)
    group["choices"] = {a: _decisions(rows, a) for a in ARMS}
    group["comparisons"]["full_minus_direct"] = base.difference(rows, "full", "direct")
    group["comparisons"]["prior_minus_script"] = base.difference(rows, "prior", "script")
    selected = [e for e in rows if e["choices"]["full"] is not None]
    changes = {}
    for arm in OTHERS:
        changed = [e for e in selected if e["choices"]["full"]["goal"] != e["choices"][arm]["goal"]]
        active = [e for e in rows if not e["same_applied_as_full"][arm]]
        changes[arm] = dict(
            different_index=sum(e["choices"]["full"]["index"] != e["choices"][arm]["index"]
                                for e in selected),
            different_goal=base.difference(changed, "full", arm),
            different_applied=base.difference(active, "full", arm))
    group["full_vs_control"] = changes

    matrix = Counter((e["raw_recommendation"]["index"], e["choices"]["full"]["index"])
                     for e in selected)
    strata = {s: _observed([e for e in rows if e["raw_stratum"] == s]) for s in STRATA}
    _require(sum(v["n"] for v in strata.values()) == len(rows), "Missing recommendation stratum")
    group["uncalibrated_recommendation"] = dict(
        decisions=len(selected),
        different_index=sum(n for (i, j), n in matrix.items() if i != j),
        different_goal=strata["different_goal"]["n"],
        different_offset=sum(e["choices"]["full"]["offset"] != e["raw_recommendation"]["offset"]
                             for e in selected),
        changed_goal_with_carry=sum(e["raw_stratum"] == "different_goal" and
                                    e["carry_issued"]["full"] for e in selected),
        index_transitions=[dict(suggested=i, executed_choice=j, n=n)
                           for (i, j), n in sorted(matrix.items())],
        observed_arms_by_stratum=strata)
    return group


def groups(records, results):
    all_groups = {}
    for panel in ("primary", *PANELS):
        official = results["primary"] if panel == "primary" else results["panels"][panel]
        subset = [e for e in records if e["panel"] in (PANELS[:2] if panel == "primary" else (panel,))]
        item = summarize(subset)
        _require(item["n"] == official["n"], "Incorrect denominator")
        for a in ARMS:
            _require(sum(item["timeout_counts"][a].values()) == official["arms"][a]["failures"],
                     "Incomplete timeout coverage")
        for label, expected in official["comparisons"].items():
            actual = item["comparisons"][label]
            _require(all(expected[k] == actual[k] for k in ("wins", "losses", "net", "n")),
                     "Comparison differs from audited result")
        if panel == "object":
            item["meshes"] = {name: summarize([r for r in subset if MESHES[r["task"]] == name])
                              for name in sorted(set(MESHES))}
        all_groups[panel] = item
    return all_groups

def _sources():
    """Reconcile the original host with the already exported evidence."""
    from stage7c import recheck
    recheck.check()
    verified = {}
    for name in ("audit.json", "setup.json", "results.json", "rows.json", "initial.json"):
        src = (BASE if name == "initial.json" else OUT) / name
        if name == "rows.json":
            saved = gzip.decompress((EVIDENCE/"rows.json.gz").read_bytes())
        else:
            saved = (EVIDENCE/name).read_bytes()
        _require(src.read_bytes() == saved, "Local archive mismatch " + name)
        verified[name] = sha(saved)
    for p in (HERE/"lock.json", HERE/"recheck.py", EVIDENCE/"manifest.json",
              ROOT/"stage7/diagnostics.py", ROOT/"stage7/evidence/model.npz", BASE/"model.npz"):
        verified[p.relative_to(ROOT).as_posix()] = digest(p)
    lock = _decode((HERE/"lock.json").read_bytes())
    _require(verified["runs/stage7c/model.npz"] == lock["files"]["runs/stage7c/model.npz"],
             "Changed calibration weights")
    return verified


def _models():
    calibrated = World(BASE/"model.npz")
    original = RawWorld(ROOT/"stage7/evidence/model.npz")
    _require(set(calibrated.w) == set(original.w) | {"weight"}
             and all(np.array_equal(calibrated.w[k], v) for k, v in original.w.items()),
             "Expected the same base model before calibration")
    return calibrated, original


def _inventory(sources):
    audit = _decode((OUT/"audit.json").read_bytes())
    keys = list(_keys(DESIGN))
    locked = sources["stage7c/lock.json"]
    _require(audit["ok"] is True and audit["lock"] == locked
             and audit["cases"] == len(keys) == N_CASES and audit["scored"] == N_SCORED
             and set(audit["case_sha256"]) == {_key(k) for k in keys}, "Incomplete audit")
    for panel in PANELS:
        wanted = [paths(OUT/panel, t, i, s) for p, t, i, s in keys if p == panel]
        for j, ext in enumerate(("cases/*.json", "traces/*.npz")):
            _require({pair[j] for pair in wanted} == set((OUT/panel).glob(ext)), "Wrong local grid")
    starts = {(r["panel"], r["task"], r["init"]): r["initial_hash"]
              for r in _decode((BASE/"initial.json").read_bytes())["samples"]}
    observed = {k: {} for k in keys}
    for row in _decode((OUT/"rows.json").read_bytes()):
        k = tuple(row[f] for f in ("panel", "task", "init", "seed"))
        _require(k in observed and row["arm"] in ARMS and row["arm"] not in observed[k],
                 "Unknown or duplicate observed row")
        observed[k][row["arm"]] = row["success"]
    for key in keys:
        p, t, i, s = key
        marker, trace = paths(OUT/p, t, i, s)
        data = marker.read_bytes()
        receipt = audit["case_sha256"][_key(key)]
        _require(sha(data) == receipt, "Changed marker " + _key(key))
        doc = _decode(data)
        header = dict(panel=p, task=t, init=i, seed=s, initial_hash=starts[key[:3]], lock=locked,
                      delay=disturbance(970723, t, i, p)[2])
        _require(encoded(header) == encoded({k: doc[k] for k in header})
                 and set(doc["arms"]) == set(observed[key]) == set(ARMS)
                 and all(doc["arms"][a]["success"] is observed[key][a] for a in ARMS)
                 and digest(trace) == doc["trace_sha256"], "Case or raw trace mismatch " + _key(key))
        yield key, doc, trace, receipt


def run():
    from stage7c.env import offline
    offline()
    sources = _sources()
    calibrated, original = _models()
    results = _decode((OUT/"results.json").read_bytes())
    records, failures = [], []
    for key, doc, trace, receipt in _inventory(sources):
        rec, lost = extract(key, doc, trace, calibrated, original)
        records.append(dict(rec, receipt_sha256=receipt, trace_sha256=doc["trace_sha256"]))
        failures.extend(lost)
    _require(len(records) == N_CASES, "Incomplete diagnostic grid")
    counts = groups(records, results)
    _require(_sources() == sources, "Source drift during diagnostics")
    csv_out = io.StringIO(newline="")
    writer = csv.DictWriter(csv_out, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(failures)
    bodies = gzip.compress(encoded(records), mtime=0)
    csv_bytes = csv_out.getvalue().encode()
    report = dict(
        study=sources, comparisons=counts, code_sha256=digest(Path(__file__)),
        cases_sha256=sha(bodies), timeouts_sha256=sha(csv_bytes), weight=calibrated.weight,
        sensitivity_changes=sum(r["milestone_60mm"] != r["milestone_40mm"] for r in failures),
        descriptive_only=True,
        scope=[
            "The uncalibrated network was evaluated only at the observed pre-grasp prefix.",
            "Recommendation differences have no measured uncalibrated rollout outcomes.",
            "All success counts and timeout milestones come from the eight audited arms.",
            "Controller-dependent subgroups are descriptive. They cannot identify causal effects.",
            "A selected offset need not produce an applied motion. A carry command is not proof of contact.",
            "Timeout stages describe the gripper and hand only. They do not establish a physical cause."
        ])
    _install(OUT/"timeouts.csv", csv_bytes)
    _install(OUT/"motion_cases.json.gz", bodies)
    _install(OUT/"diagnostics.json", encoded(report))
    print("Post-audit diagnostics complete", len(records), "cases,", len(failures), "timeouts")


if __name__ == "__main__":
    run()
