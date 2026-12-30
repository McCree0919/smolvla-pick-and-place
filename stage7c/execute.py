"""Stage 7C: freeze, complete matched cases, then audit before any scoring.

Only completed marker paths are inspected while scheduling. No interim scoring,
early selection, or evidence from earlier studies enters the new outcome grid.
"""
import argparse
import gc
from itertools import product

import cv2

from stage4.common import ROOT, digest, read
from stage5.target import Target
from stage6c.draw import encoded
from stage7.archive import _install, paths
from stage7.audit import check_case, require
from stage7.control import ARMS as CONTROLS
from stage7.execute import compute
from stage7.policy7 import build
from stage7.scenes import disturbance
from stage7c.bank import inputs, proof, BASE, PROOF, SPEC, HERE, ROWS
from stage7c.env import Env, offline
from stage7c.score import (analyze, ARMS, PANELS, SEEDS, TASKS, ALPHA,
                           N_CASES, N_SCORED, DESIGN)
from stage7c.world import World


LOCK = HERE / "lock.json"
OUT = BASE / "confirm"
MASTER = 970723
FIRST = ROOT / "stage7/candidate.json"
SECOND = ROOT / "stage7b/lock.json"


def _design():
    expected = {"clean": range(96), "delay": range(96), "random": range(96, 112),
                "object": range(112, 128), "platform": range(128, 144)}
    require(ROWS == expected and tuple(PANELS) == tuple(expected)
            and tuple(TASKS) == tuple(range(10)) and tuple(SEEDS) == (42, 137)
            and tuple(ARMS) == CONTROLS and len(ARMS) == 8
            and ALPHA == .00625 and N_CASES == 4800 and N_SCORED == 38400,
            "Unexpected confirmation design")
    spec = read(SPEC)
    require(spec["master_seed"] == MASTER and encoded(spec["design"]) == encoded(DESIGN),
            "Protocol / scorer mismatch")


def inventory():
    """Read-only validation. Copy the preflight inputs before extending the manifest."""
    _design()
    sources = dict(inputs())
    initial = read(PROOF)
    require(proof(initial["samples"], sources) == initial, "Preflight mismatch")
    files = [HERE / name for name in ("__init__.py", "execute.py", "score.py", "world.py",
                                      "fit.py", "bank.py", "env.py", "worker.py", "protocol.json")]
    files += [BASE / name for name in ("model.npz", "fit.json", "initial.json", "pilot.json")]
    files += [FIRST, SECOND]
    for path in files:
        key, sha = path.relative_to(ROOT).as_posix(), digest(path)
        require(sources.setdefault(key, sha) == sha, "Conflicting preflight source " + key)
    fit = read(BASE / "fit.json")
    require(fit["model_sha256"] == sources["runs/stage7c/model.npz"],
            "Calibration model / fit record mismatch")
    for key in ("stage7c/fit.py", "stage7c/world.py", "stage7/fit.py", "stage7/world.py",
                "runs/stage7/model.npz", "runs/stage7/fit.json"):
        require(fit["sources"][key] == digest(ROOT / key), "Calibration source drift: " + key)
    pilot = read(BASE / "pilot.json")
    require(pilot["development_only"] is True and len(pilot["cases"]) == 160
            and pilot["table"]["total"]["n"] == 160 and
            digest(BASE / "pilot/setup.json") == pilot["lock"], "Pilot receipt mismatch")
    for key, fingerprint in pilot["inputs"].items():
        require(digest(ROOT/key) == fingerprint and sources.setdefault(key, fingerprint) == fingerprint,
                "Pilot input drift: " + key)
    for label, receipt in pilot["cases"].items():
        panel, t, i, seed = label.split("/")
        marker, trace = paths(BASE / "pilot", int(t), int(i), int(seed))
        require(digest(marker) == receipt and read(marker)["trace_sha256"] == digest(trace),
                "Pilot case mismatch: " + label)
    first = sources["stage7/candidate.json"]
    require(read(SECOND)["study1"] == first, "Mismatched inherited candidate")
    return dict(files=sources, arms=list(ARMS), cases=N_CASES, scored=N_SCORED,
                study1=first, study2=sources["stage7b/lock.json"], protocol_sha256=digest(SPEC))


def freeze():
    if LOCK.exists() or OUT.exists():
        raise FileExistsError("Already frozen or output exists")
    _install(LOCK, encoded(inventory()))
    print("Frozen", digest(LOCK), flush=True)


def checked():
    current = inventory()
    require(LOCK.read_bytes() == encoded(current), "Frozen source drift")
    samples = read(PROOF)["samples"]
    expected = {(r["panel"], r["task"], r["init"]): r["initial_hash"] for r in samples}
    keys = {(p, t, i) for p in PANELS for t, i in product(TASKS, ROWS[p])}
    require(len(samples) == len(expected) and set(expected) == keys
            and len(keys) * len(SEEDS) == N_CASES, "Unexpected preflight grid")
    return digest(LOCK), expected


def scene(panel, task, i, seed):
    require(panel in PANELS and task in TASKS and i in ROWS[panel] and seed in SEEDS,
            "Unexpected confirmation condition")
    return panel, task, i, seed, disturbance(MASTER, task, i, panel)[2]


def setup(locked):
    return encoded(dict(arms=list(ARMS), lock=locked))


def _pending(panel, seed):
    for task, i in product(TASKS, ROWS[panel]):
        marker, trace = paths(OUT / panel, task, i, seed)
        if not marker.exists():
            # An interrupted publication may have left an immutable trace.
            # compute() republishes it only if the replay is byte-identical.
            yield task, i
        else:
            require(marker.is_file() and trace.is_file(), "Incomplete committed case")


def run():
    locked, expected = checked()
    _install(OUT / "setup.json", setup(locked))
    world, target = World(), Target()
    for seed in SEEDS:
        todo = {p: list(_pending(p, seed)) for p in PANELS}
        if not any(todo.values()):
            continue
        policy = build(seed, PANELS)
        for panel in PANELS:
            if not todo[panel]:
                continue
            folder = OUT / panel
            folder.mkdir(exist_ok=True)
            with Env(panel) as env:
                for task, i in todo[panel]:
                    key = scene(panel, task, i, seed)
                    compute(folder, key, ARMS, env, policy, world, target, locked, expected[key[:3]])
                    if i % 16 == 15:
                        print("Completed", panel, task, i, seed, flush=True)
            policy.plans.clear()
        del policy
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    return final()


def final():
    locked, expected = checked()
    require((OUT / "setup.json").read_bytes() == setup(locked), "Setup mismatch")
    for panel in PANELS:
        folder = OUT / panel
        required = [paths(folder, t, i, s) for t, i, s in product(TASKS, ROWS[panel], SEEDS)]
        for j, pattern in enumerate(("cases/*.json", "traces/*.npz")):
            require({x[j] for x in required} == set(folder.glob(pattern)),
                    "Grid or trace mismatch in " + panel)
    world, target = World(), Target()
    physical = steps = 0
    items, queries, manifest = [], {}, {}
    for panel in PANELS:
        for t, i, s in product(TASKS, ROWS[panel], SEEDS):
            key = scene(panel, t, i, s)
            rows, episodes, length, stamp = check_case(OUT / panel, key, ARMS, world, target,
                                                       locked, expected[key[:3]], queries)
            items.extend(rows)
            manifest[f"{panel}/{t}/{i}/{s}"] = stamp
            physical += episodes
            steps += length
        print("Audited", panel, len(manifest), "matched cases so far", flush=True)
    require(len(manifest) == N_CASES and len(items) == N_SCORED and checked() == (locked, expected),
            "Counts or sources changed during audit")
    result = analyze(items)
    audit = dict(ok=True, lock=locked, cases=N_CASES, scored=N_SCORED, physical=physical,
                 steps=steps, reuse=N_SCORED - physical, unique_queries=len(queries), case_sha256=manifest)
    _install(OUT / "audit.json", encoded(audit))
    _install(OUT / "rows.json", encoded(items))
    _install(OUT / "results.json", encoded(result))
    print("Post-audit gates", result["gates"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "confirm", "audit"))
    action = parser.parse_args().mode
    offline()
    cv2.setNumThreads(1)
    {"freeze": freeze, "confirm": run, "audit": final}[action]()
