"""Freeze once, then resume complete paired cases without inspecting interim scores."""
import argparse
import gc
from itertools import product

import cv2

from stage4.common import ROOT, digest, read
from stage5.target import Target
from stage6c.draw import encoded
from stage7.archive import paths, _install
from stage7.audit import check_case, require
from stage7.execute import compute
from stage7.policy7 import build
from stage7.world import World
from stage7b.bank import inputs, proof, BASE, PROOF, SPEC, HERE
from stage7b.env import Env, offline
from stage7b.score import analyze, ARMS, PANELS, SEEDS, TASKS, STARTS, N_CASES, N_SCORED, ALPHA

LOCK = HERE / "lock.json"
OUT = BASE / "confirm"


def inventory():
    sources = inputs()
    initial = read(PROOF)
    require(proof(initial["samples"], sources) == initial, "Preflight mismatch")
    files = [HERE/"score.py", HERE/"execute.py", PROOF, ROOT/"stage7/source_check.py",
             ROOT/"stage7/evidence/manifest.json", ROOT/"stage7/evidence/results.json"]
    sources.update({p.relative_to(ROOT).as_posix(): digest(p) for p in files})
    design = read(SPEC)
    require(list(ARMS) == design["arms"] and list(PANELS) == design["paired"]["panels"]
            and list(SEEDS) == design["paired"]["seeds"] and ALPHA == design["alpha"]
            and N_CASES == 3840 and N_SCORED == 15360, "Design mismatch")
    return dict(files=sources, arms=list(ARMS), cases=N_CASES, scored=N_SCORED,
                study1=design["candidate_sha256"], protocol_sha256=digest(SPEC))


def freeze():
    if LOCK.exists() or OUT.exists():
        raise FileExistsError("Already frozen or output exists")
    _install(LOCK, encoded(inventory()))
    print("Frozen", digest(LOCK), flush=True)


def checked():
    require(LOCK.read_bytes() == encoded(inventory()), "Attribution sources changed")
    expected = {(r["panel"], r["task"], r["init"]): r["initial_hash"]
                for r in read(PROOF)["samples"]}
    return digest(LOCK), expected


def scene(p, t, i, s):
    require(p in PANELS and t in TASKS and i in STARTS and s in SEEDS, "Unexpected condition")
    return p, t, i, s, (14 if p == "delay" else 0)


def setup(locked):
    return encoded(dict(arms=list(ARMS), lock=locked))


def run():
    locked, expected = checked()
    _install(OUT / "setup.json", setup(locked))
    world, target = World(), Target()
    for seed in SEEDS:
        todo = {p: [(t, i) for t, i in product(TASKS, STARTS)
                    if not paths(OUT/p, t, i, seed)[0].exists()] for p in PANELS}
        if not any(todo.values()):
            continue
        policy = build(seed, PANELS)
        for panel in PANELS:
            if not todo[panel]:
                continue
            folder = OUT / panel
            folder.mkdir(exist_ok=True)
            with Env(panel) as env:
                for t, i in todo[panel]:
                    key = scene(panel, t, i, seed)
                    compute(folder, key, ARMS, env, policy, world, target, locked, expected[key[:3]])
                    if i % 16 == 15:
                        print("Completed", panel, t, i, seed, flush=True)
            policy.plans.clear()
        del policy
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    final()


def final():
    locked, expected = checked()
    require((OUT/"setup.json").read_bytes() == setup(locked), "Setup mismatch")
    for panel in PANELS:
        required = [paths(OUT/panel, t, i, s) for t, i, s in product(TASKS, STARTS, SEEDS)]
        for j, pattern in enumerate(("cases/*.json", "traces/*.npz")):
            require({x[j] for x in required} == set((OUT/panel).glob(pattern)), "Grid or trace mismatch")
    world, target = World(), Target()
    physical = steps = 0
    items, queries, manifest = [], {}, {}
    for panel in PANELS:
        for t, i, s in product(TASKS, STARTS, SEEDS):
            key = scene(panel, t, i, s)
            rows, episodes, length, stamp = check_case(OUT/panel, key, ARMS, world, target,
                                                       locked, expected[key[:3]], queries)
            items.extend(rows)
            manifest[f"{panel}/{t}/{i}/{s}"] = stamp
            physical += episodes
            steps += length
        print("Audited", panel, len(manifest), "matched cases so far", flush=True)
    require(len(manifest) == N_CASES and len(items) == N_SCORED and checked() == (locked, expected),
            "Counts or sources changed")
    result = analyze(items)
    audit = dict(ok=True, lock=locked, cases=N_CASES, scored=N_SCORED, physical=physical,
                 steps=steps, reuse=N_SCORED-physical, unique_queries=len(queries), case_sha256=manifest)
    _install(OUT / "audit.json", encoded(audit))
    _install(OUT / "rows.json", encoded(items))
    _install(OUT / "results.json", encoded(result))
    print("Post-audit gates", result["gates"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "confirm", "audit"))
    action = parser.parse_args().mode
    offline()
    cv2.setNumThreads(1)
    {"freeze": freeze, "confirm": run, "audit": final}[action]()
