"""Paired calibration ablation on the original 160 development starts only."""
from itertools import product
import cv2
from stage4.common import ROOT, digest, read
from stage5.target import Target
from stage6c.draw import encoded
from stage7.archive import _install, paths
from stage7.audit import check_case, require
from stage7.env import Env, offline
from stage7.execute import PILOT, compute, scene
from stage7.policy7 import build
from stage7.scenes import BASE as FIRST
from stage7c.world import BASE, World

OLD = FIRST / "pilot"
OUT = BASE / "pilot"
ARMS = ("prior", "full")


def run():
    require(not (ROOT/"stage7c/lock.json").exists(), "Already locked")
    originals = read(OLD/"audit.json")
    fit = read(BASE/"fit.json")
    require(originals["ok"] and originals["cases"] == 160 and
            fit["model_sha256"] == digest(BASE/"model.npz"), "Stale inputs")
    names = [ROOT/f"stage7c/{f}.py" for f in ("world","fit","pilot")]
    names += [OLD/"audit.json", OLD/"results.json", BASE/"model.npz", BASE/"fit.json"]
    hashes = {f.relative_to(ROOT).as_posix():digest(f) for f in names}
    _install(OUT/"setup.json", encoded(dict(arms=ARMS, files=hashes)))
    locked = digest(OUT/"setup.json")
    keys = [scene(panel, t, i, 42, True)
            for panel, indices in PILOT.items() for t, i in product(range(10), indices)]
    old = {}
    for key in keys:
        p, t, i, s, _ = key
        receipt, trace = paths(OLD, t, i, s)
        require(digest(receipt) == originals["case_sha256"][f"{p}/{t}/{i}/{s}"], "Old marker")
        old[key] = read(receipt)
        require(old[key]["panel"] == p and digest(trace) == old[key]["trace_sha256"], "Old trace")
    target, world = Target(), World()
    missing = [k for k in keys if not paths(OUT, *k[1:4])[0].exists()]
    if missing:
        policy = build(42, PILOT)
        for panel in PILOT:
            jobs = [k for k in missing if k[0] == panel]
            if not jobs:
                continue
            with Env("dev", panel) as env:
                for key in jobs:
                    compute(OUT, key, ARMS, env, policy, world, target, locked, old[key]["initial_hash"])
                    print("Development", *key[:3], flush=True)
            policy.plans.clear()
    queries, manifest, rows = {}, {}, []
    physical = steps = 0
    for key in keys:
        a, n, length, stamp = check_case(OUT, key, ARMS, world, target, locked, old[key]["initial_hash"], queries)
        manifest["/".join(map(str,key[:4]))] = stamp
        physical += n
        steps += length
        original = {k: v["success"] for k,v in old[key]["arms"].items()}
        original["raw"] = original.pop("full")
        rows.append((key[0], dict(**original, **{r["arm"]: r["success"] for r in a})))
    table = {}
    for p in ("total", *PILOT):
        subset = [v for name,v in rows if name == p or p == "total"]
        table[p] = dict(n=len(subset), successes={k: sum(x[k] for x in subset) for k in subset[0]},
                        vs_raw=dict(wins=sum(x["full"] and not x["raw"] for x in subset),
                                    losses=sum(x["raw"] and not x["full"] for x in subset)))
    require(table["total"]["successes"]["raw"] == 160 and len(manifest) == 160,
            "Pilot identity or baseline")
    _install(BASE/"pilot.json", encoded(dict(development_only=True, inputs=hashes, cases=manifest,
             table=table, physical=physical, steps=steps, lock=locked)))
    print("Development ablation", table)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    offline()
    run()
