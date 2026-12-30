"""Validate the complete Stage 7 confirmation bank before any policy query.

Run the independent native redraw with stage6c.native draw --verify first.
Then run .\\run.ps1 -m stage7.verify_bank [--workers 2]. Only local resets
are issued. No training worker, policy, inference call or outcome file is used.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import re

import numpy as np

from stage4.common import ROOT, read
from stage6c import draw
from stage7 import objects, platform_task
from stage7.env import Env, offline
from stage7.scenes import BASE, PANELS, language, starts


SPEC = ROOT / "stage7/protocol.json"
BANK = BASE / "rep1"
PROOF = BASE / "initial.json"
PARTS = BASE / "initial-parts"
HISTORY = (BASE / "dev", BASE.parent / "stage6c/check-01", BASE.parent / "stage6c/independent")
NATIVE = ROOT / "sim/.venv/Lib/site-packages/libero/libero/bddl_files/libero_object"
CODE = ("stage7/protocol.json", "stage7/verify_bank.py", "stage7/env.py",
        "stage7/worker7.py", "stage7/scenes.py", "stage7/objects.py",
        "stage7/platform_task.py", "stage7/assets/pad/landing_pad.xml",
        "stage4/common.py", "stage6/offline.py", "stage6/fast_sim.py",
        "stage6/fast_sim_worker.py", "stage6c/draw.py", "stage6c/consistent.py",
        "sim/client.py", "sim/multi_client.py", "sim/worker.py", "sim/multi_worker.py")


def _ranges(spec):
    paired, conf = spec["paired"], spec["confirmation"]
    if (paired["tasks"] != list(draw.TASKS) or paired["reset_seed"] != 1000
            or paired["warmup"] != 10 or paired["hz"] != 20 or conf["bank"] != BANK.name
            or conf["primary"] != ["clean", "delay"] or conf["secondary"] != list(PANELS[2:])
            or set(conf["rows_inclusive"]) != set(PANELS)):
        raise ValueError("Unexpected paired reset protocol")
    rows = {}
    for name in PANELS:
        lo, hi = conf["rows_inclusive"][name]
        if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi < conf["per_task"]:
            raise ValueError("Invalid panel limits")
        rows[name] = range(lo, hi + 1)
    if (rows["clean"] != rows["delay"]
            or sorted(i for p in PANELS if p != "delay" for i in rows[p]) != list(range(conf["per_task"]))):
        raise ValueError("Bad paired or disjoint panel coverage")
    return rows


def _native(task):
    return NATIVE / ("pick_up_the_" + objects.SOURCE[task] + "_and_place_it_in_the_basket.bddl")


def _hashes(paths):
    return {p.relative_to(ROOT).as_posix(): draw.sha(p.read_bytes()) for p in paths}


def _sources():
    paths = [ROOT / name for name in CODE] + [_native(t) for t in draw.TASKS]
    for folder in (BANK, *HISTORY):
        paths.extend(folder / name for name in ("manifest.json", "protocol.json", "attempts.jsonl"))
        paths.extend(folder / f"t{t}.npy" for t in draw.TASKS)
    return _hashes(paths)


def _custom(panel, task):
    """Recreate expected bytes in memory. Only a worker can publish a BDDL."""
    if panel not in ("object", "platform"):
        return {}
    original = _native(task).read_text(encoding="utf-8")
    if panel == "object":
        name = f"transfer_object_{task}_{objects.MESHES[task]}.bddl"
        expected = objects._description(task, original)
    else:
        name = platform_task.TASKS[task].replace(" ", "_") + ".bddl"
        expected = platform_task._render(task, original)
    path = BASE / "custom" / panel / name
    if path.read_bytes() != expected:
        raise ValueError(f"Different custom BDDL for {panel} task {task}")
    return {path.relative_to(ROOT).as_posix(): draw.sha(expected)}


def _separate(task, raw, historical, actual):
    # Ignore robot pose. Compare the seven qpos blocks, normalizing q versus -q.
    prior = {draw.layout(x) for bank in historical for x in bank}
    original = [draw.layout(x) for x in raw]
    if len(set(original)) != len(original) or prior.intersection(original):
        raise ValueError(f"Duplicate raw layout at task {task}")
    seen = {}
    for index, x in enumerate(actual):
        key = draw.layout(x)
        if key in prior or key in seen or (key != original[index] and key in original):
            raise ValueError(f"Duplicate adapted layout at task {task} init {index}")
        seen[key] = index


def check_layouts(spec, rows):
    conf, dev = spec["confirmation"], spec["development"]
    for folder, seed, count in ((BANK, conf["master_seed"], conf["per_task"]),
                                (HISTORY[0], dev["master_seed"], dev["rows_per_task"])):
        if read(folder / "protocol.json") != draw.protocol(seed, count):
            raise ValueError(f"Wrong native bank settings for {folder}")
        draw.check(folder, redraw=False)
    manifest = read(BANK / "manifest.json")
    for task in draw.TASKS:
        entry = manifest["banks"][task]
        if (entry["bddl_sha256"] != draw.sha(_native(task).read_bytes())
                or entry["instruction"] != language("clean", task)):
            raise ValueError(f"Native scene changed for task {task}")
        raw = draw.load_starts(BANK, task)
        actual = raw.copy()
        for panel in conf["secondary"]:
            idx = rows[panel]
            actual[idx] = starts(BANK, task, panel)[idx]
        historical = [draw.load_starts(folder, task) for folder in HISTORY]
        historical.append(starts(HISTORY[0], task, "dev"))
        _separate(task, raw, historical, actual)


def _observation(obs):
    """Same concatenation, dtype and SHA-256 as stage6b.trial.run_episode."""
    left, right, state = (np.asarray(obs[k]) for k in ("image", "image2", "state"))
    if (any(a.dtype != np.uint8 or a.shape != (256, 256, 3) for a in (left, right))
            or state.shape != (8,) or state.dtype != np.float32 or not np.isfinite(state).all()):
        raise ValueError("Bad camera or proprioceptive observation")
    return left.tobytes() + right.tobytes() + state.tobytes()


def _reset_twice(env, panel, task, indices):
    samples = []
    for i in indices:
        first = _observation(env.reset(init=i, task=task))
        if _observation(env.reset(init=i, task=task)) != first:
            raise ValueError(f"Unstable reset for {panel}, task {task}, init {i}")
        samples.append(dict(panel=panel, task=task, init=i, initial_hash=draw.sha(first)))
    return samples


def _check_samples(samples, rows, tasks=draw.TASKS):
    expected = [(p, t, i) for p in rows for t in tasks for i in rows[p]]
    if len(samples) != len(expected):
        raise ValueError("Missing or additional initial observations")
    seen, native = set(), {}
    for rec, (p, t, i) in zip(samples, expected):
        digest = rec["initial_hash"]
        if (rec != dict(panel=p, task=t, init=i, initial_hash=digest)
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError(f"Invalid sample for {p} {t} {i}")
        if p == "delay":
            if native[t, i] != digest:
                raise ValueError(f"Different clean and delay observations for {t} {i}")
        elif digest in seen:
            raise ValueError(f"Duplicate initial observation at {p} {t} {i}")
        else:
            seen.add(digest)
            if p == "clean":
                native[t, i] = digest


def _publish(path, value):
    # Complete temporary file plus atomic no-replace publication. Handles races
    # on Windows and accepts an existing file only if its bytes are identical.
    platform_task._install(path, draw.encoded(value))


def _panel(panel, indices, stamp):
    samples = []
    with ExitStack() as stack:
        env = None
        for task in draw.TASKS:
            path = PARTS / f"{panel}-t{task}.json"
            if path.exists():
                data = read(path)["samples"]
                status = "resumed"
            else:
                if env is None:
                    env = stack.enter_context(Env("rep1", panel))
                data = _reset_twice(env, panel, task, indices)
                status = "checked"
            if [(r["panel"], r["task"], r["init"]) for r in data] != [(panel, task, i) for i in indices]:
                raise ValueError(f"Bad task checkpoint {path}")
            _publish(path, dict(sources_sha256=stamp, custom=_custom(panel, task),
                                samples_sha256=draw.sha(draw.encoded(data)), samples=data))
            samples.extend(data)
            print(f"{status} {panel} task {task} pairs {len(data)}", flush=True)
    return samples


def verify(workers):
    spec = read(SPEC)
    rows = _ranges(spec)
    sources = _sources()
    check_layouts(spec, rows)
    stamp = draw.sha(draw.encoded(sources))
    if PROOF.exists():
        samples = read(PROOF)["samples"]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            groups = pool.map(lambda p: _panel(p, rows[p], stamp), PANELS)
            samples = [rec for group in groups for rec in group]
    _check_samples(samples, rows)
    if _sources() != sources:
        raise ValueError("A source or initial bank changed during verification")
    for panel in PANELS:
        for task in draw.TASKS:
            sources.update(_custom(panel, task))
    proof = dict(bank_sha256=sources["runs/stage7/rep1/manifest.json"], sources=sources,
                 samples=samples, samples_sha256=draw.sha(draw.encoded(samples)), resets_per_sample=2)
    _publish(PROOF, proof)
    print("PASS", len(samples), "paired resets,", len({x["initial_hash"] for x in samples}),
          "distinct observations", flush=True)


def main():
    offline()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    verify(parser.parse_args().workers)


if __name__ == "__main__":
    main()
