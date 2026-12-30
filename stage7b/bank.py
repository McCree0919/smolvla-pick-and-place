"""Verify fresh starts and both camera feeds before locking the follow-up."""
from stage4.common import ROOT, digest, read
from stage6c import draw
from stage7.archive import _install
from stage7.freeze import verify_lock
from stage7.scenes import starts, language
from stage7.verify_bank import (HISTORY, BANK as OLD, _check_samples, _reset_twice,
                               _native, _separate)
from stage7b.env import Env, PANELS, offline

HERE = ROOT / "stage7b"
BASE = ROOT / "runs/stage7b"
BANK = BASE / "bank"
PROOF = BASE / "initial.json"
SPEC = HERE / "protocol.json"
SPEC_SHA = "e5c95e7cd464d3847808608f94ab876a3f0b6d12b106791aaa95bd720b4ffc65"
ROWS = {p: range(96) for p in PANELS}


def inputs():
    if digest(SPEC) != SPEC_SHA or verify_lock() != read(SPEC)["candidate_sha256"]:
        raise ValueError("Registered study or previous weights changed")
    if read(BANK / "protocol.json") != draw.protocol(970722, 96):
        raise ValueError("Wrong native bank")
    draw.check(BANK)
    manifest = read(BANK / "manifest.json")
    for task, item in enumerate(manifest["banks"]):
        if (item["bddl_sha256"] != digest(_native(task))
                or item["instruction"] != language("clean", task)):
            raise ValueError("Native scene mismatch")
        raw = draw.load_starts(BANK, task)
        historical = [draw.load_starts(folder, task) for folder in (*HISTORY, OLD)]
        historical.append(starts(HISTORY[0], task, "dev"))
        historical.extend(starts(OLD, task, panel) for panel in ("random", "object", "platform"))
        _separate(task, raw, historical, raw)
    files = [HERE / name for name in ("protocol.json", "__init__.py", "bank.py", "worker.py", "env.py")]
    files += [BANK / f"t{i}.npy" for i in draw.TASKS]
    files += [BANK / name for name in ("manifest.json", "protocol.json", "attempts.jsonl")]
    files += [ROOT / "stage6b/paths.py", ROOT / "stage7/candidate.json"]
    return {x.relative_to(ROOT).as_posix(): digest(x) for x in files}


def proof(samples, sources):
    _check_samples(samples, ROWS)
    seen = {x["initial_hash"] for x in read(OLD.parent / "initial.json")["samples"]}
    if any(row["initial_hash"] in seen for row in samples):
        raise ValueError("Observation overlaps first study")
    return dict(sources=sources, samples=samples, resets_per_sample=2,
                samples_sha256=draw.sha(draw.encoded(samples)))


def prepare():
    sources = inputs()
    stamp = draw.sha(draw.encoded(sources))
    samples = []
    for panel in PANELS:
        with Env(panel) as env:
            for task in draw.TASKS:
                path = BASE / "parts" / f"{panel}-t{task}.json"
                if not path.exists():
                    block = _reset_twice(env, panel, task, ROWS[panel])
                    _install(path, draw.encoded(dict(sources=stamp, samples=block)))
                part = read(path)
                if part["sources"] != stamp:
                    raise ValueError("Reset source drift")
                samples.extend(part["samples"])
                print("Verified resets", panel, task, len(samples), flush=True)
    if inputs() != sources:
        raise ValueError("Inputs changed during preflight")
    _install(PROOF, draw.encoded(proof(samples, sources)))
    print("Verified 960 fresh starts in both conditions, two resets per case.")


if __name__ == "__main__":
    offline()
    prepare()
