"""Double-check independent Stage 7C starts, before any controller runs.

First generate and independently redraw the native bank with stage6c.native.
Then run python -B -m stage7c.bank. Only pairwise, non-training resets are
issued here. Repeated invocations resume at immutable task boundaries.
"""
from contextlib import ExitStack

from stage4.common import ROOT, digest, read
from stage6c import draw
from stage7.archive import _install
from stage7.scenes import starts, language
from stage7.verify_bank import (HISTORY, BANK as FIRST, _check_samples, _reset_twice,
                               _native, _custom, _separate)
from stage7b import bank as second
from stage7c.env import Env, PANELS, ROWS, offline

HERE = ROOT / "stage7c"
BASE = ROOT / "runs/stage7c"
BANK = BASE / "bank"
PROOF = BASE / "initial.json"
SPEC = HERE / "protocol.json"
PREVIOUS_LOCK = second.HERE / "lock.json"


def _descriptions():
    """Validate Stage 7's immutable BDDLs; new workers use their own copies."""
    for panel in ("object", "platform"):
        for task in draw.TASKS:
            (name, checksum), = _custom(panel, task).items()
            original = ROOT / name
            yield original, BASE / "custom" / panel / original.name, checksum


def _history(task):
    # Check raw banks and actual layouts: the altered XY, physical meshes and
    # destination poses can differ from their underlying native draw. Include
    # both engineering transfer scenes as well as every development layout.
    past = [draw.load_starts(folder, task) for folder in (*HISTORY, FIRST, second.BANK)]
    past.append(starts(HISTORY[0], task, "dev"))
    past.extend(starts(FIRST, task, p) for p in ("random", "object", "platform"))
    past.extend(starts(HISTORY[1], task, p) for p in ("object", "platform"))
    return past


def inputs():
    # Stage 7B's preflight also authenticates the first study's frozen sources,
    # trained weights, task definitions and bank. Do not open scored cases.
    previous = read(PREVIOUS_LOCK)
    files_b = second.inputs()
    if (previous["study1"] != digest(ROOT / "stage7/candidate.json")
            or any(previous["files"].get(k) != v for k, v in files_b.items())
            or previous["files"]["runs/stage7b/initial.json"] != digest(second.PROOF)):
        raise ValueError("Previous frozen bank or candidate changed")
    if read(BANK / "protocol.json") != draw.protocol(970723, 144):
        raise ValueError("Wrong Stage 7C native bank")
    draw.check(BANK)
    manifest = read(BANK / "manifest.json")
    for task, item in enumerate(manifest["banks"]):
        if (item["bddl_sha256"] != digest(_native(task))
                or item["instruction"] != language("clean", task)):
            raise ValueError(f"Native scene mismatch for task {task}")
        raw = draw.load_starts(BANK, task)
        actual = raw.copy()
        for panel in ("random", "object", "platform"):
            idx = ROWS[panel]
            actual[idx] = starts(BANK, task, panel)[idx]
        _separate(task, raw, _history(task), actual)
    files = [HERE / name for name in ("protocol.json", "__init__.py", "bank.py", "worker.py", "env.py")]
    files += [BANK / f"t{i}.npy" for i in draw.TASKS]
    files += [BANK / name for name in ("manifest.json", "protocol.json", "attempts.jsonl")]
    files += [ROOT / "stage6b/paths.py", ROOT / "stage7/candidate.json", PREVIOUS_LOCK,
              second.HERE / "bank.py", second.PROOF, FIRST.parent / "initial.json"]
    for _, copied, expected in _descriptions():
        if digest(copied) != expected:
            raise ValueError("Transfer BDDL drift")
        files.append(copied)
    return {x.relative_to(ROOT).as_posix(): digest(x) for x in files}


def proof(samples, sources):
    _check_samples(samples, ROWS)
    seen = {r["initial_hash"] for old in (FIRST.parent / "initial.json", second.PROOF)
            for r in read(old)["samples"]}
    if any(row["initial_hash"] in seen for row in samples):
        raise ValueError("Observation overlaps an earlier Stage 7 study")
    return dict(sources=sources, samples=samples, resets_per_sample=2,
                samples_sha256=draw.sha(draw.encoded(samples)))


def prepare():
    # Never ask a worker to publish anything in a frozen study's directory.
    for original, copied, expected in _descriptions():
        data = original.read_bytes()
        if draw.sha(data) != expected:
            raise ValueError("Source BDDL changed")
        _install(copied, data)
    sources = inputs()
    stamp = draw.sha(draw.encoded(sources))
    samples = []
    for panel in PANELS:
        with ExitStack() as stack:
            env = None
            for task in draw.TASKS:
                path = BASE / "parts" / f"{panel}-t{task}.json"
                if path.exists():
                    block = read(path)["samples"]
                else:
                    if env is None:
                        env = stack.enter_context(Env(panel))
                    block = _reset_twice(env, panel, task, ROWS[panel])
                wanted = [(panel, task, i) for i in ROWS[panel]]
                if [(r["panel"], r["task"], r["init"]) for r in block] != wanted:
                    raise ValueError("Reset checkpoint keys changed")
                _install(path, draw.encoded(dict(sources=stamp, samples=block,
                                               samples_sha256=draw.sha(draw.encoded(block)))))
                samples.extend(block)
                print("Verified resets", panel, task, len(samples), flush=True)
    if inputs() != sources:
        raise ValueError("Inputs changed during preflight")
    _install(PROOF, draw.encoded(proof(samples, sources)))
    print("Verified 1440 distinct layouts, 2400 panel samples, two resets per sample.")


if __name__ == "__main__":
    offline()
    prepare()
