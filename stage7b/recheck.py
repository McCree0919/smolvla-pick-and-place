"""Verify both experiments and optionally export the follow-up after the physical audit.

Portable use requires only Python, NumPy, stage7/, and stage7b/. It authenticates
the score tables against the archived receipts. It cannot rerun the simulator.
"""
import argparse
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from stage7 import recheck as first
from stage7.recheck import (_require, _sha, _encode, _decode, _file_hash, _proof,
                            _reconcile, _keys, _is_digest, _manifest)
from stage7b.score import ARMS, analyze

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ("initial.json", "setup.json", "audit.json", "rows.json.gz", "results.json")
PROTOCOL = "e5c95e7cd464d3847808608f94ab876a3f0b6d12b106791aaa95bd720b4ffc65"


def inputs(root):
    first.check(root)
    spec_path = root / "stage7b/protocol.json"
    lock_path = root / "stage7b/lock.json"
    spec = _decode(spec_path.read_bytes())
    lock = _decode(lock_path.read_bytes())
    _require(lock["protocol_sha256"] == _file_hash(spec_path) == PROTOCOL, "Protocol mismatch")
    _require(spec["candidate_sha256"] == lock["study1"] == _file_hash(root / "stage7/candidate.json"),
             "Candidate mismatch")
    _require(lock["arms"] == list(ARMS) == spec["arms"] and lock["cases"] == 3840
             and lock["scored"] == 15360, "Design mismatch")
    sources = {name: _file_hash(root / name) for name in
               ("stage7b/lock.json", "stage7b/recheck.py", "stage7/stats.py")}
    for name, sha in lock["files"].items():
        if name.startswith(("stage7/", "stage7b/")):
            _require(".." not in Path(name).parts and (root/name).resolve().is_relative_to(root.resolve())
                     and sha == _file_hash(root / name), "Changed source " + name)
            sources[name] = sha
    _require("stage7b/score.py" in sources and "stage7b/execute.py" in sources,
             "Missing frozen scoring sources")
    # Map the two native panels to the shared audit format. For these panels
    # the actuator delay is constant, independent of a layout's sampling seed.
    design = dict(paired=dict(tasks=spec["draw"]["tasks"], **spec["paired"]),
                  confirmation=dict(primary=["clean", "delay"], secondary=[],
                                    rows_inclusive={p: [0, 95] for p in ("clean", "delay")}))
    return design, lock, sources


def checked_starts(root, design, lock, data):
    _require(_sha(data) == lock["files"]["runs/stage7b/initial.json"], "Stale reset evidence")
    doc = _decode(data)
    _require(all(lock["files"].get(k) == v for k, v in doc["sources"].items())
             and doc["samples_sha256"] == _sha(_encode(doc["samples"]))
             and doc["resets_per_sample"] == 2, "Reset inventory mismatch")
    seen = {r["initial_hash"] for r in _decode((root/"stage7/evidence/initial.json").read_bytes())["samples"]}
    starts = {}
    for key, row in zip((k[:3] for k in _keys(design) if k[3] == 42), doc["samples"], strict=True):
        p, t, i = key
        h = row["initial_hash"]
        _require(_is_digest(h) and _encode(row) == _encode(dict(panel=p, task=t, init=i, initial_hash=h)),
                 "Malformed reset record")
        if p == "clean":
            _require(h not in seen, "Repeated observation in fresh bank")
            seen.add(h)
        else:
            _require(h == starts["clean", t, i], "Delay reset differs")
        starts[key] = h
    return starts


def verify(root, payload, local=None):
    design, lock, sources = inputs(root)
    audit, setup = (_decode(payload[k]) for k in ("audit.json", "setup.json"))
    arms = _proof(design, lock, sources["stage7b/lock.json"], setup, audit)
    _require(arms == ARMS, "Unexpected arm order")
    starts = checked_starts(root, design, lock, payload["initial.json"])
    rows = _decode(gzip.decompress(payload["rows.json.gz"]))
    if local is not None:
        _reconcile(local, design, starts, audit, arms, rows)
    result = analyze(rows)
    _require(_encode(result) == payload["results.json"], "Score or gate mismatch")
    return result, _encode(_manifest(payload, sources))


def check(root=ROOT):
    root = Path(root)
    folder = root / "stage7b/evidence"
    _require(not folder.is_symlink() and folder.is_dir()
             and {x.name for x in folder.iterdir()} == set(PAYLOAD) | {"manifest.json"}
             and all(x.is_file() and not x.is_symlink() for x in folder.iterdir()), "Evidence inventory")
    result, manifest = verify(root, {k: (folder / k).read_bytes() for k in PAYLOAD})
    _require(manifest == (folder / "manifest.json").read_bytes(), "Evidence digest mismatch")
    return result


def export(root=ROOT):
    folder = root / "stage7b/evidence"
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    conf = root / "runs/stage7b/confirm"
    design, lock, sources = inputs(root)
    setup, audit = (conf / "setup.json").read_bytes(), (conf / "audit.json").read_bytes()
    _proof(design, lock, sources["stage7b/lock.json"], _decode(setup), _decode(audit))
    payload = {"setup.json": setup, "audit.json": audit, "initial.json": (conf.parent/"initial.json").read_bytes(),
               "rows.json.gz": gzip.compress((conf / "rows.json").read_bytes(), mtime=0),
               "results.json": (conf / "results.json").read_bytes()}
    _, payload["manifest.json"] = verify(root, payload, local=conf)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        draft = Path(tmp) / "evidence"
        draft.mkdir()
        for path, data in payload.items():
            (draft / path).write_bytes(data)
            _require(data == (draft / path).read_bytes(), "Staging mismatch")
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        draft.rename(folder)
    return check(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    result = export() if parser.parse_args().export else check()
    print("Verified 28,160 first-study and", result["n_scored"], "follow-up scores.")
    print("Follow-up passed:", result["passed"])
