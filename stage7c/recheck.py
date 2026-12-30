"""Portable replication 3 checks, after recomputing studies 1 and 2.

    python -B -m stage7c.recheck --export   # once after the full local audit
    python -B -m stage7c.recheck            # clean repository and NumPy

Export reconciles every local marker and trace against the completed audit.
The portable check verifies hashes, splits, calibration bookkeeping, reset
receipts and paired outcomes. It does not rerun physics, training or inference.
"""
import argparse
import gzip
import io
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np

from stage7.recheck import (_decode, _encode, _file_hash, _is_digest, _key, _keys,
                            _manifest, _proof, _require, _sha, summary_csv)
from stage7b import recheck as second
from stage7c.score import ARMS, DESIGN, N_CASES, N_SCORED, SEEDS, TASKS, analyze


ROOT = Path(__file__).resolve().parents[1]
SPEC = "stage7c/protocol.json"
LOCK = "stage7c/lock.json"
MASTER = 970723
PROTOCOL = "3265dd255617193fa564d600ee007db9d978308d94d2c845e6e666dfa1883002"
PREVIOUS = ("stage7", "stage7b")
FITTED = ("model.npz", "initial.json", "fit.json", "pilot.json")
PAYLOAD = (*FITTED, "setup.json", "audit.json", "rows.json.gz", "results.json", "summary.csv")
GRID = (0., .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)


def _regular(root, name):
    parts = PurePosixPath(name).parts
    _require(parts and name == "/".join(parts) and ".." not in parts
             and not any(c in name for c in ("\\", ":")), "Invalid source path")
    path = root / name
    _require(path.resolve() == root.resolve() / name and path.is_file(), "Missing or linked file " + name)
    return path


def inputs(root):
    """The earlier archives are immutable inputs, never additional observations."""
    second.check(root)
    spec_bytes = _regular(root, SPEC).read_bytes()
    lock_bytes = _regular(root, LOCK).read_bytes()
    spec, lock = _decode(spec_bytes), _decode(lock_bytes)
    _require(lock["protocol_sha256"] == _sha(spec_bytes) == PROTOCOL
             and spec["sequence"] == 3 and spec["master_seed"] == MASTER
             and _encode(spec["design"]) == _encode(DESIGN), "Protocol mismatch")
    _require(lock["arms"] == list(ARMS) and lock["cases"] == N_CASES
             and lock["scored"] == N_SCORED, "Wrong locked grid")
    files = lock["files"]
    _require(lock["study1"] == files["stage7/candidate.json"]
             and lock["study2"] == files["stage7b/lock.json"], "Wrong study linkage")
    sources = {LOCK: _sha(lock_bytes), SPEC: _sha(spec_bytes)}
    for name in ("stage7c/recheck.py", "stage7/evidence/manifest.json", "stage7b/evidence/manifest.json"):
        sources[name] = _file_hash(_regular(root, name))
    for name, digest in files.items():
        _require(_is_digest(digest), "Invalid lock digest")
        if not name.startswith("runs/"):
            _require(_file_hash(_regular(root, name)) == digest, "Changed frozen input " + name)
            sources[name] = digest
    _require({SPEC, "stage7c/score.py", "stage7c/execute.py", "stage7c/world.py",
              "stage7c/fit.py", "stage7c/bank.py", "stage6b/paths.py"} <= files.keys(),
             "Missing frozen source")
    return lock, sources


def _checked_starts(root, files, data):
    initial = _decode(data)
    samples = initial["samples"]
    _require(initial["resets_per_sample"] == 2 and initial["samples_sha256"] == _sha(_encode(samples))
             and all(files.get(k) == h for k, h in initial["sources"].items()), "Reset proof mismatch")
    seen, starts = set(), {}
    for study in PREVIOUS:
        historical = _regular(root, study + "/evidence/initial.json").read_bytes()
        _require(files["runs/" + study + "/initial.json"] == _sha(historical), "Stale historical resets")
        seen.update(r["initial_hash"] for r in _decode(historical)["samples"])
    expected = [k[:3] for k in _keys(DESIGN) if k[3] == SEEDS[0]]
    _require(len(samples) == len(expected), "Incomplete reset coverage")
    for (p, t, i), row in zip(expected, samples):
        digest = row["initial_hash"]
        _require(_is_digest(digest) and _encode(row) == _encode(
            dict(panel=p, task=t, init=i, initial_hash=digest)), "Invalid sample identity")
        if p == "delay":
            _require(starts["clean", t, i] == digest, "Different clean and delay starts")
        else:
            _require(digest not in seen, "Overlapping reset observation")
            seen.add(digest)
        starts[p, t, i] = digest
    return starts


def _calibration(root, fit, model):
    """Verify the parent model, development partition and selection on logged metrics."""
    _require(fit["model_sha256"] == _sha(model), "Changed calibrated model")
    for name, expected in fit["sources"].items():
        if name in ("runs/stage7/model.npz", "runs/stage7/fit.json"):
            name = "stage7/evidence/" + PurePosixPath(name).name
        _require(name.startswith(("stage7c/", "stage7/")) and
                 _file_hash(_regular(root, name)) == expected, "Changed calibration source " + name)
    _require({"runs/stage7/model.npz", "runs/stage7/fit.json"} <= fit["sources"].keys(),
             "Unlinked original model")
    parent = _decode(_regular(root, "stage7/evidence/fit.json").read_bytes())
    for start, end, kind, original in ((0, 32, "train", "train_rows"),
                                       (32, 40, "calibration", "validation_rows")):
        ids = [[t, i] for t in TASKS for i in range(start, end)]
        _require(_encode(fit[kind]) == _encode(ids) == _encode(parent[original]), "Split mismatch " + kind)
    grid = fit["grid"]
    _require(tuple(x["weight"] for x in grid) == GRID and all(x["n"] == 80 for x in grid),
             "Incomplete calibration grid")
    best = min((x for x in grid if x["weight"] > 0),
               key=lambda x: (-x["both"], -x["carry"], x["selected_mm"], x["weight"]))
    _require(_encode(fit["selected"]) == _encode(best) and best["weight"] == .2,
             "Unexpected calibration choice")
    with np.load(root / "stage7/evidence/model.npz", allow_pickle=False) as base, \
         np.load(io.BytesIO(model), allow_pickle=False) as calibrated:
        _require(len(calibrated.files) == len(base.files)+1
                 and set(calibrated.files) == set(base.files) | {"weight"}, "Model keys")
        w = calibrated["weight"]
        _require(w.shape == () and w.dtype == np.float64 and float(w) == best["weight"], "Weight mismatch")
        for name in base.files:
            a, b = base[name], calibrated[name]
            _require(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(),
                     "Changed network array " + name)


def _case(blob, trace, key, audit, start):
    # Replication 1's _case hardcodes a different disturbance seed.
    from stage7.scenes import disturbance
    p, t, i, s = key
    label = _key(key)
    _require(_sha(blob) == audit["case_sha256"][label], "Changed marker " + label)
    doc = _decode(blob)
    header = dict(panel=p, task=t, init=i, seed=s, lock=audit["lock"], initial_hash=start,
                  delay=disturbance(MASTER, t, i, p)[2])
    _require(_encode({k: doc[k] for k in header}) == _encode(header) and set(doc["arms"]) == set(ARMS),
             "Wrong scene, delay or arms " + label)
    _require(_file_hash(trace) == doc["trace_sha256"], "Changed physical trace " + label)
    rows, count, steps = [], 0, 0
    for name in ARMS:
        rec = doc["arms"][name]
        owner = rec["owner"]
        _require(owner in ARMS and ARMS.index(owner) <= ARMS.index(name)
                 and doc["arms"][owner]["owner"] == owner, "Invalid reuse " + label)
        _require(rec["arm"] == name and rec["initial_hash"] == start and type(rec["success"]) is bool
                 and type(rec["steps"]) is int and 1 <= rec["steps"] <= DESIGN["paired"]["steps"]
                 and type(rec["queries"]) is int and 1 <= rec["queries"] <= rec["steps"], "Invalid arm " + label)
        _require(all(rec[k] == doc["arms"][owner][k] for k in ("steps", "success", "queries")),
                 "Conflicting reused result " + label)
        if owner == name:
            count += 1
            steps += rec["steps"]
        rows.append(dict(panel=p, task=t, init=i, seed=s, arm=name, success=rec["success"]))
    return rows, count, steps


def _reconcile(local, starts, audit, rows):
    expected = set()
    physical = steps = offset = 0
    for key in _keys(DESIGN):
        panel, task, init, seed = key
        name = f"t{task}_i{init}_s{seed}"
        marker = local / panel / "cases" / (name + ".json")
        trace = local / panel / "traces" / (name + ".npz")
        expected.update((marker, trace))
        group, count, length = _case(marker.read_bytes(), trace, key, audit, starts[key[:3]])
        _require(_encode(rows[offset:offset+len(ARMS)]) == _encode(group), "Changed outcomes " + _key(key))
        physical += count
        steps += length
        offset += len(group)
    actual = set(local.glob("*/cases/*.json")) | set(local.glob("*/traces/*.npz"))
    _require(actual == expected and physical == audit["physical"] and steps == audit["steps"]
             and offset == len(rows) == N_SCORED, "Inconsistent physical totals or orphan files")


def _audit(payload, lock, sources):
    setup, audit = (_decode(payload[k]) for k in ("setup.json", "audit.json"))
    _require(_proof(DESIGN, lock, sources[LOCK], setup, audit) == ARMS, "Wrong arm order")
    return audit


def _verify(root, payload, lock, sources, local=None):
    audit = _audit(payload, lock, sources)
    for name in FITTED:
        _require(lock["files"]["runs/stage7c/" + name] == _sha(payload[name]), "Changed " + name)
    _require(bool(_decode(payload["pilot.json"])), "Missing development pilot")
    _calibration(root, _decode(payload["fit.json"]), payload["model.npz"])
    starts = _checked_starts(root, lock["files"], payload["initial.json"])
    rows = _decode(gzip.decompress(payload["rows.json.gz"]))
    if local is not None:
        _reconcile(local, starts, audit, rows)
    result = analyze(rows)
    _require(payload["results.json"] == _encode(result), "Changed results or gates")
    _require(payload["summary.csv"] == summary_csv(result), "Changed summary")
    return result, _encode(_manifest(payload, sources))


def check(root=ROOT):
    root = Path(root)
    lock, sources = inputs(root)
    folder = root / "stage7c/evidence"
    _require(folder.is_dir() and not folder.is_symlink()
             and {p.name for p in folder.iterdir()} == set(PAYLOAD) | {"manifest.json"}
             and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()), "Evidence inventory")
    payload = {k: (folder / k).read_bytes() for k in PAYLOAD}
    result, manifest = _verify(root, payload, lock, sources)
    _require(manifest == (folder / "manifest.json").read_bytes(), "Changed archive manifest")
    return result


def export(root=ROOT):
    root = Path(root)
    folder = root / "stage7c/evidence"
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    lock, sources = inputs(root)
    run = root / "runs/stage7c"
    conf = run / "confirm"
    payload = {k: (conf / k).read_bytes() for k in ("setup.json", "audit.json")}
    # Do not read outcome tables until all 4,800 cases have a successful audit.
    _audit(payload, lock, sources)
    for name, expected in lock["files"].items():
        _require(_file_hash(_regular(root, name)) == expected, "Local source drift " + name)
    payload.update({name: (run / name).read_bytes() for name in FITTED})
    payload["rows.json.gz"] = gzip.compress((conf / "rows.json").read_bytes(), mtime=0)
    payload["results.json"] = (conf / "results.json").read_bytes()
    payload["summary.csv"] = summary_csv(_decode(payload["results.json"]))
    result, manifest = _verify(root, payload, lock, sources, local=conf)
    _require(all(_file_hash(_regular(root, n)) == h for n, h in sources.items()), "Source drift during export")
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staging = Path(tmp) / "evidence"
        staging.mkdir()
        for name, blob in {**payload, "manifest.json": manifest}.items():
            with (staging / name).open("xb") as f:
                f.write(blob)
            _require((staging / name).read_bytes() == blob, "Staging error " + name)
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        staging.rename(folder)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    result = export() if parser.parse_args().export else check()
    print("Verified all three studies with", result["n_scored"], "outcomes in study 3.")
    print("Study 3 gates passed:", result["passed"])
