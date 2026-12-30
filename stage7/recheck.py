"""Export or recompute the audited Stage 7 replication using only NumPy.

    python -B -m stage7.recheck --export   # once on the original host after audit.final
    python -B -m stage7.recheck            # portable statistics and integrity check

The export reconciles every audited case marker and its raw trajectory hash.
The archive carries the audit proof, fitted world model, split records, reset
proof and logical outcomes. It omits the large simulator traces, base policies
and training trajectories. Portable verification cannot independently rerun
physics or certify decisions from those omitted files. The checked-in hashes
bind the statistics to a particular archive, and are not a digital signature.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from stage7.score import _protocol, analyze


ROOT = Path(__file__).resolve().parents[1]
SPEC = "stage7/protocol.json"
LOCK = "stage7/candidate.json"
SOURCES = (SPEC, LOCK, "stage7/score.py", "stage7/stats.py", "stage7/objects.py",
           "stage7/scenes.py", "stage7/recheck.py")
FITTED = ("initial.json", "fit.json", "model.npz")
CONFIRMED = ("setup.json", "audit.json", "results.json")
PAYLOAD = (*FITTED, *CONFIRMED, "rows.json.gz", "summary.csv")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _decode(blob):
    def unique(pairs):
        doc = dict(pairs)
        _require(len(doc) == len(pairs), "Duplicate JSON key")
        return doc

    def reject(token):
        raise ValueError(f"Invalid JSON number {token}")

    return json.loads(blob, object_pairs_hook=unique, parse_constant=reject)


def _sha(blob):
    return sha256(blob).hexdigest()


def _is_digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _file_hash(path):
    h = sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _inputs(root):
    """Recheck registered code in the archive. Do not import the GPU driver."""
    spec, lock = (root / SPEC).read_bytes(), (root / LOCK).read_bytes()
    design, candidate = _protocol(_decode(spec)), _decode(lock)
    frozen = candidate["files"]
    _require(candidate["protocol_sha256"] == _sha(spec), "Changed protocol bytes")
    _require(set(SOURCES) - {LOCK, "stage7/recheck.py"} <= frozen.keys(), "Incomplete frozen scorer")
    _require({"full", "fixed", "direct", "script", "prior", "grasp", "transport", "shuffle"}
             <= candidate["arms"].keys(), "Incomplete registered ablations")
    checks = {LOCK: _sha(lock), SPEC: _sha(spec)}
    for name in set(SOURCES) | {key for key in frozen if key.startswith("stage7/")}:
        _require(re.fullmatch(r"stage7/(?:[\w-]+/)*[\w.-]+\.(?:py|json|xml)", name),
                 "Unexpected Stage 7 source path")
        checks[name] = _file_hash(root / name)
        if name in frozen:
            _require(checks[name] == frozen[name], "Frozen source mismatch " + name)
    return design, candidate, checks


def _keys(design):
    paired, study = design["paired"], design["confirmation"]
    for p in study["primary"] + study["secondary"]:
        lo, hi = study["rows_inclusive"][p]
        for t in paired["tasks"]:
            for i in range(lo, hi+1):
                for seed in paired["seeds"]:
                    yield p, t, i, seed


def _key(key):
    return "/".join(map(str, key))


def _proof(design, candidate, locked, setup, proof):
    """Refuse missing or incomplete audit proof before loading any scores."""
    _require(proof["ok"] is True and proof["lock"] == setup["lock"] == locked, "Incomplete or stale audit")
    arms = tuple(setup["arms"])
    _require(len(set(arms)) == len(arms) and set(arms) == set(candidate["arms"]), "Arm mismatch")
    cases = {_key(k) for k in _keys(design)}
    hashes = proof["case_sha256"]
    _require(set(hashes) == cases and all(map(_is_digest, hashes.values())), "Audit case manifest")
    _require(all(type(proof[k]) is int for k in ("cases", "scored", "physical", "reuse", "steps",
                                                  "unique_queries")), "Invalid audit counts")
    n, scored = len(cases), len(cases)*len(arms)
    _require(proof["cases"] == n and proof["scored"] == scored
             and n <= proof["physical"] <= scored and proof["reuse"] == scored-proof["physical"]
             and proof["physical"] <= proof["steps"] <= design["paired"]["steps"]*proof["physical"]
             and 0 < proof["unique_queries"] <= proof["steps"], "Inconsistent audit totals")
    return arms


def _starts(design, doc, frozen):
    samples = doc["samples"]
    _require(doc["resets_per_sample"] == 2 and doc["samples_sha256"] == _sha(_encode(samples)),
             "Inconsistent double-reset proof")
    _require(doc["bank_sha256"] == frozen["runs/stage7/rep1/manifest.json"]
             and all(frozen[k] == v for k, v in doc["sources"].items()), "Reset provenance")
    keys = [k[:3] for k in _keys(design) if k[-1] == design["paired"]["seeds"][0]]
    _require(len(samples) == len(keys), "Missing initial observations")
    seen, starts = set(), {}
    for (p, t, i), rec in zip(keys, samples):
        h = rec["initial_hash"]
        _require(_is_digest(h) and _encode(rec) == _encode(dict(panel=p, task=t, init=i, initial_hash=h)),
                 "Invalid initial observation record")
        if p == "delay":
            _require(starts["clean", t, i] == h, "Mismatched close conditions")
        else:
            _require(h not in seen, "Repeated observation")
            seen.add(h)
        starts[p, t, i] = h
    return starts


def _fit(fit, weights, frozen):
    _require(fit["model_sha256"] == _sha(weights), "Model / fit mismatch")
    for key in ("collector", "sources"):
        _require(all(frozen[k] == h for k, h in fit[key].items()), "Input provenance " + key)
    expected = {(t, i) for t in range(10) for i in range(40)}
    rows = fit["train_rows"] + fit["validation_rows"] + fit["skips"]
    _require(len(rows) == len(expected) and all(type(x) is int for row in rows for x in row)
             and {tuple(r) for r in rows} == expected and all(i < 32 for _, i in fit["train_rows"])
             and all(i >= 32 for _, i in fit["validation_rows"]), "Development split mismatch")
    _require(set(fit["files"]) == {f"t{t}_i{i}.json" for t, i in expected}
             and all(map(_is_digest, fit["files"].values())), "Missing development records")
    with np.load(io.BytesIO(weights), allow_pickle=False) as model:
        _require(bool(model.files) and len(model.files) == len(set(model.files)), "Model inventory")
        for key in model.files:
            arr = model[key]
            _require(arr.size and np.isfinite(arr).all(), "Invalid model array " + key)


def summary_csv(result):
    """One row per contrast, including secondary and ablation failures."""
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("panel", "contrast", "confirmatory", "pairs", "success", "failures",
                     "base_success", "base_failures", "wins", "losses", "net", "delta_pp",
                     "lower95_pp", "upper95_pp", "p_greater", "p_task", "seed_net",
                     "block_net", "condition_net", "mesh_net"))
    for panel in ("primary", "clean", "delay", "random", "object", "platform"):
        group = result["primary"] if panel == "primary" else result["panels"][panel]
        for label, c in sorted(group["comparisons"].items()):
            n, a, b = c["n"], c["success"], c["base_success"]
            writer.writerow((panel, label, int(c["confirmatory"]), n, a, n-a, b, n-b, c["wins"],
                             c["losses"], c["net"], c["pp"], *c.get("ci95_pp", ("", "")),
                             c.get("p_greater", ""), c.get("p_task", ""),
                             *(json.dumps(c[k], sort_keys=True) if k in c else "" for k in
                               ("seed_net", "block_net", "condition_net", "mesh_net"))))
    return out.getvalue().encode("utf-8")


def _case(marker, key, locked, initial, arms, expected_hash, trace):
    """Compare a local marker against the audited marker and the raw trace."""
    from stage7.scenes import disturbance
    _require(_sha(marker) == expected_hash, "Changed case marker " + _key(key))
    doc = _decode(marker)
    p, t, i, seed = key
    label = _key(key)
    latency = disturbance(970721, t, i, p)[2]
    header = dict(panel=p, task=t, init=i, seed=seed, lock=locked, delay=latency, initial_hash=initial)
    _require(_encode({k: doc[k] for k in header}) == _encode(header)
             and set(doc["arms"]) == set(arms), "Case identity mismatch " + label)
    _require(_file_hash(trace) == doc["trace_sha256"], "Raw trajectory mismatch " + label)
    rows, physical, steps = [], 0, 0
    for arm in arms:
        rec = doc["arms"][arm]
        owner = rec["owner"]
        _require(owner in arms and arms.index(owner) <= arms.index(arm)
                 and doc["arms"][owner]["owner"] == owner, "Invalid reuse " + label)
        _require(rec["arm"] == arm and rec["initial_hash"] == initial and type(rec["success"]) is bool
                 and type(rec["steps"]) is int and 1 <= rec["steps"] <= 280, "Malformed arm " + label)
        _require(all(rec[k] == doc["arms"][owner][k] for k in ("steps", "success", "queries")),
                 "Reused outcome mismatch " + label)
        if owner == arm:
            physical += 1
            steps += rec["steps"]
        rows.append(dict(panel=p, task=t, init=i, seed=seed, arm=arm, success=rec["success"]))
    return rows, physical, steps


def _reconcile(folder, design, starts, proof, arms, rows):
    """Rebuild the score grid only from already audited case files."""
    expected = set()
    count = steps = offset = 0
    for key in _keys(design):
        p, t, i, s = key
        name = f"t{t}_i{i}_s{s}"
        marker = folder / p / "cases" / (name + ".json")
        trace = folder / p / "traces" / (name + ".npz")
        expected.update((marker, trace))
        group, n, length = _case(marker.read_bytes(), key, proof["lock"], starts[key[:3]], arms,
                                 proof["case_sha256"][_key(key)], trace)
        _require(_encode(group) == _encode(rows[offset:offset+len(arms)]), "Changed scores " + _key(key))
        count += n
        steps += length
        offset += len(arms)
    actual = set(folder.glob("*/cases/*.json")) | set(folder.glob("*/traces/*.npz"))
    _require(actual == expected and len(rows) == offset and count == proof["physical"]
             and steps == proof["steps"], "Orphan files or inconsistent physical totals")


def _validate(root, payload, *, local=None):
    """Verify the frozen links and recompute all paired statistics."""
    design, candidate, sources = _inputs(root)
    frozen = candidate["files"]
    for name in FITTED:
        _require(_sha(payload[name]) == frozen["runs/stage7/"+name], "Changed " + name)
    _fit(_decode(payload["fit.json"]), payload["model.npz"], frozen)
    starts = _starts(design, _decode(payload["initial.json"]), frozen)
    proof, setup = _decode(payload["audit.json"]), _decode(payload["setup.json"])
    arms = _proof(design, candidate, sources[LOCK], setup, proof)
    rows = _decode(gzip.decompress(payload["rows.json.gz"]))
    if local is not None:
        _reconcile(local, design, starts, proof, arms, rows)
    result = analyze(rows, arms, design)
    _require(payload["results.json"] == _encode(result), "Recomputed results differ")
    _require(payload["summary.csv"] == summary_csv(result), "Recomputed summary differs")
    return result, sources


def _manifest(payload, sources):
    return dict(schema=1, files={k: _sha(v) for k, v in payload.items()}, sources=sources,
                raw_rows_sha256=_sha(gzip.decompress(payload["rows.json.gz"])),
                scope="Audited score recomputation only. Raw trajectories remain on the original host.")


def check(root=ROOT):
    root = Path(root)
    folder = root / "stage7/evidence"
    _require(folder.is_dir() and not folder.is_symlink()
             and {f.name for f in folder.iterdir()} == set(PAYLOAD) | {"manifest.json"}
             and all(f.is_file() and not f.is_symlink() for f in folder.iterdir()), "Evidence inventory")
    payload = {k: (folder / k).read_bytes() for k in PAYLOAD}
    manifest = (folder / "manifest.json").read_bytes()
    _, _, sources = _inputs(root)
    _require(manifest == _encode(_manifest(payload, sources)), "Archive digest mismatch")
    return _validate(root, payload)[0]


def export(root=ROOT):
    root = Path(root)
    dst = root / "stage7/evidence"
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    run = root / "runs/stage7"
    local = run / "confirm"
    design, candidate, sources = _inputs(root)
    # Never inspect interim scores or process a partial proof.
    setup = (local / "setup.json").read_bytes()
    proof = (local / "audit.json").read_bytes()
    _proof(design, candidate, sources[LOCK], _decode(setup), _decode(proof))
    payload = {name: (run / name).read_bytes() for name in FITTED}
    payload.update({"setup.json": setup, "audit.json": proof,
                    "results.json": (local / "results.json").read_bytes(),
                    "rows.json.gz": gzip.compress((local / "rows.json").read_bytes(), mtime=0)})
    payload["summary.csv"] = summary_csv(_decode(payload["results.json"]))
    result, verified = _validate(root, payload, local=local)
    _require(verified == sources, "Changed sources during export")
    payload["manifest.json"] = _encode(_manifest(payload, verified))
    # No final directory is visible until all files have been written and checked.
    with TemporaryDirectory(dir=dst.parent) as tmp:
        staging = Path(tmp) / "evidence"
        staging.mkdir()
        for name, data in payload.items():
            with (staging / name).open("xb") as stream:
                stream.write(data)
            _require((staging / name).read_bytes() == data, "Publication error " + name)
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(dst)
        staging.rename(dst)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    result = export() if args.export else check()
    print("Verified", result["n_scored"], "audited scores. Statistical gates passed:", result["passed"])
    print("No GPU, policy or simulator used. Portable verification checks scores and hashes only.")


if __name__ == "__main__":
    main()
