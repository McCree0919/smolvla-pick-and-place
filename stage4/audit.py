"""Independent CPU-only audit of raw Stage 4 evidence. Requires NumPy.

    python stage4/audit.py runs/stage4/final
    python stage4/audit.py runs/stage4/stress --verify

Checks recorded evidence without importing the controller, simulator or report code.
It does not re-run inference or physics, or establish independent provenance.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path, PureWindowsPath
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MAX_STEPS = 280
FORCE_OPEN = 14
NON_WORLD = {"fixed10", "fixed30", "heuristic"}
WORLD = {"adaptive", "recovery", "full", "guarded"}
KEY = ("task", "init", "seed", "arm")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def as_object(pairs):
    record = {}
    for name, value in pairs:
        check(name not in record, f"duplicate field {name}")
        record[name] = value
    return record


def read(text):
    data = json.loads(text, object_pairs_hook=as_object)
    check(isinstance(data, dict), "expected a JSON object")
    return data


def local(base, name, suffix=None):
    check(isinstance(name, str) and name, "expected a relative file path")
    rel = PureWindowsPath(name)
    check(not rel.anchor and ":" not in name and ".." not in rel.parts, f"invalid relative path {name}")
    path = base.joinpath(*rel.parts).resolve()
    check(path.is_relative_to(base) and path.is_file() and path.stat().st_size,
          f"missing, empty or external file {name}")
    check(suffix is None or path.suffix.lower() == suffix, f"expected a {suffix} file: {name}")
    return path


def count(x):
    return type(x) is int and x >= 0


def duration(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def verify_setup(root, setup):
    for field in ("tasks", "starts", "seeds", "arms"):
        values = setup[field]
        check(isinstance(values, list) and values, f"empty or invalid {field}")
        if field == "arms":
            check(all(isinstance(x, str) and x.strip() for x in values), "invalid controller name")
        else:
            check(all(map(count, values)), f"invalid {field}")
        check(len(values) == len(set(values)), f"duplicate {field}")
    files, policies, world = setup["files"], setup["policies"], setup["world"]
    check(isinstance(files, dict) and files, "missing source file hashes")
    check(isinstance(policies, dict) and set(policies) == set(map(str, setup["seeds"])),
          "policy keys do not match seeds")
    checked = {}

    def verify(name, digest):
        path = local(root, name)
        key = path.relative_to(root).as_posix()
        if key not in checked:
            checked[key] = sha(path)
        check(checked[key] == digest, f"SHA-256 mismatch for {name}")

    for name, digest in files.items():
        verify(name, digest)
    for model in [*policies.values(), world]:
        verify(model["path"], model["sha256"])
    if setup.get("formal"):
        name = "stage4/holdout.json" if "guarded" in setup["arms"] else "stage4/protocol.json"
        check(name in checked, "missing registered protocol hash")
        protocol = read((root / name).read_text(encoding="utf-8-sig"))
        variant = protocol["variants"]["stress" if setup["stress"] else "final"]
        for key in ("arms", "tasks", "seeds"):
            check(setup[key] == protocol[key], f"setup {key} differ from registered protocol")
        check(variant["starts"] == setup["starts"] and variant["stress"] is setup["stress"],
              "starts or stress flag differ from registered protocol")
    return checked


def validate_meta(row):
    for field in ("task", "init", "seed", "steps", "queries", "risk_checks", "retries"):
        check(count(row[field]), f"invalid {field}")
    check(isinstance(row["arm"], str) and type(row["success"]) is bool, "invalid controller or success flag")
    t, q = row["steps"], row["queries"]
    check(0 < q <= t <= MAX_STEPS, "invalid step or query count")
    check(row["success"] or t == MAX_STEPS, "unsuccessful episode before timeout")
    if "truncated" in row:
        check(row["truncated"] is (not row["success"]), "truncated flag inconsistent with outcome")
    times = row["latencies_ms"]
    check(isinstance(times, list) and len(times) == q and all(map(duration, times)), "invalid latencies_ms")
    if "model_ms" in row:
        model = row["model_ms"]
        check(isinstance(model, list) and len(model) == q and all(map(duration, model))
              and all(part <= total for part, total in zip(model, times)), "invalid model_ms")
    if row["arm"] in WORLD | NON_WORLD:
        check(row["risk_checks"] == (q if row["arm"] in WORLD else 0), "risk_checks mismatch")
    if "retry_steps" in row:
        retries = row["retry_steps"]
        check(isinstance(retries, list) and len(retries) == row["retries"] and all(map(count, retries))
              and retries == sorted(set(retries)), "invalid retry_steps")
    check(duration(row["seconds"]), "invalid seconds")
    return tuple(row[k] for k in KEY)


def check_intervention(action, requested, stress):
    expected = requested.copy()
    closes = np.flatnonzero(requested[:, 6] == 1)
    forced = 0
    if stress and len(closes):
        start = int(closes[0])
        forced = min(FORCE_OPEN, len(action) - start)
        expected[start:start + forced, 6] = -1
    check(np.array_equal(action, expected), "action differs from prescribed command or stress intervention")
    return forced, int(np.count_nonzero(action[:, 6] != requested[:, 6]))


def verify_plans(arrays, row):
    """Cross-check the optional query-level evidence written by rollout.py."""
    steps = arrays["query_steps"]
    if "query_rgb" in arrays:
        rgb = arrays["query_rgb"][0]
        check(np.array_equal(rgb[0], arrays["initial1"]) and np.array_equal(rgb[1], arrays["initial2"]),
              "initial query images differ from initial cameras")
    if "retry_steps" in arrays:
        retries = arrays["retry_steps"].tolist()
        check(retries == row["retry_steps"] and set(retries) <= set(steps.tolist()), "retry_steps mismatch")
    if "plans" not in arrays or "retry_steps" not in row:
        return
    plans = arrays["plans"]
    check((np.abs(plans) <= 1).all() and (np.abs(plans[..., 6]) == 1).all(), "invalid action plans")
    requested = arrays["requested"]
    for i, start in enumerate(steps):
        end = steps[i+1] if i+1 < len(steps) else len(requested)
        if start in row["retry_steps"]:
            check((requested[start:end, 6] == -1).all(), "gripper closed during retreat")
        else:
            check(np.array_equal(requested[start:end], plans[i, :end-start]), "requested differs from query plan")


def verify_trace(path, row, stress, formal=False):
    t, q = row["steps"], row["queries"]
    specs = {
        "action": ((t, 7), np.float32), "requested": ((t, 7), np.float32),
        "reward": ((t,), np.float32), "done": ((t,), np.bool_),
        "state": ((t+1, 8), np.float32),
        "initial1": ((256, 256, 3), np.uint8), "initial2": ((256, 256, 3), np.uint8),
        "query_steps": ((q,), np.int64), "horizons": ((q,), np.int64),
        "forecasts": ((q, 4, 6), np.float32),
    }
    arrays = {}
    with np.load(path, allow_pickle=False) as archive:
        check(len(set(archive.files)) == len(archive.files), "duplicate array in trace")
        extra = {"plans": ((q, 50, 7), np.float32), "query_rgb": ((q, 2, 256, 256, 3), np.uint8),
                 "retry_steps": ((row["retries"],), np.int64)}
        if formal:
            check(extra.keys() <= set(archive.files), "incomplete query-level evidence")
        specs.update({k: spec for k, spec in extra.items() if k in archive.files})
        for key in (*KEY, "success"):
            scalar = archive[key]
            check(scalar.shape == () and type(scalar.item()) is type(row[key]) and scalar.item() == row[key],
                  f"trace scalar {key} mismatch")
        for field, (shape, dtype) in specs.items():
            arr = archive[field]
            check(arr.shape == shape and arr.dtype == dtype, f"unexpected {field} shape or dtype")
            if dtype == np.float32:
                check(np.isfinite(arr).all(), f"non-finite {field}")
            arrays[field] = arr
    reward, done = arrays["reward"], arrays["done"]
    check(done[-1] and not done[:-1].any(), "invalid terminal flag position")
    check(not reward[:-1].any() and reward[-1] == float(row["success"]), "reward disagrees with outcome")
    digest = hashlib.sha256()
    for arr in (arrays["initial1"], arrays["initial2"], arrays["state"][0]):
        digest.update(arr.tobytes())
    check(digest.hexdigest() == row["initial_hash"], "initial_hash mismatch")
    steps, horizons = arrays["query_steps"], arrays["horizons"]
    check(steps[0] == 0 and (steps[1:] > steps[:-1]).all() and steps[-1] < t, "invalid query_steps")
    check(((horizons > 0) & (horizons <= 50)).all(), "horizon outside SmolVLA chunk")
    # Retries can add planned commands between consecutive policy queries.
    if not row["retries"]:
        check(np.array_equal(np.diff(steps), horizons[:-1]) and t - steps[-1] <= horizons[-1],
              "query spacing inconsistent with horizons")
    if row["arm"] in ("fixed10", "fixed30"):
        length = int(row["arm"][5:])
        check(np.array_equal(steps, np.arange(0, t, length)), "incorrect fixed query steps")
        check((horizons[:-1] == length).all() and horizons[-1] in (length, t - steps[-1]),
              "incorrect fixed horizon")
    forecasts = arrays["forecasts"]
    if row["arm"] in NON_WORLD:
        check(not forecasts.any(), "non-world controller contains forecasts")
    check(((forecasts[..., 4] >= 0) & (forecasts[..., 4] <= 1)).all()
          and (forecasts[..., 5] >= 0).all(), "invalid forecast risk or movement")
    requested = arrays["requested"]
    check((np.abs(requested) <= 1).all() and (np.abs(requested[:, 6]) == 1).all(),
          "out-of-range command or nonbinary gripper")
    forced, changed = check_intervention(arrays["action"], requested, stress)
    if "first_delayed" in row:
        first = row["first_delayed"]
        if forced:
            check(count(first) and first == int(np.flatnonzero(requested[:, 6] == 1)[0]),
                  "first_delayed does not match requested first close")
        elif first is not None:
            # Delay.apply sees a full proposed chunk, even when success ends it early.
            check(stress and count(first) and t <= first < min(MAX_STEPS, steps[-1] + horizons[-1]),
                  "unexpected first_delayed")
    verify_plans(arrays, row)
    return requested[0].copy(), forced, changed


def audit(run, root=ROOT):
    run, root = Path(run).resolve(), Path(root).resolve()
    setup_bytes = local(run, "setup.json").read_bytes()
    setup = read(setup_bytes.decode("utf-8-sig"))
    stress = setup.get("stress", run.name == "stress")
    check(type(stress) is bool, "invalid stress flag")
    if run.name in {"final", "stress"}:
        check(stress == (run.name == "stress"), "stress flag disagrees with run directory")
    files = verify_setup(root, setup)
    expected = set(itertools.product(*(setup[k] for k in ("tasks", "starts", "seeds", "arms"))))
    raw = local(run, "rollouts.jsonl").read_bytes()
    rows, scenes, first = {}, {}, {}
    traces, videos = {}, {}
    arms = {a: dict(episodes=0, successes=0, timeouts=0, steps=0, queries=0, retries=0,
                    risk_checks=0, interventions=0, forced_steps=0, changed_steps=0) for a in setup["arms"]}
    for lineno, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = read(line)
            key = validate_meta(row)
            check(key in expected and key not in rows, f"unexpected or duplicate rollout {key}")
            check(row.get("stress", stress) is stress, f"incorrect stress flag {key}")
            if setup.get("formal"):
                required = {"trace_sha256", "retry_steps", "model_ms", "stress", "first_delayed"}
                check(required <= row.keys(), f"missing metadata {sorted(required - row.keys())}")
            rows[key] = lineno
            path = local(run, row["trace"], ".npz")
            check(path not in traces, f"duplicate trace {path}")
            cmd, forced, changed = verify_trace(path, row, stress, setup.get("formal", False))
            traces[path] = sha(path)
            check(row.get("trace_sha256", traces[path]) == traces[path], f"trace digest mismatch {path}")
            if row.get("video") is not None:
                video = local(run, row["video"], ".mp4")
                check(video not in videos, f"duplicate video {video}")
                with video.open("rb") as stream:
                    check(stream.read(8)[4:] == b"ftyp", f"invalid MP4 header {video}")
                videos[video] = sha(video)
            check(scenes.setdefault(key[:2], row["initial_hash"]) == row["initial_hash"],
                  f"initial state differs across controllers or seeds at {key[:2]}")
            check(np.array_equal(first.setdefault(key[:3], cmd), cmd), f"first requested action differs at {key[:3]}")
            a = arms[row["arm"]]
            a["episodes"] += 1
            a["successes"] += row["success"]
            a["timeouts"] += not row["success"]
            for field in ("steps", "queries", "retries", "risk_checks"):
                a[field] += row[field]
            a["interventions"] += forced > 0
            a["forced_steps"] += forced
            a["changed_steps"] += changed
        except (ValueError, KeyError, TypeError, OverflowError, OSError, EOFError, zipfile.BadZipFile) as exc:
            raise ValueError(f"rollouts.jsonl:{lineno}: {exc}") from exc
    missing = expected.difference(rows)
    check(not missing, f"missing {len(missing)} rollouts: {sorted(missing)[:5]}")
    actual = {p.resolve() for p in run.rglob("*.npz")}
    check(actual == set(traces), f"unreferenced .npz files in {run}")
    for a in arms.values():
        a["success_rate"] = a["successes"] / a["episodes"]
    evidence = {p.relative_to(run).as_posix(): h for p, h in {**traces, **videos}.items()}
    return dict(ok=True, stress=stress, max_steps=MAX_STEPS, force_open_steps=FORCE_OPEN if stress else 0,
                episodes=len(rows), pairs=len(first), starts=len(scenes), traces=len(traces), videos=len(videos),
                setup_sha256=hashlib.sha256(setup_bytes).hexdigest(), rollouts_sha256=hashlib.sha256(raw).hexdigest(),
                arms=arms, files=files, evidence=evidence)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--verify", action="store_true", help="compare with existing audit.json without writing")
    args = parser.parse_args(argv)
    try:
        result = audit(args.run)
        target = args.run / "audit.json"
        if args.verify:
            check(read(target.read_text(encoding="utf-8")) == result, "audit.json differs from recomputation")
        else:
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(target)
        print(json.dumps({k: v for k, v in result.items() if k not in ("files", "evidence")}, indent=2))
    except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
