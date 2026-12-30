"""CPU audit of Stage 5 evidence, without re-running policy inference or simulation.

    python -m stage5.verify runs/stage5/confirm
    python -m stage5.verify runs/stage5/pilot --dev
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from stage4 import audit as base
from stage4.audit import check
from stage5.control import Control


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "stage5/protocol.json"
REQUIRED = {"stage5/runner.py", "stage5/rollout.py", "stage5/control.py", "stage5/local.py",
            "stage5/target.py", "runs/stage5/transition.npz", "runs/stage5/target.npz"}
ARMS = {"heuristic", "hold", "guided", "servo"}
SPLITS = {"final", "stress"}


def read(path):
    return base.read(path.read_text(encoding="utf-8-sig"))


def check_design(setup, split, protocol):
    """The shared runner keeps formal=False to avoid binding the Stage 4 protocol."""
    check(setup["formal"] is False, "wrong legacy protocol flag")
    check(split in SPLITS and setup["stress"] is (split == "stress"), "invalid split or stress flag")
    files = setup["files"]
    check(isinstance(files, dict) and not REQUIRED.difference(files),
          "missing Stage 5 source or model hashes")
    check(setup["arms"] and set(setup["arms"]) <= ARMS, "unexpected Stage 5 controller")
    if protocol is not None:
        check(PROTOCOL in files, "missing registered protocol hash")
        check(set(setup["arms"]) == ARMS, "expected four registered controllers")
        check(split in protocol["splits"], "split is not registered")
        for key in ("tasks", "starts", "seeds", "arms"):
            check(setup[key] == protocol[key], f"registered {key} mismatch")


def check_row(row, stress):
    check(row["stress"] is stress and "first_delayed" in row, "incorrect or missing delay metadata")
    check(base.duration(row["target_ms"]), "invalid target timing")
    check(isinstance(row["feedback_with_sim_ms"], list)
          and len(row["feedback_with_sim_ms"]) == row["queries"]
          and all(map(base.duration, row["feedback_with_sim_ms"])), "invalid feedback timing")
    check(row["model_ms"] == [0.] * row["queries"], "unexpected legacy model timing")
    events = row["events"]
    check(isinstance(events, list) and all(
        isinstance(x, list) and len(x) == 2 and isinstance(x[0], str) and base.count(x[1])
        for x in events) and len(events) == row["risk_checks"], "invalid event metadata")


def replay(row, data, target_model, local_model):
    """Rebuild the controller from raw plans and causally revealed sensor history."""
    arm, total, queries = row["arm"], row["steps"], row["queries"]
    check(arm in ARMS and 0 < queries <= total <= 280, "invalid rollout bounds")
    raw, state, saved = data["raw_plans"], data["state"], data["plans"]
    check(raw.shape == (queries, 50, 7) and raw.dtype == np.float32 and np.isfinite(raw).all()
          and (np.abs(raw) <= 1).all() and (np.abs(raw[..., 6]) == 1).all(), "invalid raw plans")
    check(state.shape == (total+1, 8) and saved.shape == raw.shape, "invalid replay dimensions")
    check(not data["forecasts"].any(), "unexpected Stage 4 forecasts")
    vision = arm in ("guided", "servo")
    goal = target_model(data["initial1"], row["task"]) if vision else np.zeros(3)
    check(goal.shape == (3,) and np.isfinite(goal).all() and np.array_equal(goal, data["target"]),
          "saved target differs from first-frame prediction")
    control = Control(arm, goal, local_model)
    history, commands, blocks, retries = [state[0]], [], [], []
    starts, horizons = data["query_steps"], data["horizons"]

    def issue(proposed):
        # The controller receives no future state, recorded event or recorded block boundary.
        now = len(commands)
        n = min(len(proposed), total - now, 50 - (now - start))
        check(n > 0, "empty command or command past terminal")
        commands.extend(proposed[:n])
        history.extend(state[now+1:now+n+1])
        blocks.append(now+n)
        return now+n == total or now+n-start == 50

    for i, plan in enumerate(raw):
        start = len(commands)
        check(start < total and starts[i] == start, f"query start mismatch at query {i}")
        if control.execute(plan.copy(), history, commands, len(retries), issue):
            retries.append(start)
        n = len(commands) - start
        check(1 <= n <= 50 and n == horizons[i], f"horizon mismatch at query {i}")
        expected = plan.copy()
        expected[:n] = commands[start:]
        check(np.array_equal(saved[i], expected), f"executed plan mismatch at query {i}")
    check(len(commands) == total and np.array_equal(commands, data["requested"]),
          "controller requests do not match recorded requests")
    recorded = data["blocks"]
    check(recorded.dtype.kind in "iu" and np.array_equal(blocks, recorded), "feedback block mismatch")
    check(retries == row["retry_steps"] == data["retry_steps"].tolist()
          and len(retries) == row["retries"], "recomputed retries differ")
    check(control.events == row["events"], "recomputed events differ")
    return raw[0].copy(), len(blocks), vision


def check_pair(scenes, plans, row, first):
    identity = row["task"], row["init"]
    key = (*identity, row["seed"])
    check(scenes.setdefault(identity, row["initial_hash"]) == row["initial_hash"],
          f"different initial image or state at {identity}")
    check(np.array_equal(plans.setdefault(key, first), first), f"different first raw plan at {key}")


def check_split(folder, result, models, scenes, plans):
    """The shared audit already checked hashes, shapes, actions, delays, terminal flags and coverage."""
    raw = (folder / "rollouts.jsonl").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == result["rollouts_sha256"], "log changed during audit")
    counts = {arm: Counter() for arm in result["arms"]}
    for i, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = base.read(line)
            check_row(row, result["stress"])
            path = base.local(folder, row["trace"], ".npz")
            check(row["trace_sha256"] == result["evidence"][path.relative_to(folder).as_posix()],
                  "trace digest mismatch")
            base.verify_trace(path, row, result["stress"], formal=True)
            with np.load(path, allow_pickle=False) as data:
                initial, blocks, vision = replay(row, data, *models)
            check_pair(scenes, plans, row, initial)
            c = counts[row["arm"]]
            c.update(episodes=1, queries=row["queries"], blocks=blocks, target_predictions=int(vision),
                     retries=row["retries"])
            c.update(name for name, _ in row["events"])
        except (ValueError, KeyError, TypeError, IndexError, OSError, EOFError, zipfile.BadZipFile) as exc:
            raise ValueError(f"{folder.name}/rollouts.jsonl:{i}: {exc}") from exc
    return {arm: dict(c) for arm, c in counts.items()}


def verify(directory, dev=False):
    from stage5.local import Local
    from stage5.target import Target

    directory = Path(directory).resolve()
    protocol = None if dev else read(ROOT / PROTOCOL)
    if dev and (directory / "setup.json").is_file():
        splits, directory = [directory.name], directory.parent
    else:
        splits = sorted(d.name for d in directory.iterdir() if d.is_dir() and (d / "setup.json").is_file())
        check(splits and set(splits) <= SPLITS, "missing or unrecognized experiment splits")
    if protocol is not None:
        check(sorted(protocol["splits"]) == splits == sorted(SPLITS), "registered splits mismatch")
    results, scenes, plans = {}, {}, {}
    setup0 = None
    models = None
    for split in splits:
        folder = directory / split
        setup = read(folder / "setup.json")
        check_design(setup, split, protocol)
        if setup0 is None:
            setup0 = setup
        else:
            for key in ("tasks", "starts", "seeds", "arms", "files", "policies", "world"):
                check(setup[key] == setup0[key], f"cross-split {key} mismatch")
        result = base.audit(folder, ROOT)
        if models is None:
            models = Target(), Local()
        result["replay"] = check_split(folder, result, models, scenes, plans)
        result["protocol"] = PROTOCOL if protocol is not None else None
        result["verified_splits"] = splits
        results[split] = result
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dev", action="store_true", help="allow a pilot split or single controller")
    parser.add_argument("--verify", action="store_true", help="compare existing audits without writing")
    args = parser.parse_args(argv)
    try:
        reports = verify(args.directory, args.dev)
        root = args.directory.resolve()
        if args.dev and (root / "setup.json").is_file():
            root = root.parent
        for split, result in reports.items():
            output = root / split / "audit5.json"
            if args.verify:
                check(read(output) == result, f"{output} differs from recomputation")
            else:
                tmp = output.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                tmp.replace(output)
            print(split, result["episodes"], "episodes verified", result["replay"])
    except (ValueError, KeyError, OSError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
