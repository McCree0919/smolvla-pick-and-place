"""Audit a completed two-arm LIBERO evaluation without importing Torch or using a GPU.

    python audit.py runs/final --output runs/final/audit.json

Checks saved evidence for internal consistency. This does not re-run physics or inference.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from trajectories import read_episode

ROOT = Path(__file__).resolve().parent
HORIZON = 8
SOURCES = {"inference.py", "evaluate.py", "policy.py", "sim/worker.py", "sim/client.py"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    check(isinstance(record, dict), f"{path}: expected JSON object")
    return record


def check_setup(root, setup):
    path = root / "protocol.json"
    protocol = load(path)
    check(sha(path) == setup["protocol_sha256"], "protocol.json hash mismatch")
    check(setup["split"] == "evaluation", "expected a final evaluation run")
    starts = protocol["evaluation"]
    check(isinstance(starts, list) and starts and all(type(i) is int and i >= 0 for i in starts),
          "invalid protocol starts")
    check(len(set(starts)) == len(starts) and set(starts).isdisjoint(protocol["development"]),
          "duplicate starts or development overlap")
    check(setup["starts"] == starts, "setup starts differ from protocol")
    arms = protocol["arms"]
    check(len(arms) == 2 and arms == setup["arms"], "expected both protocol arms")
    check(all(type(n) is int and 0 < n <= protocol["chunk_length"] for n in arms.values()),
          "invalid execution horizon")
    check(SOURCES.issubset(setup["files"]), "setup lacks required code hashes")
    for name, digest in setup["files"].items():
        check(sha(root / name) == digest, f"{name} hash mismatch")

    checkpoint = root / setup["checkpoint"]
    training = load(checkpoint / "training.json")
    check(sha(checkpoint / "model.safetensors") == setup["sha256"] == training["sha256"],
          "model hash mismatch")
    check(training["instruction"] == protocol["instruction"], "training instruction mismatch")
    check(sha(root / "data/stats.json") == training["stats_sha256"], "normalization hash mismatch")
    check(sha(root / "data/train.npz") == training["train_sha256"], "training data hash mismatch")
    source = root / "models" / training["start"] / "model.safetensors"
    check(sha(source) == training["source_sha256"], "starting model hash mismatch")
    return protocol


def check_episode(run, arm, row, protocol):
    """Return the initial observation hash and the shared prefix of executed commands."""
    init = row["init"]
    steps = row["steps"]
    success = row["success"]
    label = f"{arm}/{init:03d}"
    check(type(steps) is int and 0 < steps <= protocol["max_steps"], f"{label}: invalid step count")
    check(type(success) is bool and type(row["truncated"]) is bool, f"{label}: invalid success flags")
    timeout = not success and steps == protocol["max_steps"]
    check((success or timeout) and row["truncated"] == timeout, f"{label}: inconsistent termination")
    for key, value in (("arm", arm), ("task", protocol["task"]), ("seed", protocol["seed"]),
                       ("trajectory", label + ".npz"), ("video", label + ".mp4")):
        check(type(row[key]) is type(value) and row[key] == value, f"{label}: incorrect {key}")
    latencies = row["latencies_ms"]
    expected = math.ceil(steps / protocol["arms"][arm])
    check(isinstance(latencies, list) and len(latencies) == expected, f"{label}: query count mismatch")
    for metric in [*latencies, row["gpu_mib"], row["seconds"]]:
        check(type(metric) in (int, float) and math.isfinite(metric) and metric >= 0,
              f"{label}: invalid timing or memory statistic")
    video = run / row["video"]
    check(video.is_file() and video.stat().st_size >= 1000, f"{label}: missing or empty video")
    with video.open("rb") as file:
        check(file.read(8)[4:] == b"ftyp", f"{label}: invalid MP4 header")

    ep = read_episode(run / row["trajectory"])
    for key in ("arm", "task", "init", "seed", "success"):
        check(ep[key] == row[key], f"{label}: trajectory {key} mismatch")
    check(ep["instruction"] == protocol["instruction"], f"{label}: instruction mismatch")
    commands = ep["action"]
    check(len(commands) == steps, f"{label}: trajectory step count mismatch")
    check(np.all(np.abs(commands) <= 1), f"{label}: command outside [-1, 1]")
    check(np.all(np.abs(commands[:, 6]) == 1), f"{label}: nonbinary gripper")
    check(ep["done"][-1], f"{label}: missing terminal flag")
    check(not np.any(ep["reward"][:-1]) and ep["reward"][-1] == float(success),
          f"{label}: terminal reward disagrees with success")
    digest = hashlib.sha256()
    for key in ("camera1", "camera2", "state"):
        digest.update(ep[key][0].tobytes())
    check(digest.hexdigest() == row["initial_hash"], f"{label}: initial observation hash mismatch")
    prefix = commands[:min(protocol["arms"].values())].copy()
    return digest.hexdigest(), prefix


def audit(run, root=ROOT):
    run = Path(run)
    setup = load(run / "setup.json")
    protocol = check_setup(root, setup)
    ids = set(protocol["evaluation"])
    pairs = {}
    arms = {}
    for arm in protocol["arms"]:
        log = run / (arm + ".jsonl")
        data = log.read_bytes()
        rows = {}
        for number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
            row = json.loads(line)
            init = row["init"]
            check(type(init) is int and init in ids and init not in rows,
                  f"{log}:{number}: unexpected or duplicate init {init}")
            rows[init] = row
        check(set(rows) == ids, f"{arm}: missing init IDs {sorted(ids - rows.keys())}")
        for suffix in (".npz", ".mp4"):
            actual = set((run / arm).rglob("*" + suffix))
            expected = {run / arm / f"{i:03d}{suffix}" for i in ids}
            check(actual == expected, f"{arm}: missing or extra {suffix} files")
        for init, row in rows.items():
            digest, prefix = check_episode(run, arm, row, protocol)
            if init in pairs:
                other_digest, other_prefix = pairs[init]
                check(digest == other_digest, f"init {init}: unequal initial observations")
                check(prefix.shape == other_prefix.shape and np.allclose(prefix, other_prefix, rtol=0, atol=1e-5),
                      f"init {init}: commands differ before the first replan")
            else:
                pairs[init] = digest, prefix
        successes = sum(row["success"] for row in rows.values())
        arms[arm] = {
            "episodes": len(rows), "successes": successes, "success_rate": successes / len(rows),
            "steps": sum(row["steps"] for row in rows.values()),
            "windows": sum(max(0, row["steps"] - HORIZON + 1) for row in rows.values()),
            "queries": sum(len(row["latencies_ms"]) for row in rows.values()),
            "log_sha256": hashlib.sha256(data).hexdigest(),
        }
    return {
        "ok": True, "pairs": len(pairs), "checkpoint": setup["checkpoint"],
        "sha256": setup["sha256"], "protocol_sha256": setup["protocol_sha256"],
        "horizon": HORIZON, "windows": sum(a["windows"] for a in arms.values()), "arms": arms,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify a complete paired SmolVLA final evaluation.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = audit(args.run)
        text = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
