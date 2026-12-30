"""Reproduce Stage 5 scores from the committed logs using the standard library.

    python -S -m stage5.recheck
    python -S -m stage5.recheck --export   # once, after stats and full trace verification

The archive contains the two small NumPy estimators, never policy checkpoints,
simulator trajectories or video. Original trajectory replay requires stage5.verify.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

from stage5 import stats


ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "runs/stage5"
ARCHIVE = ROOT / "stage5/evidence"
MODELS = {"target": "model_sha256", "transition": "sha256"}
REQUIRED_SOURCES = {
    "stage5/protocol.json", "stage5/stats.py", "stage5/confirm.py", "stage5/runner.py",
    "stage5/rollout.py", "stage5/control.py", "stage5/local.py", "stage5/target.py",
    "runs/stage5/target.npz", "runs/stage5/transition.npz",
}
SPLIT_FILES = ("setup.json", "rollouts.jsonl", "audit5.json")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=stats.unique_fields)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(folder):
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p != folder / "manifest.json"}


def csv_bytes(result):
    records = list(stats.summary_rows(result))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue().encode("utf-8")


def check_design(folder):
    protocol = read(folder / "protocol.json")
    check(sha(folder / "protocol.json") == sha(ROOT / "stage5/protocol.json"),
          "archived protocol differs from this checkout")
    for field, values in (("tasks", stats.TASKS), ("starts", stats.STARTS), ("arms", stats.ARMS),
                          ("seeds", stats.SEEDS), ("splits", stats.CONDITIONS)):
        check(protocol[field] == list(values), f"protocol disagrees with stats.py: {field}")
    check(protocol["blocks"] == {k: list(v) for k, v in stats.BLOCKS.items()}, "block mismatch")
    for model, field in MODELS.items():
        path = folder / f"{model}.npz"
        check(0 < path.stat().st_size <= 1024 * 1024, f"unexpected estimator size: {model}")
        check(sha(path) == read(folder / f"{model}.json")[field], f"{model} metadata digest mismatch")
    return protocol


def check_sources(folder, setup):
    files = setup["files"]
    check(REQUIRED_SOURCES <= files.keys(), "missing registered Stage 5 source or model hashes")
    for name, expected in files.items():
        rel = PurePosixPath(name)
        check(not rel.is_absolute() and ".." not in rel.parts and "\\" not in name and ":" not in name,
              f"invalid source path: {name}")
        check(re.fullmatch("[0-9a-f]{64}", expected), f"invalid source digest: {name}")
        if name in ("runs/stage5/target.npz", "runs/stage5/transition.npz"):
            path = folder / rel.name
        else:
            check(rel.suffix in (".py", ".json"), f"unexpected source type: {name}")
            path = ROOT / name
        if name == "data/stats.json" and not path.exists():
            # Upstream normalization data are excluded from Git. Its recorded
            # hash must still agree between the two setups and both full audits.
            continue
        check(sha(path) == expected, f"checkout or estimator digest mismatch: {name}")

    # Cross-check the large model hashes using the previously committed training records.
    recorded = dict(files)
    check(set(setup["policies"]) == set(map(str, stats.SEEDS)), "policy seeds mismatch")
    for seed in stats.SEEDS:
        parent = f"multi/s{seed}/step-3000"
        info = read(ROOT / "stage4/evidence" / parent / "training.json")
        policy = setup["policies"][str(seed)]
        check(policy["path"] == f"runs/stage4/{parent}/model.safetensors"
              and info["sha256"] == policy["sha256"], f"policy metadata mismatch: seed {seed}")
        recorded[policy["path"]] = policy["sha256"]
    world = setup["world"]
    info = read(ROOT / "stage4/evidence/world_v2/metrics.json")
    check(world["path"] == "runs/stage4/world_v2/weights.pt" and world["sha256"] == info["sha256"],
          "legacy world metadata mismatch")
    recorded[world["path"]] = world["sha256"]
    return recorded


def check_split(folder, name, protocol, rows, result):
    path = folder / name
    setup = read(path / "setup.json")
    audit = read(path / "audit5.json")
    for field in ("tasks", "starts", "seeds", "arms"):
        check(setup[field] == protocol[field], f"{name}: registered {field} mismatch")
    source = result["sources"][name]
    check(setup["formal"] is False and setup["stress"] is (name == "stress")
          and audit["stress"] is setup["stress"], f"{name}: inconsistent condition")
    check(audit["ok"] is True and audit["verified_splits"] == list(stats.CONDITIONS)
          and audit["protocol"] == "stage5/protocol.json" and audit["max_steps"] == 280,
          f"{name}: incomplete formal audit")
    check(audit["episodes"] == audit["traces"] == source["rows"]
          and audit["rollouts_sha256"] == source["sha256"]
          and audit["setup_sha256"] == sha(path / "setup.json"), f"{name}: audit input mismatch")
    check(audit["files"] == check_sources(folder, setup), f"{name}: audited source hashes differ")

    traces = {}
    for key, row in rows.items():
        if key[0] != name:
            continue
        ref = row["trace"]
        check(ref not in traces and re.fullmatch("[0-9a-f]{64}", row["trace_sha256"]),
              f"{name}: duplicate or invalid trace reference")
        traces[ref] = row["trace_sha256"]
    archived = {k: v for k, v in audit["evidence"].items() if k.endswith(".npz")}
    check(traces == archived, f"{name}: log trace identifiers differ from the full audit")
    for arm, score in result["groups"][name]["arms"].items():
        metrics, replay = audit["arms"][arm], audit["replay"][arm]
        check(metrics["successes"] == score["successes"] and metrics["steps"] == score["total_steps"]
              and metrics["episodes"] == replay["episodes"] == score["n"]
              and metrics["queries"] == replay["queries"] == score["total_queries"],
              f"{name}/{arm}: recomputed totals differ from the full audit")
    return setup


def reproduce(folder):
    protocol = check_design(folder)
    rows, _ = stats.read_logs(folder)
    result = stats.analyze(folder)
    setups = [check_split(folder, name, protocol, rows, result) for name in stats.CONDITIONS]
    for key in ("files", "world", "policies"):
        check(setups[0][key] == setups[1][key], f"cross-condition {key} mismatch")
    # JSON has lists where the Python module uses tuples. Compare the entire
    # serialized structure independent of line endings and key order.
    actual = json.dumps(read(folder / "results.json"), sort_keys=True, allow_nan=False)
    check(actual == json.dumps(result, sort_keys=True, allow_nan=False),
          "results.json differs from recomputed statistics")
    check((folder / "summary.csv").read_bytes() == csv_bytes(result),
          "summary.csv differs from recomputed comparisons")
    return result


def sources():
    run = LIVE / "confirm"
    files = {"protocol.json": ROOT / "stage5/protocol.json",
             "results.json": run / "results.json", "summary.csv": run / "summary.csv"}
    for name in stats.CONDITIONS:
        for leaf in SPLIT_FILES:
            files[f"{name}/{leaf}"] = run / name / leaf
    for model in MODELS:
        for ext in ("json", "npz"):
            files[f"{model}.{ext}"] = LIVE / f"{model}.{ext}"
    for graph in sorted(run.glob("graph_*.json")):
        files[graph.name] = graph
    for extra in (run / "cache_last_invocation.json", LIVE / "diagnostics.json", run / "feedback.json", run / "prefix.json"):
        if extra.is_file():
            files[extra.name] = extra
    for parent in (LIVE, run):
        comparisons = parent / "comparisons.json"
        if comparisons.is_file():
            files["comparisons.json" if "comparisons.json" not in files else "confirm/comparisons.json"] = comparisons
        for clip in sorted((parent / "clips").glob("*.json")):
            name = f"clips/{clip.name}"
            files[name if name not in files else "confirm/" + name] = clip
    return files


def export():
    """Publish a fresh archive only after a successful independent recomputation."""
    if ARCHIVE.exists():
        raise FileExistsError(f"will not replace existing evidence at {ARCHIVE}")
    with tempfile.TemporaryDirectory(dir=ARCHIVE.parent) as tmp:
        staged = Path(tmp) / "evidence"
        for name, source in sources().items():
            check(source.is_file() and not source.is_symlink(), f"expected regular file: {source}")
            check(source.suffix in (".json", ".jsonl", ".csv") or
                  (name in ("target.npz", "transition.npz") and source.stat().st_size <= 1024 * 1024),
                  f"refusing extra binary artifact: {name}")
            target = staged / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, target)
        reproduce(staged)
        metadata = json.dumps(manifest(staged), indent=2, allow_nan=False) + "\n"
        (staged / "manifest.json").write_bytes(metadata.encode("utf-8"))
        staged.rename(ARCHIVE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="create a new lightweight evidence archive")
    args = parser.parse_args(argv)
    try:
        if args.export:
            export()
        check(manifest(ARCHIVE) == read(ARCHIVE / "manifest.json"), "archive file list or hash mismatch")
        result = reproduce(ARCHIVE)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    for name, group in result["groups"].items():
        comp = group["comparisons"][stats.PRIMARY]
        print(name, "pairs", comp["n_pairs"], "wins", comp["win"], "losses", comp["loss"],
              "delta_pp", comp["delta_pp"], "ci95_pp", comp["ci95_pp"])
    print("Reproduced results.json and summary.csv. Registered checks passed:", result["stability"]["passed"])
    print("This is a log-based check. Raw trace replay requires stage5.verify.")


if __name__ == "__main__":
    main()
