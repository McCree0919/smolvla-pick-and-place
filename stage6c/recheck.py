"""Reproduce the Stage 6C paired results from portable evidence, standard library only.

    python -S -m stage6c.recheck
    python -S -m stage6c.recheck --export   # create once, after full audit and scoring

The archive carries the small fitted model. This verifies the hashes and recomputes
the statistics, without loading policy weights, opening rollouts in the simulator
or claiming to repeat a trace-level audit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from stage6c import statistics_c as stats


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "stage6c/evidence"
BANK = ("manifest.json", "protocol.json", "attempts.jsonl", *(f"t{t}.npy" for t in stats.TASKS))
PORTABLE = {
    "runs/stage6c/model.npz": "model.npz",
    "runs/stage6c/fit.json": "fit.json",
    "runs/stage6c/initial.json": "initial.json",
    **{f"runs/stage6c/independent/{name}": f"independent/{name}" for name in BANK},
}
PREVIOUS = {
    "runs/stage6b/model.npz": "stage6b/evidence/model.npz",
    "runs/stage6/model.npz": "stage6/evidence/model.npz",
    "runs/stage5/target.npz": "stage5/evidence/target.npz",
}
REQUIRED = set(PORTABLE) | set(PREVIOUS) | {"stage6c/protocol.json"}
SOURCES = ("stage5/stats.py", "stage6/statistics6.py", "stage6b/statistics_b.py",
           "stage6c/statistics_c.py", "stage6c/recheck.py", "stage6c/draw.py",
           "stage6c/protocol.json", "stage6c/candidate.json")
FILES = {
    "protocol.json": "stage6c/protocol.json",
    "candidate.json": "stage6c/candidate.json",
    **{name: source for source, name in PORTABLE.items()},
    **{name: f"runs/stage6c/challenge/{name}" for name in (
        "audit.json", "summary.csv", "results.json", "final/rollouts.jsonl", "stress/rollouts.jsonl"
    )},
}
REASONS = ("placement_error", "nonfinite", "invalid_quaternion", "already_solved",
           "official_duplicate", "draw_duplicate")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return stats._decode(path.read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def regular(base, name):
    """Accept only canonical, relative filenames under the specified directory."""
    check(all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part) and not part.endswith(".")
              for part in name.split("/")), f"invalid relative name {name!r}")
    path = base / name
    check(path.resolve() == base.resolve() / name and path.is_file(),
          f"missing or redirected file {name!r}")
    return path


def candidate_sources(folder, root):
    candidate = read(regular(folder, "candidate.json"))
    check(isinstance(candidate, dict) and isinstance(candidate.get("files"), dict),
          "expected candidate.files mapping")
    files = candidate["files"]
    check(REQUIRED <= files.keys(), f"missing candidate inputs {sorted(REQUIRED - files.keys())}")
    checked = {}
    for name, expected in files.items():
        if name in PORTABLE:
            path = regular(folder, PORTABLE[name])
        elif name in PREVIOUS:
            path = regular(root, PREVIOUS[name])
        else:
            check(not name.startswith("runs/") and name.endswith((".py", ".json")),
                  f"unexpected candidate input {name!r}")
            path = regular(root, name)
        actual = sha(path)
        check(actual == expected, f"candidate input differs from frozen digest: {name}")
        checked[name] = actual
    return checked


def manifest(folder, root=ROOT):
    """Hash the precise export allowlist and all source inputs used by scoring."""
    extras = {f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file()}
    check(extras - {"manifest.json"} == FILES.keys(), "unexpected or missing evidence files")
    evidence = {name: sha(regular(folder, name)) for name in sorted(FILES)}
    sources = {name: sha(regular(root, name)) for name in SOURCES}
    check(evidence["candidate.json"] == sources["stage6c/candidate.json"], "candidate record mismatch")
    check(evidence["protocol.json"] == sources["stage6c/protocol.json"], "protocol mismatch")
    return dict(schema=1, files=evidence, sources=sources,
                candidate_inputs=candidate_sources(folder, root))


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def check_bank(folder, root):
    """Check draw provenance, attempts and post-warmup hashes. No NumPy required.

    Bank arrays are checked by their candidate and draw-manifest byte hashes.
    Use the independent draw checker for physics validation and native replay.
    """
    bank = folder / "independent"
    spec = read(bank / "protocol.json")
    meta = read(bank / "manifest.json")
    n = len(stats.STARTS)
    seed = spec["master_seed"]
    check(type(seed) is int and 0 <= seed < 2**32 and spec["version"] == 1
          and spec["tasks"] == list(stats.TASKS) and spec["per_task"] == n
          and spec["max_attempts"] == 4 * n + 32 and spec["rejection_reasons"] == list(REASONS),
          "independent sampling protocol mismatch")
    source = regular(root, "stage6c/draw.py").read_bytes().replace(b"\r\n", b"\n")
    check(spec["source_sha256"] == hashlib.sha256(source).hexdigest(), "draw source mismatch")
    check(meta["protocol_sha256"] == sha(bank / "protocol.json")
          and meta["attempts_sha256"] == sha(bank / "attempts.jsonl")
          and meta["per_task"] == n and len(meta["banks"]) == len(stats.TASKS),
          "independent bank manifest mismatch")

    accepted = set()
    ledger = iter((bank / "attempts.jsonl").read_bytes().splitlines())
    for task in stats.TASKS:
        entry = meta["banks"][task]
        check(entry["task"] == task and entry["file_sha256"] == sha(bank / f"t{task}.npy"),
              f"task {task} bank digest mismatch")
        layouts, states = set(), set()
        for attempt in range(1, spec["max_attempts"] + 1):
            raw = next(ledger, None)
            check(raw is not None, "incomplete attempt ledger")
            row = stats._decode(raw)
            expected_seed = (seed + 2654435761 * (1 + 10 * attempt + task)) % 2**32
            check(all(type(row[k]) is int for k in ("task", "attempt", "seed"))
                  and (row["task"], row["attempt"], row["seed"]) == (task, attempt, expected_seed),
                  "attempt order or seed mismatch")
            if row["rejected"] is not None:
                check(row["rejected"] in REASONS and "index" not in row, "invalid rejection")
                continue
            layout, state = row["layout_sha256"], row["state_sha256"]
            check(type(row["index"]) is int and row["index"] == len(layouts)
                  and valid_sha(layout) and valid_sha(state) and layout not in layouts
                  and state not in states, "duplicate or invalid accepted start")
            accepted.add((task, row["index"]))
            layouts.add(layout)
            states.add(state)
            if len(layouts) == n:
                break
        check(len(layouts) == n, "incomplete native state bank")
    check(next(ledger, None) is None, "excess attempt ledger rows")

    initial = read(folder / "initial.json")
    check(initial["bank_sha256"] == sha(bank / "manifest.json"), "wrong warmup bank")
    expected = {}
    for sample in initial["samples"]:
        key = sample["task"], sample["init"]
        disp = sample["max_displacement_m"]
        check(all(type(x) is int for x in key) and key in accepted and key not in expected
              and valid_sha(sample["initial_hash"]) and valid_sha(sample["warm_state_sha256"])
              and type(disp) in (int, float) and 0 <= disp <= .12, "invalid warmup record")
        expected[key] = sample["initial_hash"]
    check(expected.keys() == accepted and len(set(expected.values())) == len(accepted),
          "incomplete or duplicate warmup observations")
    return expected


def reproduce(folder, root=ROOT):
    """Validate the committed bytes, then recompute all contrasts and gates."""
    check(manifest(folder, root) == read(regular(folder, "manifest.json")), "manifest mismatch")
    initial = check_bank(folder, root)
    rows, sources = stats.read_logs(folder)
    for (_, task, init, _, _), row in rows.items():
        check(row["initial_hash"] == initial[task, init], f"wrong initial observation for {(task, init)}")
    report = stats.analyze(folder)
    check(report["sources"] == sources, "rollout logs changed during verification")
    recorded = read(folder / "results.json")
    check(json.dumps(recorded, sort_keys=True, allow_nan=False)
          == json.dumps(report, sort_keys=True, allow_nan=False), "recomputed results.json mismatch")
    check((folder / "summary.csv").read_bytes() == stats.csv_bytes(report),
          "recomputed summary.csv mismatch")
    audit = read(folder / "audit.json")
    check(isinstance(audit, dict) and audit.get("ok") is True, "missing passing trace audit")
    check(audit.get("candidate_sha256") == sha(folder / "candidate.json"),
          "audit used a different candidate")
    expected = {name: value["sha256"] for name, value in report["sources"].items()}
    check(audit.get("rollouts_sha256") == expected, "audit used different rollout logs")
    return report


def export(root=ROOT):
    """Publish a new archive only after every file and score passes verification."""
    archive = root / "stage6c/evidence"
    if archive.exists() or archive.is_symlink():
        raise FileExistsError(f"will not replace {archive}")
    with tempfile.TemporaryDirectory(dir=archive.parent) as temp:
        folder = Path(temp) / "evidence"
        for name, source in FILES.items():
            out = folder / name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(regular(root, source), out)
        data = json.dumps(manifest(folder, root), indent=2, sort_keys=True, allow_nan=False)
        (folder / "manifest.json").write_bytes((data + "\n").encode("utf-8"))
        reproduce(folder, root)
        folder.rename(archive)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="create a new archive after scoring")
    args = parser.parse_args(argv)
    try:
        if args.export:
            export()
        report = reproduce(ARCHIVE)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    for name, group in report["groups"].items():
        pair = group["comparisons"][stats.PRIMARY]
        print(name, "pairs", pair["n_pairs"], "wins", pair["win"], "losses", pair["loss"],
              "delta_pp", pair["delta_pp"], "ci95_pp", pair["ci95_pp"])
    print("Verified", report["design"]["initial_observations"], "distinct native reset observations.")
    print("Recomputed results.json and summary.csv. Stability:", report["stability"]["passed"])
    print("Positive paired CI lower bounds:", report["attribution"]["positive_ci95_lower"])
    print("Log verification only. No GPU, policy replay or fresh simulation.")


if __name__ == "__main__":
    main()
