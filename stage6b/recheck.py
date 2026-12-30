"""Reproduce the Stage 6B paired results from portable evidence, standard library only.

    python -S -m stage6b.recheck
    python -S -m stage6b.recheck --export   # create once, after full audit and scoring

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

from stage6b import statistics_b as stats


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "stage6b/evidence"
# Names in the candidate record refer to the original training paths.
PORTABLE = {
    "runs/stage6b/model.npz": "model.npz",
    "runs/stage6b/fit.json": "fit.json",
    "runs/stage6/model.npz": "stage6/evidence/model.npz",
    "runs/stage5/target.npz": "stage5/evidence/target.npz",
}
REQUIRED = set(PORTABLE) | {"stage6b/paths.py", "stage6b/protocol.json"}
SOURCES = ("stage5/stats.py", "stage6/statistics6.py", "stage6b/statistics_b.py", "stage6b/recheck.py",
           "stage6b/protocol.json", "stage6b/candidate.json")
FILES = {
    "protocol.json": "stage6b/protocol.json",
    "candidate.json": "stage6b/candidate.json",
    "fit.json": "runs/stage6b/fit.json",
    "model.npz": "runs/stage6b/model.npz",
    **{name: f"runs/stage6b/challenge/{name}" for name in (
        "audit.json", "summary.csv", "results.json", "final/rollouts.jsonl", "stress/rollouts.jsonl"
    )},
}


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
            target = PORTABLE[name]
            path = regular(root if "/" in target else folder, target)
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
    check(evidence["candidate.json"] == sources["stage6b/candidate.json"], "candidate record mismatch")
    check(evidence["protocol.json"] == sources["stage6b/protocol.json"], "protocol mismatch")
    return dict(schema=1, files=evidence, sources=sources,
                candidate_inputs=candidate_sources(folder, root))


def reproduce(folder, root=ROOT):
    """Validate the committed bytes, then recompute all contrasts and gates."""
    check(manifest(folder, root) == read(regular(folder, "manifest.json")), "manifest mismatch")
    report = stats.analyze(folder)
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
    archive = root / "stage6b/evidence"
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
    other = report["without_butter"]["equal"]["comparisons"][stats.PRIMARY]
    print("Descriptive only, excluding butter:", other["n_pairs"], "pairs, delta_pp", other["delta_pp"])
    print("Recomputed results.json and summary.csv. Stability:", report["stability"]["passed"])
    print("Positive paired CI lower bounds:", report["attribution"]["positive_ci95_lower"])
    print("Log verification only. No GPU, policy replay or fresh simulation.")


if __name__ == "__main__":
    main()
