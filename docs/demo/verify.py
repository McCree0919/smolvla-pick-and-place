"""Match the demo clips to published episodes, optionally checking the original archive."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from capture import CLIPS

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[1] / "evidence"
KEY = ("task", "init", "seed")
TABLES = {
    8: ("focus.csv", "s8b-approach-980801/rows.csv"),
    9: ("focus.csv", "s9b-release-990901/object/rows.csv"),
    10: ("object.csv", "s10c-regression-101001/object/rows.csv"),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_scores(hashes):
    # Each focus table includes both arms of the preceding A experiment.
    scores = {}
    for stage, (filename, source) in TABLES.items():
        table = EVIDENCE / f"stage{stage}" / filename
        check(sha(table) == hashes[f"runs/stage{stage}/{source}"], f"Changed table {table}")
        with table.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (stage, row["arm"], *(int(row[k]) for k in KEY))
                check(row.get("panel", "object") == "object" and key not in scores,
                      f"Wrong panel or duplicate episode {key}")
                scores[key] = (int(row["steps"]), int(row["success"]), int(row["reused"]))
    return scores


def check_archive(root, clip, hashes, reused):
    name, stage, arm = (clip[k] for k in ("label", "stage", "arm"))
    base = f"runs/stage{stage}"
    study = f"{base}/{clip['study']}"
    lock = sha(root / base / "lock.json")
    audit_path = root / study / "audit.json"
    check(sha(audit_path) == hashes[f"{study}/audit.json"], f"{name} audit digest")
    audit = json.loads(audit_path.read_bytes())
    check(audit["ok"] and lock == audit["lock"] == hashes[f"{base}/lock.json"], f"{name} lock")

    folder = arm if stage == 8 else f"object/{arm}"
    key = "t{task}_i{init}_s{seed}".format(**clip)
    source = root / study / folder
    marker = source / "cases" / f"{key}.json"
    trace = source / "traces" / f"{key}.npz"
    check(sha(marker) == clip["marker_sha256"] == audit["files"][f"{folder}/{key}"],
          f"{name} case digest")
    doc = json.loads(marker.read_bytes())
    check(sha(trace) == clip["trace_sha256"] == doc["trace_sha256"], f"{name} trace digest")
    check(doc["lock"] == lock and doc["panel"] == "object" and doc["delay"] == 0
          and doc["reused"] == reused and all(doc[k] == clip[k] for k in (*KEY, "initial_hash")),
          f"{name} archived episode")
    arm_data = doc["arms"][arm]
    check(all(arm_data[k] == clip[k] for k in ("steps", "success", "initial_hash", "events"))
          and arm_data["queries"] == len(clip["queries"]), f"{name} archived result")


def verify(clips, archive=None):
    hashes = json.loads((EVIDENCE / "manifest.json").read_bytes())["source_sha256"]
    scores = read_scores(hashes)
    plan = [(stage, *spec) for stage, group in CLIPS.items() for spec in group]
    check(len(clips) == len(plan) == 13, "Expected 13 clips")
    by_name = {}
    for c, spec in zip(clips, plan):
        label = c["label"]
        check(tuple(c[k] for k in ("stage", "label", "study", "arm", *KEY)) == spec
              and label not in by_name, f"{label} capture selection or order")
        key = (c["stage"], c["arm"], *(c[k] for k in KEY))
        steps, success, reused = scores[key]
        check(c["steps"] == steps and c["success"] is bool(success)
              and c["verified_states"] == steps + 1, f"{label} published result or state count")
        q = c["queries"]
        check(q and q == sorted(set(q)) and q[0] == 0 and q[-1] < steps, f"{label} query steps")
        by_name[label] = c
        if archive is not None:
            check_archive(archive, c, hashes, reused)

    for pair in ("lemon", "box", "rim", "bread"):
        before, after = by_name[pair + "_before"], by_name[pair + "_after"]
        check(all(before[k] == after[k] for k in ("stage", *KEY, "initial_hash"))
              and before["arm"] != after["arm"], f"{pair} unmatched start or controller")
    print("Matched 13 clips to published scores and checked 4 paired starts.")
    if archive is not None:
        print("Verified archive locks, audits, case records and trace digests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Original experiment root containing runs/")
    args = parser.parse_args()
    verify(json.loads((HERE / "clips.json").read_bytes()), args.archive)
