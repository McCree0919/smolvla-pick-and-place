"""Retrospective Stage 5 diagnosis for selecting Stage 6 candidate actions.

Run python -m stage6.diagnose from the repository root. Only completed Stage 5
traces are read. The executed gripper command is used to label early lifts, never
to provide a feature to a controller. These observations are exploratory.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "runs/stage5/confirm"
DEST = ROOT / "runs/stage6/diagnosis"
ARMS = ("servo", "guided")
SPLITS = ("final", "stress")


def index(mask):
    ids = np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else None


def episode(row, data):
    events = dict(row["events"])
    start, close = events["align"], events["close"]
    times = data["query_steps"]
    resume = int(times[times > close][0])
    state = data["state"].astype(np.float64)
    deviation = (state[:, :3] - data["target"]) * 1000
    gap = (state[:, 6] - state[:, 7]) * 500
    commands = data["requested"]
    if index(commands[:, 6] > 0) != close or state.shape[0] != row["steps"] + 1:
        raise ValueError(f"Not a recorded Stage 5 first grasp in {row['trace']}")
    # The Stage 5 correction uses |uz| <= 0.13 during closure, then zero
    # while settling, then +0.55 for an optional lift. The chunk may be cut short.
    offset = index(commands[close:resume, 2] > .45)
    lift = close + offset if offset is not None else None
    actual = index(data["action"][:, 6] > 0)
    lead = None if lift is None or actual is None else lift - actual
    return {
        "task": row["task"], "init": row["init"], "seed": row["seed"],
        "arm": row["arm"], "success": row["success"], "retry": bool(row["retries"]),
        "align": start, "close": close, "resume": resume, "lift": lift,
        "approach_xyz_mm": deviation[start].round(3).tolist(),
        "approach_velocity_mm_per_step": (deviation[start] - deviation[start - 1]).round(3).tolist(),
        "approach_rotation": state[start, 3:6].round(5).tolist(),
        "approach_cap": close - start == 27,
        "close_xy_mm": round(float(np.linalg.norm(deviation[close, :2])), 3),
        "close_z_mm": round(float(deviation[close, 2]), 3),
        "pre_lift_gap_mm": None if lift is None else round(float(gap[lift]), 3),
        "lift_minus_actuation_steps": lead,
        "pre_actuation_lift": lead is not None and lead < 0,
        "return_gap_mm": round(float(gap[resume]), 3),
    }


def collect(make_montage):
    rows, images = [], []
    for split in SPLITS:
        folder = TRIALS / split
        archive = ROOT / "stage5/evidence" / split / "rollouts.jsonl"
        if archive.read_bytes() != (folder / "rollouts.jsonl").read_bytes():
            raise ValueError("Logs differ from retained Stage 5 evidence")
        for r in map(json.loads, archive.read_text(encoding="utf8").splitlines()):
            if r["arm"] not in ARMS:
                continue
            path = folder / r["trace"]
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != r["trace_sha256"]:
                    raise ValueError(f"Changed trace: {path}")
            with np.load(path, allow_pickle=False) as data:
                item = dict(split=split, **episode(r, data))
                rows.append(item)
                if (make_montage and split == "stress" and item["arm"] == "servo" and
                        (item["retry"] or not item["success"])):
                    images.append(montage_row(item, data))
    keys = {(r["split"], r["arm"], r["task"], r["init"], r["seed"]) for r in rows}
    if len(keys) != 480 or len(rows) != 480:
        raise ValueError("Incomplete Stage 5 servo and guided records")
    if images:
        import cv2
        if not cv2.imwrite(str(DEST / "contact.jpg"), np.vstack(images)[:, :, ::-1]):
            raise OSError("Could not write contact montage")
    return rows


def montage_row(row, data):
    import cv2
    i = int(np.searchsorted(data["query_steps"], row["align"]))
    frames = data["query_rgb"][i:i+3]
    strip = np.concatenate([image for pair in frames for image in pair], axis=1)
    label = "t%d i%d s%d %s" % (row["task"], row["init"], row["seed"],
                                  "ok" if row["success"] else "fail")
    cv2.putText(strip, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
    return cv2.resize(strip, (1224, 204))


def tally(rows):
    return dict(n=len(rows), failures=sum(not r["success"] for r in rows),
                retries=sum(r["retry"] for r in rows))


def summary(rows):
    failures = Counter(r["task"] for r in rows if not r["success"])
    capped = [r for r in rows if r["approach_cap"]]
    early = [r for r in rows if r["pre_actuation_lift"]]
    raised = [r for r in rows if r["lift"] is not None]
    regular = [r["pre_lift_gap_mm"] for r in raised
               if r["lift_minus_actuation_steps"] is not None and r["lift_minus_actuation_steps"] >= 5]
    return dict(
        all=tally(rows), failures_by_task=[failures[i] for i in range(10)],
        max_approach_steps=tally(capped), lift_before_actuation=tally(early),
        other=tally([r for r in rows if not r["approach_cap"] and not r["pre_actuation_lift"]]),
        pre_lift_gap_over_34mm=tally([r for r in raised if r["pre_lift_gap_mm"] > 34]),
        min_early_gap_mm=min((r["pre_lift_gap_mm"] for r in early), default=None),
        max_gap_5_or_more_steps_after_actuation_mm=max(regular, default=None),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--montage", action="store_true", help="Create diagnostic RGB strips using OpenCV")
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    rows = collect(args.montage)
    groups = {arm + "/" + split: summary([r for r in rows if r["split"] == split and r["arm"] == arm])
              for arm in ARMS for split in SPLITS}
    report = dict(source="Stage 5 retrospective. Not Stage 6 test data.", groups=groups, episodes=rows)
    (DEST / "diagnosis.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for key, result in groups.items():
        print(key, json.dumps(result))


if __name__ == "__main__":
    main()
