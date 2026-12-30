"""Reproduce the first-frame similarity filter for the fixed evaluation set.

Distances are heuristic pixel MAEs, never a guarantee of independent layouts.
This reads only first frames and fixed simulator starts, no policy outcomes.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache/initial.npy"


def render_starts(task, seed):
    import worker
    scene = worker.Scene(task, seed)
    try:
        # Only for the image audit. Policy evaluation always uses hard reset.
        scene.env.env.hard_reset = False
        images = []
        for i in range(len(scene.starts)):
            _, raw = scene.reset(i)
            images.append(np.frombuffer(raw, np.uint8).reshape(2, 256, 256, 3)[0])
        starts = np.stack(images)
        np.save(CACHE, starts)
        return starts
    finally:
        scene.env.close()


def rank_starts(starts, protocol):
    if starts.shape != (50, 256, 256, 3) or starts.dtype != np.uint8:
        raise ValueError("Expected 50 full-size agent-view RGB starts")
    # Fixed tabletop crop removes most of the gripper and background.
    images = starts[:, 80:201, :220, :].astype(np.float32)
    excluded = set(protocol["development"])
    for name in ("train", "val"):
        with np.load(ROOT.parent / "data" / f"{name}.npz") as data:
            first = data["frame_index"] == 0
            ids = data["episode_index"][first]
            camera = data["camera1"][first, 80:201, :220, :]
            for trial, im in zip(ids, camera):
                scores = np.mean(np.abs(images - im), axis=(1, 2, 3))
                top = np.argsort(scores)[:2]
                excluded.update(top.tolist())
                print(name, int(trial), top.tolist(), [round(float(scores[j]), 4) for j in top])
    return [i for i in range(len(images)) if i not in excluded][:len(protocol["evaluation"])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached", action="store_true", help="Use a prior cache/initial.npy for this task")
    args = parser.parse_args()
    protocol = json.loads((ROOT.parent / "protocol.json").read_text(encoding="utf-8-sig"))
    starts = np.load(CACHE) if args.cached else render_starts(protocol["task"], protocol["seed"])
    selected = rank_starts(starts, protocol)
    print("Selected start IDs", selected)
    if selected != protocol["evaluation"]:
        raise SystemExit("Selection differs from protocol.json. Keep the published evaluation set frozen.")
