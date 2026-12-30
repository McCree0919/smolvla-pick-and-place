"""Validate closed-loop rollouts and stream action-conditioned prediction examples.

    python trajectories.py runs/my_eval/my_arm --horizon 8

    for example in sample_windows("runs/my_eval/my_arm", horizon=8, per_episode=4, seed=42):
        x = example["current"]["camera1"]  # observation at t
        u = example["action"]              # executed actions [t, t + 8)
        y = example["future"]["camera1"]   # observation at t + 8

Keep complete episodes together when splitting data for training and validation.
A file may end on a time limit with done=False. No windows cross file boundaries.
"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

OBS = ("camera1", "camera2", "state")
TRANSITIONS = ("action", "reward", "done")
SCALARS = {"task": "iu", "init": "iu", "seed": "iu", "success": "b", "instruction": "U", "arm": "U"}


def _files(source):
    path = Path(source)
    if path.is_file() and path.suffix == ".npz":
        return [path]
    paths = sorted(path.rglob("*.npz")) if path.is_dir() else []
    if not paths:
        raise ValueError(f"{path}: no .npz episodes found")
    return paths


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def read_episode(path):
    """Load one validated archive. NumPy object arrays are never unpickled."""
    try:
        if not zipfile.is_zipfile(path):
            raise ValueError("invalid NPZ archive")
        with np.load(path, allow_pickle=False) as archive:
            required = (*OBS, *TRANSITIONS, *SCALARS)
            missing = set(required).difference(archive.files)
            if missing:
                raise ValueError(f"missing fields {sorted(missing)}")
            episode = {key: archive[key] for key in required}
        for key, kinds in SCALARS.items():
            value = episode[key]
            if value.shape != () or value.dtype.kind not in kinds:
                raise ValueError(f"expected {key} scalar with dtype kind {kinds}")
            episode[key] = value.item()
            if kinds == "U" and not episode[key].strip():
                raise ValueError(f"empty {key}")
        action = episode["action"]
        if action.ndim != 2 or len(action) == 0:
            raise ValueError("action must be a nonempty matrix")
        t = len(action)
        shapes = {
            "camera1": ((t + 1, 256, 256, 3), np.uint8),
            "camera2": ((t + 1, 256, 256, 3), np.uint8),
            "state": ((t + 1, 8), np.float32),
            "action": ((t, 7), np.float32),
            "reward": ((t,), np.float32),
            "done": ((t,), np.bool_),
        }
        for key, (shape, dtype) in shapes.items():
            arr = episode[key]
            if arr.shape != shape or arr.dtype != dtype:
                raise ValueError(f"{key} expected {shape} {np.dtype(dtype)}, got {arr.shape} {arr.dtype}")
            if arr.dtype.kind == "f" and not np.isfinite(arr).all():
                raise ValueError(f"{key} contains NaN or inf")
        if episode["done"][:-1].any():
            raise ValueError("trajectory contains actions after done")
        return episode
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def window(episode, start, horizon):
    """Select exactly horizon transitions between two observations of a read_episode result."""
    horizon = _positive(horizon, "horizon")
    if isinstance(start, bool) or not isinstance(start, (int, np.integer)):
        raise ValueError("start must be an integer")
    start = int(start)
    end = start + horizon
    if start < 0 or end > len(episode["action"]):
        raise ValueError("requested window extends outside this episode")
    # Copies let downstream batches outlive the loaded episode without retaining both full videos.
    return {
        **{key: episode[key] for key in SCALARS},
        "start": start,
        "end": end,
        "current": {key: episode[key][start].copy() for key in OBS},
        "future": {key: episode[key][end].copy() for key in OBS},
        **{key: episode[key][start:end].copy() for key in TRANSITIONS},
    }


def sample_windows(source, horizon=8, per_episode=1, seed=0):
    """Yield up to per_episode distinct windows per file. None yields all in temporal order.

    Files are visited in sorted order. Episodes shorter than horizon yield no windows.
    This handles one episode at a time, with no padding or transitions across resets.
    """
    horizon = _positive(horizon, "horizon")
    if per_episode is not None:
        per_episode = _positive(per_episode, "per_episode")
    rng = np.random.default_rng(seed)
    for path in _files(source):
        episode = read_episode(path)
        n = max(0, len(episode["action"]) - horizon + 1)
        starts = range(n) if per_episode is None else rng.choice(n, min(n, per_episode), replace=False)
        for start in starts:
            yield {"path": str(path), **window(episode, start, horizon)}
        del episode


def validate(source, horizon=8):
    """Check the complete input and count all possible windows, including terminal transitions."""
    horizon = _positive(horizon, "horizon")
    paths = _files(source)
    stats = dict(episodes=len(paths), steps=0, successes=0, horizon=horizon, windows=0, short_episodes=0)
    for path in paths:
        episode = read_episode(path)
        steps = len(episode["action"])
        stats["steps"] += steps
        stats["successes"] += int(episode["success"])
        stats["short_episodes"] += int(steps < horizon)
        stats["windows"] += max(0, steps - horizon + 1)
        del episode
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate rollout files and count WAM prediction windows.")
    parser.add_argument("source", type=Path, help="one .npz episode or a directory of rollout files")
    parser.add_argument("--horizon", type=int, default=8, help="number of executed actions per window")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(validate(args.source, args.horizon)))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
