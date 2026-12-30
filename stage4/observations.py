"""CPU-only conversion of the training demonstrations and development replays.

Run from the repository root with python -m stage4.observations.
Explicit --split replay or --split misses requires every episode to be available.
The replay IDs are 120 + 4 * task + i. For misses, the IDs are 160 + 3 * task + i,
so (episode - 160) % 3 == 2 selects the held-out third trajectory per task.
"""
import argparse

import numpy as np

from .common import OUT, TASKS, digest, save, source

DEST = OUT / "obs"
START = {"train": 0, "val": 100, "replay": 120, "misses": 160}
ROLLOUTS = {"replay": 4, "misses": 3}
EPISODES = {"train": 10, "val": 2, "replay": 1, "misses": 1}


def _pool(frames):
    """Average nonoverlapping 16 x 16 RGB blocks, preserving HWC order."""
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != (256, 256, 3):
        raise ValueError("Expected uint8 RGB frames of shape (N,256,256,3)")
    out = np.empty((len(frames), 768), np.float32)
    for i in range(0, len(frames), 64):
        block = frames[i:i + 64].reshape(-1, 16, 16, 16, 16, 3)
        # The maximum sum is 255 * 256 = 65,280, fitting exactly into uint16.
        sums = block.sum(axis=2, dtype=np.uint16).sum(axis=3, dtype=np.uint16)
        out[i:i + len(block)] = sums.reshape(len(block), -1)
    out /= np.float32(255 * 256)
    return out


def pixels(image, image2):
    """Return one float32 (1536,) vector in the same order as the offline files."""
    return np.concatenate([_pool(np.asarray(frame)[None])[0] for frame in (image, image2)])


def sources(split):
    if split not in START:
        raise ValueError(f"Unknown observation split {split!r}")
    if split in ROLLOUTS:
        return [(k, OUT / split / f"t{k}_{i}.npz") for k in range(10) for i in range(ROLLOUTS[split])]
    return [(k, source(k, split)) for k in range(10)]


def convert(split):
    entries = sources(split)
    missing = [p.name for _, p in entries if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing {split} files, starting with {missing[0]}")
    replay = split in ROLLOUTS
    next_id = START[split]
    records = []
    arrays = {k: [] for k in ("rgb", "state", "action", "task", "episode")}
    original = set()
    for task, path in entries:
        with np.load(path, allow_pickle=False) as src:
            action = src["action"]
            n = len(action)
            frames = n + int(replay)
            states = src["state"]
            if n <= 0 or states.shape != (frames, 8) or action.shape != (n, 7):
                raise ValueError(f"{path}: state or action shape mismatch")
            if not np.isfinite(states).all() or not np.isfinite(action).all():
                raise ValueError(f"{path}: nonfinite state or action")
            if replay:
                if src["task"].item() != task:
                    raise ValueError(f"{path}: incorrect simulator task")
                expected = (next_id - START[split]) % ROLLOUTS[split] + (4 if split == "misses" else 0)
                if src["init"].item() != expected:
                    raise ValueError(f"{path}: unexpected initial state, expected {expected}")
                ids = np.full(n, expected, np.int64)
            else:
                if src["instruction"].item() != TASKS[task]:
                    raise ValueError(f"{path}: incorrect instruction")
                ids = src["episode_index"]
                if ids.shape != (n,) or original.intersection(ids):
                    raise ValueError(f"{path}: invalid or duplicate episode IDs")
                original.update(ids)
            starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
            lengths = np.diff(np.r_[starts, n])
            if len(starts) != EPISODES[split] or len(np.unique(ids)) != len(starts):
                raise ValueError(f"{path}: fragmented or unexpected episodes")
            if not replay:
                np.testing.assert_array_equal(src["frame_index"], np.arange(n) - np.repeat(starts, lengths))
            rgb = np.empty((n, 1536), np.float32)
            for camera, offset in (("camera1", 0), ("camera2", 768)):
                frames_rgb = src[camera]
                if len(frames_rgb) != frames:
                    raise ValueError(f"{path}: {camera} length mismatch")
                rgb[:, offset:offset + 768] = _pool(frames_rgb[:n])
                del frames_rgb
            arrays["rgb"].append(rgb)
            arrays["state"].append(states[:n].astype(np.float32, copy=False))
            arrays["action"].append(action.astype(np.float32, copy=False))
            arrays["task"].append(np.full(n, task, np.int64))
            numbers = np.arange(next_id, next_id + len(starts), dtype=np.int64)
            arrays["episode"].append(np.repeat(numbers, lengths))
            records.append({
                "file": path.name, "task": task, "episodes": numbers.tolist(), "lengths": lengths.tolist(),
                "init" if replay else "source_episodes": ids[starts].tolist(),
            })
            next_id += len(starts)
            print(f"{split} {path.name}: {n} frames", flush=True)

    output = {k: np.concatenate(chunks, axis=0) for k, chunks in arrays.items()}
    DEST.mkdir(parents=True, exist_ok=True)
    temp, dest = DEST / f"{split}.tmp.npz", DEST / f"{split}.npz"
    np.savez(temp, **output)
    temp.replace(dest)
    manifest = {
        "split": split, "episodes": next_id - START[split], "frames": len(output["task"]),
        "sha256": digest(dest), "sources": records,
    }
    save(DEST / f"{split}.manifest.json", manifest)
    print(f"Ready {dest}: {manifest['episodes']} episodes, {manifest['frames']} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", nargs="+", choices=tuple(START), help="Only convert these split(s)")
    selected = parser.parse_args().split
    for split in selected or START:
        if not selected and split in ROLLOUTS and not all(p.is_file() for _, p in sources(split)):
            print(f"{split} deferred until all {len(sources(split))} files exist. Run with --split {split} then.")
            continue
        convert(split)


if __name__ == "__main__":
    main()
