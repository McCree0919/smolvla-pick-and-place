"""Assemble time-aligned LeRobot demonstration arrays for the butter task."""
from fractions import Fraction
import argparse
import hashlib
import json

import av
import numpy as np
import pyarrow.parquet as pq

from fetch import CAMS, HERE, IDS, REV, fetch

TASK = "pick up the butter and place it in the basket"
VAL_IDS = (872, 960, 1014, 1186, 1215)


def decode(ep, meta, cam, output):
    key = f"videos/{cam}"
    video = HERE / meta["video_path"].format(
        video_key=cam, chunk_index=ep[f"{key}/chunk_index"], file_index=ep[f"{key}/file_index"]
    )
    fps = meta["fps"]
    start = round(ep[f"{key}/from_timestamp"] * fps)
    end = round(ep[f"{key}/to_timestamp"] * fps)
    if end - start != len(output):
        raise ValueError(f"{video} timestamp mismatch")
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != fps:
            raise ValueError(f"{video} unexpected fps")
        stream.codec_context.thread_count = 4
        container.seek(int(Fraction(start) / Fraction(fps) / stream.time_base), stream=stream)
        count = 0
        for frame in container.decode(stream):
            idx = round(frame.pts * frame.time_base * fps)
            if idx < start:
                continue
            if idx != start + count:
                raise ValueError(f"{video} missed frame {start + count}, got {idx}")
            output[count] = frame.to_ndarray(format="rgb24")
            count += 1
            if count == len(output):
                return
    raise ValueError(f"{video} ended early")


def prepare(ids, name, compressed):
    fetch(ids)
    meta = json.loads((HERE / "info.json").read_text())
    tasks = {row["task_index"]: row["__index_level_0__"] for row in pq.read_table(HERE / "tasks.parquet").to_pylist()}
    episodes = {row["episode_index"]: row for row in pq.read_table(HERE / "episodes.parquet").to_pylist()}
    n = sum(episodes[i]["length"] for i in ids)
    output = {
        "camera1": np.empty((n, 256, 256, 3), np.uint8),
        "camera2": np.empty((n, 256, 256, 3), np.uint8),
        "state": np.empty((n, 8), np.float32),
        "action": np.empty((n, 7), np.float32),
        "episode_index": np.empty(n, np.int64),
        "frame_index": np.empty(n, np.int64),
        "timestamp": np.empty(n, np.float32),
        "task_index": np.empty(n, np.int64),
    }
    offset = 0
    for i in ids:
        ep = episodes[i]
        parquet = HERE / meta["data_path"].format(
            chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"]
        )
        rows = pq.read_table(parquet, filters=[("episode_index", "=", i)]).to_pylist()
        length = ep["length"]
        if len(rows) != length or [r["index"] for r in rows] != list(range(ep["dataset_from_index"], ep["dataset_to_index"])):
            raise ValueError(f"Episode {i} invalid global indices")
        target = slice(offset, offset + length)
        for dest in ("state", "action", "episode_index", "frame_index", "task_index", "timestamp"):
            column = "observation.state" if dest == "state" else dest
            output[dest][target] = [r[column] for r in rows]
        if any(tasks[r["task_index"]] != TASK for r in rows):
            raise ValueError(f"Episode {i} unexpected task")
        np.testing.assert_array_equal(output["frame_index"][target], np.arange(length))
        np.testing.assert_allclose(output["timestamp"][target], np.arange(length)/meta["fps"], atol=1e-5)
        for k, cam in enumerate(CAMS, start=1):
            decode(ep, meta, cam, output[f"camera{k}"][target])
        offset += length
        print(f"Episode {i}: {length} frames, {offset}/{n}", flush=True)

    for arr in output.values():
        if not np.isfinite(arr).all():
            raise ValueError("Failed finiteness check")
    dest = HERE / f"{name}.npz"
    tmp = HERE / f"{name}.tmp.npz"
    (np.savez_compressed if compressed else np.savez)(tmp, **output)
    tmp.replace(dest)
    with dest.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    manifest = {
        "repo_id": "lerobot/libero", "revision": REV, "task": TASK,
        "task_index": int(output["task_index"][0]), "fps": meta["fps"], "camera_order": CAMS,
        "episode_lengths": {i: episodes[i]["length"] for i in ids}, "frames": n,
        "sha256": sha256, "stats_sha256": hashlib.sha256((HERE/"stats.json").read_bytes()).hexdigest(),
        "arrays": {key: {"shape": list(v.shape), "dtype": str(v.dtype)} for key, v in output.items()},
    }
    (HERE / f"{name}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(dest, sha256, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compressed", action="store_true", help="Use slower DEFLATE compression for disk-constrained machines")
    parser.add_argument("--split", choices=("train", "val", "both"), default="both")
    args = parser.parse_args()
    if set(IDS) & set(VAL_IDS):
        raise ValueError("Train/validation overlap")
    if args.split in ("train", "both"):
        prepare(IDS, "train", args.compressed)
    if args.split in ("val", "both"):
        prepare(VAL_IDS, "val", args.compressed)


