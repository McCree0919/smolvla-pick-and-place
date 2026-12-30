"""Build the fixed 10-task LIBERO-Object training and diagnostic splits on CPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq

from fetch import HERE, CAMS, REV, IDS, download, matches
from prepare import decode, VAL_IDS

OUT = HERE / "multi"
LOCK_PATH = HERE / "multi.lock.txt"
OBJECTS = ("alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
           "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice")
META = {
    "meta/info.json": "info.json", "meta/stats.json": "stats.json",
    "meta/episodes/chunk-000/file-000.parquet": "episodes.parquet",
    "meta/tasks.parquet": "tasks.parquet",
}


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_json(path, record):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def inputs(lock, offline):
    if lock["revision"] != REV or lock["repo_id"] != "lerobot/libero":
        raise ValueError("Source revision mismatch")

    def obtain(item):
        name, digest = item
        dest = HERE / META.get(name, name)
        if dest.exists() or offline:
            if not matches(dest, digest):
                raise ValueError(f"Missing or different source {dest}")
        else:
            download(name, dest, digest)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(obtain, lock["sources"].items()))
    tasks = {e["task_index"]: e["__index_level_0__"] for e in pq.read_table(HERE / "tasks.parquet").to_pylist()}
    used = set()
    for tid, obj in enumerate(OBJECTS):
        spec = lock["tasks"][str(tid)]
        expected = f"pick up the {obj} and place it in the basket"
        if tasks[spec["task_index"]] != expected or spec["instruction"] != expected:
            raise ValueError(f"Incorrect instructions for t{tid}")
        if len(spec["train"]) != 10 or len(spec["val"]) != 2:
            raise ValueError(f"Incorrect size for t{tid}")
        if tid == 6 and (spec["train"] != list(IDS) or spec["val"] != list(VAL_IDS[:2])):
            raise ValueError("Butter split changed")
        for i in spec["train"] + spec["val"]:
            if i in used:
                raise ValueError(f"Episode {i} reused")
            used.add(i)
    episodes = pq.read_table(HERE / "episodes.parquet").to_pylist()
    return json.loads((HERE / "info.json").read_text()), {e["episode_index"]: e for e in episodes}


def build(tid, split, lock, meta, episodes):
    spec = lock["tasks"][str(tid)]
    ids = spec[split]
    n = sum(episodes[i]["length"] for i in ids)
    path = OUT / f"t{tid}_{split}.npz"
    manifest = path.with_suffix(".manifest.json")
    record = {
        "repo_id": lock["repo_id"], "revision": REV, "sources_sha256": sha(LOCK_PATH),
        "task": tid, "task_index": spec["task_index"], "instruction": spec["instruction"],
        "split": split, "episode_lengths": {str(i): episodes[i]["length"] for i in ids},
        "frames": n, "fps": meta["fps"], "camera_order": list(CAMS),
        "stats_sha256": sha(HERE / "stats.json"),
    }
    if path.exists() and manifest.exists():
        old = json.loads(manifest.read_text())
        if all(old.get(key) == value for key, value in record.items()) and matches(path, old["sha256"]):
            print(f"Verified {path.name}", flush=True)
            return old

    data = {
        "camera1": np.empty((n, 256, 256, 3), np.uint8),
        "camera2": np.empty((n, 256, 256, 3), np.uint8),
        "state": np.empty((n, 8), np.float32),
        "action": np.empty((n, 7), np.float32),
        "episode_index": np.empty(n, np.int64),
        "frame_index": np.empty(n, np.int64),
        "timestamp": np.empty(n, np.float32),
        "task_index": np.empty(n, np.int64),
        "instruction": np.asarray(spec["instruction"]),
    }
    offset = 0
    for i in ids:
        ep = episodes[i]
        length = ep["length"]
        target = slice(offset, offset + length)
        parquet = meta["data_path"].format(chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"])
        if parquet not in lock["sources"]:
            raise ValueError(f"Unpinned {parquet}")
        rows = pq.read_table(HERE / parquet, filters=[("episode_index", "=", i)]).to_pylist()
        if len(rows) != length or [r["index"] for r in rows] != list(range(ep["dataset_from_index"], ep["dataset_to_index"])):
            raise ValueError(f"Episode {i} invalid frame count or global indices")
        for field in ("state", "action", "episode_index", "frame_index", "timestamp", "task_index"):
            column = "observation.state" if field == "state" else field
            data[field][target] = [r[column] for r in rows]
        np.testing.assert_array_equal(data["task_index"][target], spec["task_index"])
        np.testing.assert_array_equal(data["frame_index"][target], np.arange(length))
        np.testing.assert_allclose(data["timestamp"][target], np.arange(length)/meta["fps"], atol=1e-5)
        for k, cam in enumerate(CAMS, start=1):
            video = meta["video_path"].format(video_key=cam, chunk_index=ep[f"videos/{cam}/chunk_index"],
                                               file_index=ep[f"videos/{cam}/file_index"])
            if video not in lock["sources"]:
                raise ValueError(f"Unpinned {video}")
            decode(ep, meta, cam, data[f"camera{k}"][target])
        offset += length

    if not all(np.isfinite(data[k]).all() for k in ("state", "action", "timestamp")):
        raise ValueError(f"Nonfinite value in {path}")
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **data)
    record["sha256"] = sha(temp)
    if matches(path, record["sha256"]):
        temp.unlink()
    else:
        temp.replace(path)
    record["arrays"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in data.items()}
    save_json(manifest, record)
    print(f"Ready {path.name}, {n} frames, {len(ids)} episodes", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Reject missing source files")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    meta, episodes = inputs(lock, args.offline)
    order = [0, 1, 2, 3, 4, 5, 7, 8, 9, 6]
    jobs = [(i, s) for i in order for s in ("train", "val")]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda job: build(*job, lock, meta, episodes), jobs))
    summary = {f"t{r['task']}_{r['split']}": {k: v for k, v in r.items() if k != "arrays"} for r in records}
    save_json(OUT / "manifest.json", summary)
    for split in ("train", "val"):
        print(split, sum(r["frames"] for r in records if r["split"] == split), "frames", flush=True)


if __name__ == "__main__":
    main()
