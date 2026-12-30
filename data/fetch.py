"""Fetch the pinned LIBERO files needed for the butter task."""
import hashlib
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

REV = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
BASE = f"https://huggingface.co/datasets/lerobot/libero/resolve/{REV}"
IDS = (873, 914, 927, 938, 961, 1012, 1124, 1183, 1185, 1212)
CAMS = ("observation.images.image", "observation.images.image2")
HERE = Path(__file__).resolve().parent


def matches(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == digest


def download(remote, dest, digest):
    if matches(dest, digest):
        return dest
    dest.parent.mkdir(exist_ok=True, parents=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{BASE}/{remote}", timeout=110) as src, part.open("wb") as out:
                shutil.copyfileobj(src, out)
            if not matches(part, digest):
                raise ValueError(f"{remote} SHA-256 mismatch")
            part.replace(dest)
            print("Verified", remote, dest.stat().st_size, flush=True)
            return dest
        except (OSError, ValueError) as exc:
            if attempt == 4:
                raise
            print("Retry", remote, str(exc)[:120], flush=True)
            time.sleep(1 << attempt)


def fetch(ids):
    hashes = json.loads((HERE / "sources.lock.json").read_text(encoding="utf-8"))

    def file(remote, local=None):
        return download(remote, HERE / (local or remote), hashes[remote])

    meta = json.loads(file("meta/info.json", "info.json").read_text())
    file("meta/tasks.parquet", "tasks.parquet")
    file("meta/stats.json", "stats.json")
    table = pq.read_table(file("meta/episodes/chunk-000/file-000.parquet", "episodes.parquet"))
    episodes = {row["episode_index"]: row for row in table.to_pylist()}
    files = set()
    for i in ids:
        ep = episodes[i]
        files.add(meta["data_path"].format(
            chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"]
        ))
        for cam in CAMS:
            files.add(meta["video_path"].format(
                video_key=cam, chunk_index=ep[f"videos/{cam}/chunk_index"],
                file_index=ep[f"videos/{cam}/file_index"]
            ))
    frames = sum(episodes[i]["length"] for i in ids)
    print(f"{len(files)} data files, {frames} frames", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(file, sorted(files, reverse=True)))


if __name__ == "__main__":
    fetch(IDS)

