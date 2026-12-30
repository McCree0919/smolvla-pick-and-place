"""Download the pinned SmolVLA assets next to this file and verify HF checksums."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen
import time

ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / "assets.lock.json").read_text(encoding="utf-8"))


def valid(path, meta):
    if not path.is_file() or path.stat().st_size != meta["size"]:
        return False
    if "sha256" in meta:
        digest, expected = hashlib.sha256(), meta["sha256"]
    else:
        digest = hashlib.sha1(f'blob {meta["size"]}\x00'.encode())
        expected = meta["git_sha1"]
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def acquire(group, filename, meta, verify_only):
    path = ROOT / group / filename
    if not valid(path, meta):
        if verify_only:
            raise ValueError(f"missing or invalid: {path}")
        path.parent.mkdir(exist_ok=True, parents=True)
        partial = path.with_suffix(path.suffix + ".part")
        src = SOURCES[group]
        url = f'https://huggingface.co/{src["repo"]}/resolve/{src["revision"]}/{filename}'
        print(f"fetching {group}/{filename}", flush=True)
        for attempt in range(4):
            try:
                with urlopen(url, timeout=90) as response, partial.open('wb') as out:
                    if not response.geturl().startswith("https://"):
                        raise ValueError("HTTPS required")
                    shutil.copyfileobj(response, out, length=2**20)
                break
            except OSError as exc:
                print(f'{group}/{filename}: {exc}',flush=True)
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        if not valid(partial, meta):
            raise ValueError(f"wrong size or hash: {path}")
        partial.replace(path)
    print(f"verified {group}/{filename}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", choices=sorted(SOURCES), nargs="+", default=["base", "vlm", "butter"])
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=6) as pool:
        entries = [(group, f, meta) for group in dict.fromkeys(args.models)
                   for f, meta in SOURCES[group]["files"].items()]
        jobs = [pool.submit(acquire, group, f, meta, args.verify_only)
                for group, f, meta in sorted(entries, key=lambda entry: -entry[2]["size"])]
        errors = []
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as e:
                print(e, flush=True)
                errors.append(str(e))
    if errors:
        raise SystemExit(f"{len(errors)} artifacts failed verification or download")


if __name__ == "__main__":
    main()
