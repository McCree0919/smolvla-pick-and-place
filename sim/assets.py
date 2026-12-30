"""Fetch only the pinned meshes, textures and scenes used by LIBERO-Object."""
import concurrent.futures
import hashlib
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REV = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
LIB = ROOT / ".venv/Lib/site-packages/libero/libero"


def download(entry):
    checksum, rel = entry.split(maxsplit=1)
    dest = LIB / "assets" / rel
    if not dest.resolve().is_relative_to((LIB / "assets").resolve()):
        raise ValueError(f"Unexpected asset path {rel}")
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == checksum:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"https://huggingface.co/datasets/lerobot/libero-assets/resolve/{REV}/{rel}"
    subprocess.run(
        ["curl.exe", "-fLsS", "--retry", "3", "--retry-all-errors",
         "--ssl-revoke-best-effort", "--max-time", "160", url, "-o", str(tmp)],
        check=True,
    )
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Failed SHA-256 validation for {rel}")
    tmp.replace(dest)
    print(rel, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    manifest = (ROOT / "assets.lock.txt").read_text(encoding="ascii").splitlines()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, manifest))
    print(f"Verified {len(manifest)} assets at lerobot/libero-assets revision {REV}")
