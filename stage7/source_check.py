"""Supplemental working-tree check for replication 1. No policy or run data."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FROZEN = "b954141086e3e68391fbe92af2abb8c62bc5c781"
CENTER = "stage6b/paths.py"


def _git(*args, data=None):
    return subprocess.run(["git", "--no-replace-objects", *args], cwd=ROOT,
                          input=data, check=True, stdout=subprocess.PIPE).stdout


def files():
    selected = {}
    for line in _git("ls-tree", "-r", "-z", FROZEN).split(b"\0"):
        if not line:
            continue
        meta, rel = line.split(b"\t", 1)
        name = rel.decode("utf-8")
        path = Path(name)
        if path.parts[0] == "runs" or "evidence" in path.parts:
            continue
        if path.suffix not in (".py", ".json", ".xml", ".bddl"):
            continue
        mode, kind, blob = meta.split()
        if (mode not in (b"100644", b"100755") or kind != b"blob"
                or not (ROOT / path).is_file() or (ROOT / path).is_symlink()
                or "\n" in name or "\r" in name):
            raise ValueError("Invalid frozen file " + name)
        selected[name] = blob
    return selected


def check():
    expected = files()
    if not {CENTER, "stage6c/candidate.json", "stage7/candidate.json"} <= expected.keys():
        raise ValueError("Missing dependency")
    names = "".join(name + "\n" for name in expected).encode()
    actual = _git("hash-object", "--no-filters", "--stdin-paths", data=names).splitlines()
    for (name, oid), current in zip(expected.items(), actual, strict=True):
        if current != oid:
            raise ValueError("Working copy differs from frozen source " + name)
    legacy = json.loads((ROOT / "stage6c/candidate.json").read_bytes())["files"]
    digest = sha256((ROOT / CENTER).read_bytes()).hexdigest()
    if digest != legacy[CENTER]:
        raise ValueError("Transfer center source differs from Stage 6C")
    return dict(commit=FROZEN, checked=len(expected), center_source_sha256=digest)


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
