"""Select illustrative pairs and replay the recorded controls on the 6C bank.

python -m stage6c.show --select-only
python -m stage6c.show

One example per condition. Prefer gains against both comparison arms, then
placement gains, then other gains. If both show ties against servo, replace
one with a real servo gain if possible. Include a loss against servo if any, otherwise
a loss against fixed if any. Break ties by task, bank row and policy seed.
Only servo and WAM are shown. Selection never changes the scored grid.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from stage6b.show import ARMS, pair as render_pair, write

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/stage6c"
FOLDER = RUN / "challenge"
LOCK = ROOT / "stage6c/candidate.json"
CONDITIONS = ("final", "stress")


def checked(folder=FOLDER, lock=LOCK):
    from stage6c.recheck import read, sha
    from stage6c.statistics_c import read_logs

    audit_file = folder / "audit.json"
    audit = read(audit_file)
    if audit.get("ok") is not True or audit.get("candidate_sha256") != sha(lock):
        raise ValueError("No passing audit for the 6C candidate")
    rows, sources = read_logs(folder)
    hashes = {split: sources[split]["sha256"] for split in CONDITIONS}
    if hashes != audit.get("rollouts_sha256"):
        raise ValueError("Rollout logs changed after audit")
    if any(r["candidate_sha256"] != audit["candidate_sha256"] for r in rows.values()):
        raise ValueError("Candidate mismatch in logs")
    return rows, dict(audit_sha256=sha(audit_file), candidate_sha256=audit["candidate_sha256"],
                      rollouts_sha256=hashes, bank="independent")


def changed(split, a, b):
    import numpy as np
    from stage6c.decision import trace

    if b.get("reuse") == "servo":
        return False  # Direct donor already verified by the full trace audit.
    with np.load(trace(split, a), allow_pickle=False) as x, np.load(trace(split, b), allow_pickle=False) as y:
        return not np.array_equal(x["action"], y["action"])


def choose(rows, differs=changed):
    keys = sorted(k[:-1] for k in rows if k[-1] == "wam")

    def win(k, arm):
        return rows[(*k, arm)]["success"]

    def place(k):
        return bool(rows[(*k, "wam")]["motion"])

    @lru_cache(None)
    def different(k):
        value = differs(k[0], *(rows[(*k, arm)] for arm in ARMS))
        if not value and win(k, "servo") != win(k, "wam"):
            raise ValueError("Identical actions produced different outcomes")
        return value

    def priority(k):
        if win(k, "wam"):
            if not win(k, "servo") and not win(k, "fixed"):
                return 0, "gain_both"
            if place(k) and not win(k, "grasp"):
                return 1, "placement_gain"
            if place(k) and not win(k, "servo"):
                return 2, "gain_with_placement"
            if not win(k, "servo"):
                return 3, "servo_gain"
            if not win(k, "fixed"):
                return 4, "fixed_gain"
        return 5, "fallback"

    selected = {}
    for split in CONDITIONS:
        pool = [k for k in keys if k[0] == split]
        if not pool:
            raise ValueError(f"No {split} observations")
        k = min(pool, key=priority)
        rank, reason = priority(k)
        if rank == 5:
            k = next((p for p in pool if place(p) and different(p)), None)
            if k is None:
                k = next((p for p in pool if different(p)), pool[0])
            reason = "changed_example" if different(k) else "identical_example"
        selected[k] = reason

    # Demo-only tie breaker. Keep both conditions and show a direct comparison
    # on screen if the two placement examples were both ties with the reference.
    if not any(win(k,"wam") and not win(k,"servo") for k in selected):
        gains=[k for k in keys if win(k,"wam") and not win(k,"servo")]
        if gains:
            replacement=min(gains,key=lambda k:(not (place(k) and rows[(*k,"wam")]["option"]!=2),
                                                 not place(k),k))
            selected={(replacement if k[0]==replacement[0] else k):
                      (priority(replacement)[1] if k[0]==replacement[0] else reason)
                      for k,reason in selected.items()}

    for arm in ("servo", "fixed"):
        losses = [k for k in keys if win(k, arm) and not win(k, "wam")]
        if losses:
            k = next((p for p in losses if p in selected), losses[0])
            selected[k] = f"loss_to_{arm}"
            break
    else:
        # When no regression exists, show a placement ablation if not already
        # present. Prefer a new object for a changed, same-outcome example.
        remaining = [k for k in keys if k not in selected]
        seen = {k[1] for k in selected}
        bonus = next((k for k in remaining if place(k) and win(k, "wam") and not win(k, "grasp")), None)
        if bonus is not None:
            selected[bonus] = "placement_gain"
        else:
            ties = [k for k in remaining if win(k, "servo") == win(k, "wam")]
            ties.sort(key=lambda k: (not place(k), k[1] in seen))
            bonus = next((k for k in ties if different(k)), None)
            if bonus is not None:
                selected[bonus] = "changed_tie"

    result = []
    for k, reason in selected.items():
        split, task, init, seed = k
        if not (0 <= task < 10 and 0 <= init < 24):
            raise ValueError("Invalid independent bank key")
        outcomes = {arm: win(k, arm) for arm in ("servo", "fixed", "grasp", "wam")}
        outcome = ("gain" if outcomes["wam"] else "loss") if outcomes["servo"] != outcomes["wam"] else (
            "both_success" if outcomes["wam"] else "both_failure")
        arms = {}
        for arm in ARMS:
            r = rows[(*k, arm)]
            stem = f"{split}_t{task}_i{init}_s{seed}_{arm}"
            arms[arm] = dict(success=r["success"], steps=r["steps"], option=r["option"], motion=r["motion"],
                             source_arm=r.get("reuse") or arm, video=stem + ".mp4", sidecar=stem + ".json")
        result.append(dict(split=split, task=task, init=init, seed=seed, reason=reason,
                           outcome=outcome, outcomes=outcomes, changed=different(k), arms=arms))
    return result


def replay(spec, rows, evidence, out):
    from stage4 import render
    from stage6c.bank import Libero
    from stage6c.decision import trace
    from stage6c.recheck import read

    # The original renderer checks every state, reward, terminal flag and query
    # image. Keep its simulator override local to the single-threaded replay.
    with patch.object(render, "Libero", Libero):
        render_pair(spec, rows, evidence, out, trace, render.render)
    for info in spec["arms"].values():
        path = out / info["sidecar"]
        write(path, dict(read(path), motion=info["motion"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    rows, evidence = checked()
    specs = choose(rows)
    print(json.dumps(specs, indent=2), flush=True)
    if args.select_only:
        return
    out = RUN / "clips"
    with TemporaryDirectory(dir=RUN, prefix=".show-") as tmp:
        staged = Path(tmp)
        for spec in specs:
            replay(spec, rows, evidence, staged)
        if checked()[1] != evidence:
            raise ValueError("Scoring inputs changed during replay")
        write(staged / "comparisons.json", specs)
        out.mkdir(exist_ok=True)
        for path in sorted(staged.iterdir(), key=lambda p: p.name == "comparisons.json"):
            path.replace(out / path.name)
    print(out / "comparisons.json")


if __name__ == "__main__":
    main()
