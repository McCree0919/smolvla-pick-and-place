"""Select 2–3 illustrations after scoring, then replay the audited physical traces.

python -m stage6b.show --select-only   # no simulator
python -m stage6b.show                 # writes runs/stage6b/clips/comparisons.json

Each condition prefers a gain attributable to the placement decision, another
gain, a changed tie, a loss, or an unchanged case. Keep a counterexample if available.
If neither condition
contained a loss, prefer a changed tie on a different task for the third pair.
Ordering within groups is by task, start, seed. No selected subset is rescored.
"""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from stage6b.statistics_b import CONDITIONS, read_logs

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/stage6b"
FOLDER = RUN / "challenge"
LOCK = ROOT / "stage6b/candidate.json"
ARMS = ("servo", "wam")


def checked(folder=FOLDER, lock=LOCK):
    """Read complete logs and require the exact files bound by the trace audit."""
    from stage6b.recheck import read, sha

    path = folder / "audit.json"
    audit = read(path)
    if audit.get("ok") is not True or audit.get("candidate_sha256") != sha(lock):
        raise ValueError("Missing passing trace audit for this candidate")
    rows, sources = read_logs(folder)
    hashes = {k: v["sha256"] for k, v in sources.items()}
    if hashes != audit.get("rollouts_sha256"):
        raise ValueError("Rollout logs changed after audit")
    if any(r.get("candidate_sha256") != audit["candidate_sha256"] for r in rows.values()):
        raise ValueError("Row candidate mismatch")
    return rows, dict(audit_sha256=sha(path), candidate_sha256=audit["candidate_sha256"],
                      rollouts_sha256=hashes)


def changed(split, a, b):
    """Compare executed controls, not archive bytes, option numbers or performance."""
    import numpy as np
    from stage6b.decision import trace

    x, y = trace(split, a), trace(split, b)
    if x == y:
        return False
    with np.load(x, allow_pickle=False) as left, np.load(y, allow_pickle=False) as right:
        return not np.array_equal(left["action"], right["action"])


def choose(rows, differs=changed):
    keys = sorted(k[:-1] for k in rows if k[-1] == "wam")
    titles = {(False, True): "gain", (True, False): "loss",
              (True, True): "both_success", (False, False): "both_failure"}
    results = {k: titles[tuple(rows[(*k, arm)]["success"] for arm in ARMS)] for k in keys}
    cache = {}

    def different(k):
        if k not in cache:
            cache[k] = differs(k[0], *(rows[(*k, arm)] for arm in ARMS))
            if not cache[k] and results[k] in ("gain", "loss"):
                raise ValueError("Identical commands had discordant outcomes")
        return cache[k]

    picked = {}

    def pick(pool, reason, require_change=False):
        for k in pool:
            if k not in picked and (not require_change or different(k)):
                picked[k] = reason
                return True
        return False

    ties = [k for k in keys if results[k].startswith("both_")]
    losses = [k for k in keys if results[k] == "loss"]
    for split in CONDITIONS:
        group = [k for k in keys if k[0] == split]
        if not group:
            raise ValueError(f"Missing condition {split}")
        if pick((k for k in group if results[k] == "gain" and rows[(*k,"wam")].get("motion")
                 and rows.get((*k,"grasp"),{}).get("success") is False), "placement_gain"):
            continue
        if pick((k for k in group if results[k] == "gain"), "first_gain"):
            continue
        if pick((k for k in group if k in ties), "no_gain_changed_tie", True):
            continue
        if not pick((k for k in group if k in losses), "no_gain_loss"):
            pick(group, "no_change")
    if not any(k in picked for k in losses):
        if not pick(losses, "counterexample"):
            seen = {k[1] for k in picked}
            if not pick((k for k in ties if k[1] not in seen), "changed_tie_new_task", True):
                pick(ties, "changed_tie", True)

    selection = []
    for k, reason in picked.items():
        split, task, init, seed = k
        stem = f"{split}_t{task}_i{init}_s{seed}"
        arms = {}
        for arm in ARMS:
            r = rows[(*k, arm)]
            arms[arm] = dict(success=r["success"], steps=r["steps"], option=r["option"],
                             source_arm=r.get("reuse") or arm,
                             video=f"{stem}_{arm}.mp4", sidecar=f"{stem}_{arm}.json")
        selection.append(dict(split=split, task=task, init=init, seed=seed, reason=reason,
                              outcome=results[k], changed=different(k), arms=arms))
    return selection


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def pair(spec, rows, provenance, out, resolve, render):
    """Stage donor files under their true arm identifiers, without editing arrays."""
    from stage6b.recheck import read, sha

    split, task, init, seed = (spec[x] for x in ("split", "task", "init", "seed"))
    key = (split, task, init, seed)
    with TemporaryDirectory(dir=out) as tmp:
        run, media = Path(tmp) / split, Path(tmp) / "media"
        (run / "traces").mkdir(parents=True)
        owners = {}
        for arm in ARMS:
            source = spec["arms"][arm]["source_arm"]
            row, donor = rows[(*key, arm)], rows[(*key, source)]
            fields = ("success", "steps", "initial_hash", "trace", "trace_sha256")
            if donor.get("reuse") or any(row[k] != donor[k] for k in fields):
                raise ValueError(f"Inconsistent donor for {arm}")
            name = f"traces/t{task}_i{init}_s{seed}_{source}.npz"
            if donor["trace"] != name or resolve(split, row) != resolve(split, donor):
                raise ValueError(f"Trace path mismatch for {arm}")
            if source not in owners:
                shutil.copyfile(resolve(split, donor), run / name)
                owners[source] = donor
        setup = dict(stress=split == "stress", arms=list(owners), **provenance)
        write(run / "setup.json", setup)
        (run / "rollouts.jsonl").write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in owners.values()), encoding="utf8")
        render(run, task, init, seed, list(owners), media)
        for arm, info in spec["arms"].items():
            source = info["source_arm"]
            name = f"{split}_t{task}_i{init}_s{seed}_{source}"
            report = read(media / f"{name}.json")
            video = out / info["video"]
            shutil.copyfile(media / f"{name}.mp4", video)
            row = rows[(*key, arm)]
            if (report["verified"] is not True or report["arm"] != source
                    or sha(video) != report["video_sha256"]
                    or report["trace_sha256"] != row["trace_sha256"]
                    or report["setup_sha256"] != sha(run / "setup.json")):
                raise ValueError(f"Replay evidence mismatch for {name}")
            # Retain trace and digest of the unmodified physical source. Only
            # the published movie and sidecar are named after the logical arm.
            report.update(arm=arm, video=video.name, source_arm=source, reuse=row.get("reuse"),
                          option=row["option"], events=row["events"], replay_setup=setup,
                          **provenance)
            write(out / info["sidecar"], report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    rows, evidence = checked()
    specs = choose(rows)
    print(json.dumps(specs, indent=2), flush=True)
    if args.select_only:
        return
    from stage4.render import render
    from stage6b.decision import trace

    out = RUN / "clips"
    with TemporaryDirectory(dir=RUN, prefix=".show-") as temp:
        staged = Path(temp)
        for spec in specs:
            pair(spec, rows, evidence, staged, trace, render)
        if checked()[1] != evidence:
            raise ValueError("Scoring inputs changed while replaying")
        write(staged / "comparisons.json", specs)
        out.mkdir(exist_ok=True)
        for path in sorted(staged.iterdir(), key=lambda p: p.name == "comparisons.json"):
            path.replace(out / path.name)
    print(out / "comparisons.json")


if __name__ == "__main__":
    main()
