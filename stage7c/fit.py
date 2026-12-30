"""Fit post-training calibration from grouped development data only."""
import io
import numpy as np
from stage4.common import ROOT, read, digest
from stage6c.draw import encoded, sha
from stage7.archive import _install
from stage7.env import offline
from stage7.fit import dataset
from stage7.world import World as RawWorld, BASE as RAW, forward, rank, SCALE
from stage7c.world import calibrate, BASE

GRID = (0., .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)


def metric(p, y):
    j = np.array([rank(a)[0] for a in p])
    ind = np.arange(len(j)), j
    actual = y[ind]
    selected = p.mean(1)[ind]
    keep = actual[:, 2, 3] == 1
    errors = (selected - actual)[:, 2, :3] * SCALE[:3]
    held = y[:, :, 2, 3] == 1
    all_err = (p.mean(1) - y)[:, :, 2, :3] * SCALE[:3]
    both = keep & (actual[:, 3, 3] == 1)
    return dict(n=len(j), carry=int(keep.sum()), end=int(actual[:, 3, 3].sum()),
                both=int(both.sum()), choices=np.bincount(j, minlength=9).tolist(),
                selected_mm=float(1000*np.linalg.norm(errors[keep], axis=-1).mean()),
                all_held_mm=float(1000*np.linalg.norm(all_err[held], axis=-1).mean()),
                carry_brier=float(np.mean((np.clip(p.mean(1)[:, :, 2, 3], 0, 1) - held)**2)))


def fit():
    if (ROOT/"stage7c/lock.json").exists() or (BASE/"model.npz").exists():
        raise FileExistsError("Already fit or locked")
    x, y, ids, info = dataset()
    original = read(RAW / "fit.json")
    if (original["files"] != info["files"] or digest(RAW/"model.npz") != original["model_sha256"]
            or len(ids) != 400 or info["skips"]):
        raise ValueError("Development provenance mismatch")
    m = RawWorld()
    valid = ids[:, 1] >= 32
    if valid.sum() != 80 or not np.array_equal(m.prior[0], y[~valid].mean(0)):
        raise ValueError("Unexpected split or empirical means")
    xv, yv = x[valid], y[valid]
    raw = np.stack([forward(m.w, a) for a in xv])
    scores = []
    for value in GRID:
        pp = np.stack([calibrate(pred, m.prior, a, value) for pred, a in zip(raw, xv)])
        scores.append(dict(weight=value, **metric(pp, yv)))
    # The proxy for the first decision is surviving both transport stages.
    # Among equal survivors use predicted object offset error, then lower weight.
    best = min((r for r in scores if r["weight"] > 0),
               key=lambda r: (-r["both"], -r["carry"], r["selected_mm"], r["weight"]))
    arrays = dict(m.w, weight=np.float64(best["weight"]))
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    data = stream.getvalue()
    files = {f: digest(ROOT/f) for f in ("stage7c/fit.py", "stage7c/world.py", "stage7/fit.py",
             "stage7/world.py", "runs/stage7/model.npz", "runs/stage7/fit.json")}
    record = dict(model_sha256=sha(data), sources=files, selected=best, grid=scores,
                  train=ids[~valid].tolist(), calibration=ids[valid].tolist(),
                  raw=metric(raw, yv), empirical=metric(np.broadcast_to(m.prior, raw.shape), yv),
                  scope="80 grouped development rows for calibration. Not independent performance estimates. "
                        "Reuses the original fitted networks. No confirmation labels or layouts.")
    _install(BASE / "model.npz", data)
    _install(BASE / "fit.json", encoded(record))
    print("Development only", best, "raw", record["raw"], "prior", record["empirical"])


if __name__ == "__main__":
    offline()
    fit()
