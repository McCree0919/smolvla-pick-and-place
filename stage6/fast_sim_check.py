"""Verify fast transport and training-only restores against the old servo logs.

With no arguments this replays one historical episode per task without a camera.
Pass --images to check the RGB query frames in the evaluation-only worker.
No new/held-out stage-six results are accessed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from stage6.fast_sim import Libero


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "runs/stage5/confirm"


def verify(env, task, images):
    init, seed = (14, 42) if task % 2 == 0 else (19,137)
    kind = "final" if task % 2 == 0 else "stress"
    folder = HISTORY / kind
    rows = [json.loads(line) for line in (folder / "rollouts.jsonl").read_text().splitlines()]
    [r] = [row for row in rows if row["task"]==task and row["init"]==init and
           row["seed"]==seed and row["arm"]=="servo"]
    path = folder / r["trace"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != r["trace_sha256"]:
        raise RuntimeError("Reference trajectory was modified")
    with np.load(path, allow_pickle=False) as record:
        a, state, reward, done, query = [record[k] for k in
                                         ("action","state","reward","done","query_steps")]
        frames = record["query_rgb"] if images else None
    t = dict(r["events"])["align"]
    obs = env.reset(init, task)
    np.testing.assert_array_equal(obs["state"], state[0])
    if images:
        for fn in (env.save,env.restore,env.labels):
            try:
                fn()
            except RuntimeError:
                pass
            else:
                raise RuntimeError("Training method accessible during evaluation")
        np.testing.assert_array_equal(np.stack([obs["image"],obs["image2"]]), frames[0])
    else:
        np.testing.assert_array_equal(env.labels()["delta"], np.zeros(3))
    tic = time.perf_counter()

    def check(start, end):
        [row] = env.chunk(a[start:end], sparse=True, images=False)
        obs, _, stop, meta = row
        assert set(obs) == {"task","state"} and meta["step"] == end
        np.testing.assert_array_equal(meta["state_history"], state[start+1:end+1])
        np.testing.assert_array_equal(meta["reward_history"], reward[start:end])
        np.testing.assert_array_equal(obs["state"], state[end])
        assert stop==done[end-1]
        if images and end in query:
            q = env.observe()
            np.testing.assert_array_equal(q["state"], obs["state"])
            idx = np.flatnonzero(query==end).item()
            np.testing.assert_array_equal(np.stack([q["image"],q["image2"]]), frames[idx])

    if images:
        ends = sorted(set(map(int,query[1:])) | set(range(5,len(a),5)) | {len(a)})
        for start, end in zip([0]+ends, ends):
            check(start, end)
        total = len(a)
    else:
        check(0,t)
        before = env.labels()
        assert env.save()==t
        # Disturb pose, gripper and orientation before attempting a restore.
        test = np.tile(np.array([.08,0,.3,.12,.01,0.,1.], np.float32),(7,1))
        env.chunk(test)
        np.testing.assert_array_equal(env.restore()["state"], state[t])
        assert env.labels()==before
        check(t, t+9)
        np.testing.assert_array_equal(env.restore()["state"], state[t])
        assert env.labels()==before
        for j in range(t,len(a),3):
            check(j, min(j+3,len(a)))
            labels = env.labels()
            assert not labels["grasp"] or labels["contact"]
            assert labels["delta"][2]==labels["lift"]
        total = len(a)+16
    seconds = time.perf_counter()-tic
    return dict(task=task, init=init, seed=seed, split=kind, trace=r["trace_sha256"],
                steps=len(a), images=0 if not images else 2*len(query),
                restored=0 if images else 2, execution_steps=total, seconds=seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", action="store_true")
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    a = p.parse_args()
    with Libero(training=not a.images,headless=not a.images) as env:
        for task in a.tasks:
            print(json.dumps(verify(env, task, a.images)), flush=True)


if __name__=="__main__":
    main()

