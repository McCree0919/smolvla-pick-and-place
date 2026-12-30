"""Evaluate the recorded, pre-action predictions on policy rollouts without fitting any model."""
import json
import numpy as np
from stage4.common import OUT, digest, read, save
from stage4.control import H, gap
from stage4.recheck import SPLITS


def measure(directory):
    setup = read(directory/"setup.json")
    records = list(map(json.loads,(directory/"rollouts.jsonl").read_text().splitlines()))
    records = [r for r in records if r["arm"]=="adaptive"]
    expected = {(t,i,s) for t in setup["tasks"] for i in setup["starts"] for s in setup["seeds"]}
    if len(records)!=len(expected) or {(r["task"],r["init"],r["seed"]) for r in records} != expected:
        raise ValueError("Incomplete adaptive evaluation")
    items = []
    truncated = changed = 0
    for r in records:
        path = directory/r["trace"]
        if digest(path)!=r["trace_sha256"]:
            raise ValueError("Trace checksum mismatch")
        with np.load(path) as d:
            states = d["state"].astype(np.float64)
            actions = d["action"]
            if r["retries"] or min(d["horizons"])<10:
                raise ValueError("Expected at least 10 planned actions")
            for t,plan,forecast in zip(d["query_steps"],d["plans"],d["forecasts"],strict=True):
                if t+10>len(actions):
                    truncated += 1
                    continue
                if not np.array_equal(actions[t:t+10],plan[:10]):
                    changed += 1
                    continue
                p = forecast[H.index(10)].astype(np.float64)
                s,y = states[t],states[t+10]
                empty = bool((actions[t+3:t+10,6]>0).all() and gap(y)<.006)
                items.append((np.linalg.norm(p[:3]-y[:3]),np.linalg.norm(s[:3]-y[:3]),
                              abs(p[3]-gap(y)),abs(gap(s)-gap(y)),p[4],float(empty)))
    a = np.array(items)
    if not len(items) or len(items)+truncated+changed!=sum(r["queries"] for r in records):
        raise ValueError("Query count mismatch")
    if changed and not setup["stress"]:
        raise ValueError("Unexpected action override")
    pred = a[:,4]>=.5
    pos = a[:,5]>0
    return dict(arm="adaptive", horizon=10, episodes=len(records), n=len(items),
                short_terminal_windows=truncated, changed_by_fault=changed,
                position_mm=float(1000*a[:,0].mean()), persistence_mm=float(1000*a[:,1].mean()),
                gap_mae_mm=float(1000*a[:,2].mean()), persistence_gap_mm=float(1000*a[:,3].mean()),
                empty_tp=int((pred&pos).sum()), empty_fp=int((pred&~pos).sum()),
                empty_fn=int((~pred&pos).sum()), empty_tn=int((~pred&~pos).sum()),
                empty_brier=float(np.square(a[:,4]-a[:,5]).mean()))


if __name__=="__main__":
    for name in SPLITS:
        folder=OUT/name
        m=measure(folder)
        print(name,m)
        save(folder/"policy_forecasts.json",m)
