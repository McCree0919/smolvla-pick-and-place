"""Check every legacy heuristic decision using only the historical prefix and policy plan."""
import json
from stage4.common import OUT, digest
from stage4.recheck import SPLITS
import numpy as np
from stage5.control import Control


def check_baseline():
    counts=dict(episodes=0,steps=0,queries=0,retries=0)
    for split in SPLITS:
        folder=OUT/split
        for r in map(json.loads,(folder/"rollouts.jsonl").read_text().splitlines()):
            if r["arm"]!="heuristic":continue
            path=folder/r["trace"]
            if digest(path)!=r["trace_sha256"]:raise ValueError("Unverified baseline trace")
            with np.load(path) as d:
                truth=d["requested"]
                states=d["state"]
                history=[states[0]]
                log=[]
                retries=[]
                def issue(commands):
                    end=min(len(truth),len(log)+len(commands))
                    history.extend(states[len(log)+1:end+1])
                    log.extend(commands[:end-len(log)])
                    return end==len(truth)
                controller=Control("heuristic",np.zeros(3),None)
                for step,plan in zip(d["query_steps"],d["plans"],strict=True):
                    if step!=len(log):raise ValueError("Unexpected replanning time")
                    if controller.execute(plan,history,log,len(retries),issue):retries.append(int(step))
                if retries!=r["retry_steps"] or not np.array_equal(truth,log):
                    raise ValueError(f"Not the same baseline: {path}")
                for field in counts:
                    counts[field]+=1 if field=="episodes" else r[field]
    return counts


if __name__=="__main__":
    print(check_baseline())
