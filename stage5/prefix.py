"""Check that no controller changed the common approach before contact correction."""
import json
from pathlib import Path
import numpy as np
from stage4.common import OUT, save
from stage5.stats import read_logs

def check(folder):
    rows,_=read_logs(folder)
    totals={}
    for key,r in rows.items():
        split,k,i,s,arm=key
        if arm!="guided": continue
        t=dict(r["events"])["align"]
        base=folder/split
        def trace(name):
            return np.load(base/rows[(split,k,i,s,name)]["trace"],allow_pickle=False)
        with trace("heuristic") as ref:
            steps=ref["query_steps"]
            n=int(np.searchsorted(steps,t))+1
            if n>len(steps) or steps[n-1]!=t:raise ValueError(f"Reference query missing at {key}")
            fields={name:ref[name][:end] for name,end in
                    (("state",t+1),("requested",t),("action",t),("query_steps",n),("raw_plans",n),("query_rgb",n))}
            for alt in ("guided","servo"):
                with trace(alt) as data:
                    for name,expected in fields.items():
                        if not np.array_equal(data[name][:len(expected)],expected):
                            raise ValueError(f"{alt}: {name} diverged before alignment at {key}")
                totals[split+"/"+alt]=totals.get(split+"/"+alt,0)+1
    return totals

if __name__=="__main__":
    directory=OUT.parent/"stage5/confirm"
    counts=check(directory)
    print(counts)
    save(directory/"prefix.json",counts)
