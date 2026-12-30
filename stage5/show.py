"""Select paired examples transparently and replay the actual simulator commands."""
from collections import defaultdict
import json
from stage4.common import read, save
from stage4.render import render
from stage5.film import ARMS, ROOT


def pairs():
    # Selection for illustration is post-hoc. Keep the entire score table visible.
    result=[]
    for split in ("final","stress"):
        path=ROOT/"confirm"/split
        if not read(path/"audit5.json")["ok"]:
            raise ValueError("Unverified trial")
        data=defaultdict(dict)
        for row in map(json.loads,(path/"rollouts.jsonl").read_text().splitlines()):
            data[(row["task"],row["init"],row["seed"])][row["arm"]]=row
        for (task,init,seed),rows in sorted(data.items()):
            net=int(rows["guided"]["success"])-int(rows["heuristic"]["success"])
            result.append((dict(split=split,task=task,init=init,seed=seed),net))
    return result


def choose(records):
    selected=[]
    for split in ("final","stress"):
        subset=[(s,v) for s,v in records if s["split"]==split]
        wins=[s for s,v in subset if v==1]
        same=[r for r in wins if selected and r["task"]==selected[0]["task"]
              and r["init"]==selected[0]["init"] and r["seed"]==selected[0]["seed"]]
        selected.append((same or wins or [subset[0][0]])[0])
    losses=[s for s,v in records if v==-1 and s not in selected]
    if losses:selected.append(losses[0])
    return selected


if __name__=="__main__":
    specs=choose(pairs())
    for s in specs:
        render(ROOT/"confirm"/s["split"],s["task"],s["init"],s["seed"],ARMS,ROOT/"clips")
    save(ROOT/"comparisons.json",specs)
