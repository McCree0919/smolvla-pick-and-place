"""Offline presentation with verified paired clips and the raw score grid."""
import argparse
import base64
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from stage4.common import ROOT, digest, read, save
from stage5 import film, stats
from stage5.local import DEST, Local, features

RUN=DEST/"confirm"
FIELDS=("task","init","seed","arm","success","steps","queries","retries","initial_hash","trace_sha256")


def data():
    rec=stats.analyze(RUN)
    if json.loads(json.dumps(rec,allow_nan=False))!=read(RUN/"results.json"):
        raise ValueError("Outcome export differs from the logs")
    items=[]
    model=Local()
    alignment=defaultdict(list)
    for split in stats.CONDITIONS:
        d=RUN/split
        audit=read(d/"audit5.json")
        if not audit["ok"] or audit["rollouts_sha256"]!=rec["sources"][split]["sha256"]:
            raise ValueError("Run requires verification")
        for r in map(json.loads,(d/"rollouts.jsonl").read_text().splitlines()):
            items.append(dict(condition=split,**{k:r[k] for k in FIELDS}))
            if r["arm"] not in ("guided","servo"):continue
            event=dict(r["events"])
            if not {"align","close"}<=set(event):continue
            with np.load(d/r["trace"]) as trace:
                start,t=event["align"],event["close"]
                s=trace["state"].astype(float);u=trace["requested"].astype(float)
                goal=trace["target"]
                error=[]
                for i in range(start,t-2,3):
                    x=np.r_[features(s[i],s[i,:3]-s[i-1,:3]),u[i:i+3,:3].reshape(-1)]
                    y=1000*(s[i+3,:3]-s[i,:3])
                    error.append([float(np.linalg.norm(y-x@model.coef)),float(np.linalg.norm(y))])
                if error:
                    alignment[split+"/"+r["arm"]].append(dict(
                        distance=float(np.linalg.norm(s[t,:3]-goal)*1000),
                        xy=float(np.linalg.norm(s[t,:2]-goal[:2])*1000),
                        n=t-start,wait=int("wait" in event),errors=error))
    diag={}
    for name,arr in alignment.items():
        m=np.array([v for r in arr for v in r["errors"]])
        diag[name]=dict(n=len(arr),wait=sum(v["wait"] for v in arr),blocks=len(m),
                       dynamics_mm=float(m[:,0].mean()),stationary_mm=float(m[:,1].mean()),
                       median_goal_mm=float(np.median([v["distance"] for v in arr])),
                       median_xy_mm=float(np.median([v["xy"] for v in arr])),
                       mean_correction_steps=float(np.mean([v["n"] for v in arr])))
    save(RUN/"feedback.json",diag)
    rec.update(rollouts=items,feedback=diag,training=read(DEST/"transition.json")["metrics"],
               vision=read(DEST/"target.json")["overall"],protocol=digest(ROOT/"stage5/protocol.json"))
    return rec


def videos():
    examples=[]
    for case in read(DEST/"comparisons.json"):
        pair=dict(**case)
        for video,r in film.read_pair(case):
            with np.load(RUN/case["split"]/r["trace"]) as trace:
                s=trace["state"]
                gap=np.round(500*(s[:,6]-s[:,7]),2).tolist()
                height=np.round(1000*s[:,2],1).tolist()
            pair[r["arm"]]=dict(success=r["success"],steps=r["steps"],queries=r["queries"],events=r["events"],
                                fault=r["first_delayed"],retry=r["retry_steps"],gap=gap,height=height,
                                mp4=base64.b64encode(video.read_bytes()).decode("ascii"))
        examples.append(pair)
    return examples


def generate(path):
    if path.exists():raise FileExistsError(path)
    html=(ROOT/"stage5/dashboard.html").read_text(encoding="utf-8-sig")
    for name,obj in (("__RESULTS__",data()),("__CLIPS__",videos())):
        if html.count(name)!=1:raise ValueError(name)
        html=html.replace(name,json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("</","<\\/"))
    path.write_bytes(html.encode("utf-8"))
    print(path,path.stat().st_size,digest(path))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    generate(p.parse_args().out)
