"""Paired, interleaved eager/graph timing on saved development observations."""
import json, time, argparse
from pathlib import Path
import numpy as np
import torch
from policy import build, IO, ROOT, TASK, sha
from inference import Predictor
from trajectories import read_episode

def samples(dev):
    setup=json.loads((dev/"setup.json").read_text())
    protocol=json.loads((ROOT/"protocol.json").read_text(encoding="utf-8-sig"))
    if setup["split"]!="development" or setup["starts"]!=protocol["development"]:
        raise ValueError("Require completed development runs")
    points=[]
    for k in setup["starts"]:
        d=read_episode(dev/"replan10"/f"{k:03d}.npz")
        for step in (0,40,80,120):
            if step>=len(d["action"]): raise ValueError("Development episode too short for timing design")
            obs=dict(image=d["camera1"][step].copy(),image2=d["camera2"][step].copy(),
                     state=d["state"][step].copy(),task=TASK)
            points.append((k,step,obs,d["seed"]+10000*k+step))
    return setup,points

def bench(dev,output):
    setup,points=samples(dev)
    path=(ROOT/setup["checkpoint"]).resolve()
    if sha(path/"model.safetensors")!=setup["sha256"]: raise ValueError("checkpoint mismatch")
    torch.manual_seed(42)
    net=build(str(path))
    io=IO(net)
    runners={"eager":Predictor(net,io,False),"graph":Predictor(net,io,True)}
    for runner in runners.values():
        for _ in range(3): runner.query(points[0][2],0)
    torch.cuda.synchronize()
    pairs=[]
    for i,(k,step,obs,seed) in enumerate(points):
        row=dict(init=k,step=step,seed=seed)
        results={}
        for name in list(runners)[::(-1 if i%2 else 1)]:
            torch.cuda.synchronize()
            start=time.perf_counter()
            results[name]=runners[name].query(obs,seed)
            torch.cuda.synchronize()
            row[name+"_ms"]=(time.perf_counter()-start)*1000
        delta=float(np.max(np.abs(results["eager"]-results["graph"])))
        row["max_abs"]=delta
        pairs.append(row)
        print(row,flush=True)
    summary={key:dict(zip(["p50_ms","p95_ms"],np.percentile([r[key+"_ms"] for r in pairs],[50,95]).tolist()))
             for key in runners}
    summary["ratio_p50"]=summary["eager"]["p50_ms"]/summary["graph"]["p50_ms"]
    summary["max_abs"]=max(r["max_abs"] for r in pairs)
    summary.update(sha256=setup["sha256"],queries=len(points),commands=len(points)*50,device=torch.cuda.get_device_name(),
                   scope="Batch 1. Host RGB + state to raw CPU action chunk, including transfers. No reset, simulation, video, warmup or capture.",pairs=pairs)
    output.write_text(json.dumps(summary,indent=2,allow_nan=False))
    print({k:v for k,v in summary.items() if k!="pairs"})
    assert summary["max_abs"]<=1e-5

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dev",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    bench(a.dev,a.output)
