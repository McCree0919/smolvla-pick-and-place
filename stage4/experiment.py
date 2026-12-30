"""Run the prespecified experiment. One GPU, independent simulator subprocesses."""
import argparse, time, threading, json, itertools
from concurrent.futures import ThreadPoolExecutor
import psutil
import torch
from safetensors.torch import load_model
from stage4.common import *
from stage4.control import ARMS
from stage4.rollout import run_episode
from stage4.predict import FastPolicy,build
from stage4.world import Forecast,WM
from sim.multi_client import Libero

CODE=["stage4/"+name for name in ["common.py","experiment.py","rollout.py","predict.py","control.py","world.py","observations.py","fit.py"]]+[
    "sim/worker.py","sim/client.py","sim/multi_client.py","sim/multi_worker.py","data/stats.json","inference.py","policy.py"]
LOCK=threading.Lock()
def modelpath(seed):
    return OUT/f"multi/s{seed}/step-3000/model.safetensors"
def setup(folder,tasks,starts,seeds,arms,stress,formal):
    def describe(path,sha):
        if digest(path)!=sha:raise ValueError(path)
        return dict(path=path.relative_to(ROOT).as_posix(),sha256=sha)
    policies={str(s):describe(modelpath(s),read(modelpath(s).parent/"training.json")["sha256"]) for s in seeds}
    wm=describe(WM/"weights.pt",read(WM/"metrics.json")["sha256"])
    files={n:digest(ROOT/n) for n in CODE+(["stage4/protocol.json"] if formal else [])}
    params=dict(tasks=tasks,starts=starts,seeds=seeds,arms=arms,stress=stress,files=files,
                policies=policies,world=wm,device=torch.cuda.get_device_name(),formal=formal)
    (folder/"traces").mkdir(parents=True,exist_ok=True)
    path=folder/"setup.json"
    if path.exists() and read(path)!=params:raise RuntimeError("Unmatched evidence folder "+str(folder))
    save(path,params)
    return params

def part(policy,world,folder,params,seed,workers):
    ids=params["tasks"];inits=params["starts"];arms=params["arms"];stress=params["stress"]
    log=folder/"rollouts.jsonl"
    done=set();hashes={}
    if log.exists():
        for line in log.read_text().splitlines():
            r=json.loads(line)
            key=(r["task"],r["init"],r["seed"],r["arm"])
            if key in done or digest(folder/r["trace"])!=r["trace_sha256"]:raise ValueError(key)
            done.add(key);hashes[key[:2]]=r["initial_hash"]
    blocks=[]
    for task in ids:
        jobs=[]
        for i,init in enumerate(inits):
            shift=(task+i+seed)%len(arms)
            for arm in arms[shift:]+arms[:shift]:
                if (task,init,seed,arm) not in done:jobs.append((task,init,arm))
        if jobs:blocks.append(jobs)
    if not blocks:return
    def worker(jobs):
        with Libero(task=jobs[0][0],seed=1000) as env:
            for task,init,arm in jobs:
                row=run_episode(env,policy,world,folder,task,init,seed,arm,stress)
                with LOCK:
                    if hashes.setdefault((task,init),row["initial_hash"])!=row["initial_hash"]:
                        raise ValueError(f"start mismatch at {task}/{init}")
                    with log.open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
                    print(folder.name,seed,task,init,arm,int(row["success"]),row["steps"],row["queries"],
                          row["retries"],round(row["seconds"],2),flush=True)
    free=psutil.virtual_memory().available/2**30
    n=min(len(blocks),workers,max(1,int((free-1.7)/2.1)))
    print("Starting",folder.name,seed,len(blocks),"task blocks with",n,"sim workers",round(free,2),"GiB free",flush=True)
    with ThreadPoolExecutor(n) as pool:
        list(pool.map(worker,[sum(blocks[i::n],[]) for i in range(n)]))

def develop(policy,name="dev"):
    wm=Forecast()
    for stress in (False,True):
        path=OUT/(name+("_fault" if stress else ""))
        params=setup(path,[0,1,6,9],[8],[42],["fixed10","full","heuristic"],stress,False)
        part(policy,wm,path,params,42,1)

def formal(a):
    proto=read(ROOT/"stage4/protocol.json")
    variants=proto["variants"]
    seeds=proto["seeds"]
    torch.manual_seed(101)
    net=build(str(modelpath(seeds[0]).parent))
    policy=FastPolicy(net)
    wm=Forecast()
    while not all((modelpath(s).parent/"training.json").exists() for s in seeds):
        if not a.wait:raise ValueError("Missing second seed")
        time.sleep(3)
    plans={k:setup(OUT/k,proto["tasks"],v["starts"],seeds,proto["arms"],v["stress"],True) for k,v in variants.items()}
    for i,seed in enumerate(seeds):
        if i:
            # Reload parameters in place. Graph correctness is independently rechecked per seed.
            load_model(net,str(modelpath(seed)),strict=True)
        checks=policy.validate()
        save(OUT/f"graph_equivalence_{seed}.json",dict(policies=plans["final"]["policies"],seed=seed,checks=checks))
        for name,params in plans.items():part(policy,wm,OUT/name,params,seed,a.workers)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dev",action="store_true")
    p.add_argument("--name",default="dev")
    p.add_argument("--wait",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    if a.dev:
        policy=FastPolicy(build(str(modelpath(42).parent)))
        policy.validate()
        develop(policy,a.name)
    else:formal(a)
