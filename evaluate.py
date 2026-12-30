"""Deterministic LIBERO rollouts. Every attempted episode is retained, including failures."""
import argparse, json, hashlib, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import psutil
import torch
import imageio_ffmpeg
from policy import build, IO, ROOT, sha, TASK
from sim.client import Libero
from inference import Predictor

PROTOCOL=ROOT/"protocol.json"
P=json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
assert P["instruction"]==TASK
GPU_LOCK=threading.Lock()
FILE_LOCK=threading.Lock()

def encode(path,cam1,cam2):
    sink=imageio_ffmpeg.write_frames(str(path),(512,256),fps=20,codec="libx264",quality=8,
                                     output_params=["-threads","2","-movflags","+faststart"])
    sink.send(None)
    try:
        for a,b in zip(cam1,cam2,strict=True):
            sink.send(np.concatenate([a,b],axis=1).tobytes())
    finally:
        sink.close()
    if not path.is_file() or path.stat().st_size<1000: raise OSError(path)

def rollout(env,runner,init,arm,length,out):
    start=time.perf_counter()
    obs=env.reset(init)
    frames=[obs]
    cmds,latencies,rewards,terminals=[],[],[],[]
    finished=False
    while not finished:
        t=len(cmds)
        with GPU_LOCK:
            stamp=time.perf_counter()
            pred=runner.query(obs,P["seed"]+10000*init+t)
            latencies.append(round((time.perf_counter()-stamp)*1000,4))
        if pred.shape!=(P["chunk_length"],7) or not np.isfinite(pred).all():
            raise ValueError("Invalid model predictions")
        act=np.clip(pred[:min(length,P["max_steps"]-t)],-1.,1.)
        act[:,6]=np.where(act[:,6]>=0.,1.,-1.)
        replies=env.chunk(act)
        if not replies: raise RuntimeError("Empty simulator reply")
        for command,(obs,reward,finished,info) in zip(act,replies):
            frames.append(obs)
            cmds.append(command)
            rewards.append(reward)
            terminals.append(finished)
        if len(cmds)>P["max_steps"] or (not finished and len(cmds)==P["max_steps"]):
            raise RuntimeError("Simulator time limit mismatch")
    elapsed=time.perf_counter()-start
    row=dict(task=P["task"],seed=P["seed"],init=init,arm=arm,success=bool(info["is_success"]))
    path=out/arm/f"{init:03d}.npz"
    camera1,camera2,state=[np.stack([f[key] for f in frames]) for key in ("image","image2","state")]
    np.savez(path,**row,instruction=TASK,camera1=camera1,camera2=camera2,state=state,
             action=np.array(cmds,np.float32),reward=np.array(rewards,np.float32),done=np.array(terminals,bool))
    video=path.with_suffix(".mp4")
    encode(video,camera1,camera2)
    h=hashlib.sha256()
    for a in (camera1,camera2,state): h.update(a[0].tobytes())
    row.update(steps=len(cmds),truncated=bool(info["truncated"]),latencies_ms=latencies,seconds=elapsed,
               gpu_mib=round(torch.cuda.max_memory_allocated()/2**20,2),initial_hash=h.hexdigest(),
               video=video.relative_to(out).as_posix(),trajectory=path.relative_to(out).as_posix())
    return row

def evaluate(a):
    if a.arm and a.split=="evaluation":
        raise ValueError("Final evaluation requires both matched arms")
    ckpt=a.checkpoint if a.checkpoint in ("base","butter") else str((ROOT/a.checkpoint).resolve())
    model_root=ROOT/"models"/ckpt
    digest=sha(model_root/"model.safetensors")
    if a.split=="evaluation" and not (model_root/"training.json").is_file():
        raise ValueError("Final evaluation requires locally trained weights")
    if (model_root/"training.json").is_file():
        training=json.loads((model_root/"training.json").read_text())
        if training["sha256"]!=digest or training["stats_sha256"]!=sha(ROOT/"data/stats.json"):
            raise ValueError("Weights or normalization changed")
    torch.manual_seed(P["seed"])
    net=build(ckpt,P["flow_steps"])
    runner=Predictor(net,IO(net),not a.eager)
    out=ROOT/"runs"/a.name
    out.mkdir(parents=True,exist_ok=True)
    arms=P["arms"] if not a.arm else {a.arm:P["arms"][a.arm]}
    starts=P[a.split]
    if a.limit:
        if a.split=="evaluation": raise ValueError("Cannot truncate the final split")
        starts=starts[:a.limit]
    setup=dict(sha256=digest,checkpoint=a.checkpoint,protocol_sha256=sha(PROTOCOL),split=a.split,
               starts=starts,arms=arms,eager=a.eager,device=torch.cuda.get_device_name(),
               files={k:sha(ROOT/k) for k in ("inference.py","evaluate.py","policy.py","sim/worker.py","sim/client.py")})
    meta=out/"setup.json"
    if meta.exists() and json.loads(meta.read_text())!=setup:
        raise RuntimeError("Run settings differ; choose another run name")
    meta.write_text(json.dumps(setup,indent=2))
    seen=set()
    initial={}
    for arm in arms:
        (out/arm).mkdir(exist_ok=True)
        log=out/(arm+".jsonl")
        if log.exists():
            for line in log.read_text().splitlines():
                r=json.loads(line)
                if not (out/r["video"]).exists() or not (out/r["trajectory"]).exists(): raise OSError(r)
                seen.add((r["init"],arm))
                initial[r["init"]]=r["initial_hash"]
    jobs=[]
    for i,k in enumerate(starts):
        for arm in list(arms)[::(-1 if i%2 else 1)]:
            if (k,arm) not in seen: jobs.append((k,arm))
    if not jobs: return
    # Exclude initialization and graph compilation from per-query timings.
    with np.load(ROOT/"data/train.npz") as d:
        fake=dict(image=d["camera1"][0].copy(),image2=d["camera2"][0].copy(),state=d["state"][0].copy(),task=TASK)
        runner.query(fake,0)
    # Two native worker processes consumed ~3.84 GiB in the concurrency smoke test.
    # Keep headroom for the desktop and video encoding. A request is an upper bound.
    available=psutil.virtual_memory().available/2**30
    workers=min(a.workers,max(1,int((available-2.0)/2.35)))
    print("Starting",len(jobs),"rollouts with",workers,"workers,",round(available,2),"GiB free RAM",flush=True)
    def worker(block):
        if not block: return
        with Libero(task=P["task"],seed=P["seed"]) as env:
            for k,arm in block:
                row=rollout(env,runner,k,arm,arms[arm],out)
                with FILE_LOCK:
                    if initial.setdefault(k,row["initial_hash"])!=row["initial_hash"]:
                        raise RuntimeError(f"Initial observations differ for pair {k}")
                    with (out/(arm+".jsonl")).open("a") as f:
                        f.write(json.dumps(row,allow_nan=False)+"\n")
                    print(arm,k,row["success"],row["steps"],round(row["seconds"],2),
                          "s p50 ms",round(float(np.median(row["latencies_ms"])),1),flush=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(worker,[jobs[i::workers] for i in range(workers)]))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--name",required=True)
    p.add_argument("--split",choices=["development","evaluation"],default="development")
    p.add_argument("--arm",choices=list(P["arms"]))
    p.add_argument("--limit",type=int)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--eager",action="store_true")
    evaluate(p.parse_args())
