"""Generate an offline comparison after verifying the report and replay sidecars."""
import argparse
import base64
import json
import numpy as np
from stage4.common import OUT, ROOT, digest, read, save
from stage4.recheck import costs
from stage4.forecast_check import measure
from stage4.film import PAIRS, ARMS, validate
from stage4.verify import run

NAMES = ("final", "stress")
NOTES = {
    "final": "反例。两组都在抓取后遇到困难。固定 10 步策略自行重抓，第 208 步完成。完整方法第 70 步启动退回，最终超时。",
    "stress": "正例。两边都从第 41 个动作索引开始，连续 14 步被强制张开。完整方法第 70 步退回，在第 218 步成功。固定 10 步策略用完 280 步仍未完成。",
}

def collect(folder):
    run(folder,verify=True)
    r=read(folder/"report.json")
    a=read(folder/"audit.json")
    if not a["ok"] or r["sha256"]!=a["rollouts_sha256"] or r["n_rows"]!=a["episodes"]:
        raise ValueError(f"Report not audited: {folder}")
    c=costs(r)
    save(folder/"query_cost.json",c)
    forecasts=measure(folder)
    save(folder/"policy_forecasts.json",forecasts)
    return dict(r=r,d=read(folder/"decisions.json"),cost=c,forecasts=forecasts)

def embedded_clips():
    movies={}
    for name,task,init,_,results in PAIRS:
        m=dict(task=task,init=init,seed=42,note=NOTES[name])
        for k,(video,v) in zip(ARMS, validate(name,task,init,results),strict=True):
            if v["setup_sha256"]!=digest(OUT/name/"setup.json"):
                raise ValueError("Replay used a different setup")
            m[k]=dict(ok=v["success"],steps=v["steps"],data=base64.b64encode(video.read_bytes()).decode("ascii"))
        movies[name]=m
    movies["guard"]=guard_case(3,80,(280,False),(161,True))
    movies["counter"]=guard_case(4,90,(262,True),(280,False))
    return movies

def guard_case(task,at,original,guarded):
    """A pair must match up to the exact control boundary where regrasp was allowed."""
    folder = OUT/"holdout/final"
    rows = [r for r in map(json.loads,(folder/"rollouts.jsonl").read_text().splitlines())
            if (r["task"],r["init"],r["seed"])==(task,38,137)]
    pair = {}
    saved = {}
    for arm,(steps,success),retries in (("full",original,[at]),("guarded",guarded,[])):
        row, = [v for v in rows if v["arm"]==arm]
        stem = f"final_t{task}_i38_s137_"+arm
        meta = read(OUT/f"clips/{stem}.json")
        video = OUT/f"clips/{stem}.mp4"
        if not (meta["verified"] and meta["video_sha256"]==digest(video)
                and meta["setup_sha256"]==digest(folder/"setup.json")
                and row["trace_sha256"]==meta["trace_sha256"]==digest(folder/row["trace"])
                and row["retry_steps"]==retries and row["steps"]==steps and row["success"]==success):
            raise ValueError("Follow-up clip does not match recorded intervention")
        with np.load(folder/row["trace"]) as a:
            k=a["query_steps"].tolist().index(at)
            saved[arm]=(a["state"][:at+1],a["action"][:at],a["forecasts"][k],a["plans"][k])
        pair[arm]=dict(steps=steps,ok=success,data=base64.b64encode(video.read_bytes()).decode("ascii"))
    if not all(np.array_equal(x,y) for x,y in zip(saved["full"],saved["guarded"],strict=True)):
        raise ValueError("Prior trajectories diverged before intervention")
    states,_,forecast,plan=saved["full"]
    return dict(**pair,task=task,at=at,gap=round(float(forecast[1,3]*1000)),
                drop=round(float((states[-1,2]-forecast[2,2])*1000)),opened=int(np.sum(plan[:10,6]<0)))

def package(path):
    if path.exists():
        raise FileExistsError(path)
    info={}
    h={}
    for base,key in [(OUT,"主实验"),(OUT/"holdout","复测")]:
        group={}
        for n in NAMES:
            group[n]=collect(base/n)
            h[key+(" · 正常" if n=="final" else " · 延迟")+" · 逐场记录 SHA-256"]=group[n]["r"]["sha256"]
        if base==OUT: info.update(group)
        else: info["follow"]=group
    proto=read(OUT/"final/setup.json")
    meta=[read(OUT/f"multi/s{s}/step-3000/training.json") for s in (42,137)]
    w=read(OUT/"world_v2/metrics.json")
    for v in meta:
        if v["sha256"]!=proto["policies"][str(v["seed"])]["sha256"]:raise ValueError("Checkpoint differs")
        h[f"SmolVLA · 种子 {v['seed']} · SHA-256"]=v["sha256"]
    if w["sha256"]!=proto["world"]["sha256"]:raise ValueError("World model differs")
    h["动作条件世界模型 · SHA-256"]=w["sha256"]
    for n in NAMES:
        for base in (OUT,OUT/"holdout"):
            conf=read(base/n/"setup.json")
            if any(conf[k]!=proto[k] for k in ("policies","world","device")):raise ValueError("Cross-study model mismatch")
    info.update(wm=w["metrics"]["replays"],hashes=h,vram=f"{max(v['gpu_mib'] for v in meta)/1024:.2f}")
    html=(ROOT/"stage4/dashboard.html").read_text(encoding="utf-8-sig")
    for placeholder,obj in (("__DATA__",info),("__MOVIES__",embedded_clips())):
        if html.count(placeholder)!=1:raise ValueError(placeholder)
        html=html.replace(placeholder,json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("</","<\\/"))
    path.write_bytes(html.encode("utf-8"))
    print(path.name,path.stat().st_size,digest(path))

if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    package(p.parse_args().out)
