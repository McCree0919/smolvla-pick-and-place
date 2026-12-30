"""Single-device, cached, fixed-task SmolVLA flow-matching fine-tuning."""
import argparse, math, json, time, platform
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_model
from policy import build, IO, ROOT, sha, CAM, TASK

def snapshot(net, out, info):
    out.mkdir(parents=True, exist_ok=True)
    path = out/"model.safetensors"
    save_model(net, str(path.with_suffix(".partial")))
    path.with_suffix(".partial").replace(path)
    (out/"training.json").write_text(json.dumps({**info,"sha256":sha(path)},indent=2))

@torch.no_grad()
def encode(net, data, cache, bs):
    if cache.exists():
        return torch.load(cache,map_location="cpu",weights_only=True)
    enc=net.model.vlm_with_expert
    assert not any(p.requires_grad for p in enc.vlm.parameters())
    feats=[]
    for key in ["camera1","camera2"]:
        rgb=torch.from_numpy(data[key])
        blocks=[]
        t=time.perf_counter()
        with torch.autocast("cuda",torch.bfloat16):
            for i, frames in enumerate(rgb.split(bs)):
                imgs,_=net.prepare_images({CAM[0]:frames.cuda().permute(0,3,1,2)})
                block=enc.embed_image(imgs[0])
                blocks.append(block.cpu())
                if i%30==0:
                    print("encoding",key,i*bs,block.shape,round(time.perf_counter()-t,1),flush=True)
        feats.append(torch.cat(blocks))
    torch.save(feats,cache.with_suffix(".partial"))
    cache.with_suffix(".partial").replace(cache)
    return feats

def run(a):
    torch.manual_seed(a.seed)
    out=ROOT/"runs"/a.name
    out.mkdir(exist_ok=True,parents=True)
    if (out/"metrics.jsonl").exists(): raise FileExistsError(f"choose a new run name: {out}")
    net=build(a.start)
    io=IO(net)
    source=ROOT/"data/train.npz"
    ident=sha(source)
    startsha=sha(ROOT/"models"/a.start/"model.safetensors")
    meta={**vars(a),"peak_lr":a.lr,"instruction":TASK,"train_sha256":ident,"source_sha256":startsha,
          "stats_sha256":sha(ROOT/"data/stats.json"),"torch":torch.__version__,
          "python":platform.python_version(),"gpu":torch.cuda.get_device_name(),
          "trainable":sum(p.numel() for p in net.parameters() if p.requires_grad)}
    start=time.perf_counter()
    with np.load(source,allow_pickle=False) as data:
        ids=torch.from_numpy(data["episode_index"]).cuda()
        meta["episodes"]=ids.unique().tolist()
        meta["frames"]=len(ids)
        print(meta,flush=True)
        state=F.pad((torch.from_numpy(data["state"]).cuda()-io.smean)/(io.sstd+1e-8),(0,24))
        act=F.pad((torch.from_numpy(data["action"]).cuda()-io.amean)/(io.astd+1e-8),(0,25))
        cache=ROOT/"data"/f"features512-v1-{startsha[:12]}-{ident[:12]}.pt"
        imgs=[x.cuda() for x in encode(net,data,cache,a.encode_batch)]
    torch.cuda.empty_cache()
    meta["encoding_s"]=time.perf_counter()-start
    params=[p for p in net.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=a.lr,betas=(.9,.95),weight_decay=1e-10,fused=True)
    bs=a.batch
    mask=torch.ones(bs,dtype=torch.bool,device="cuda")
    tokens=io.text.input_ids.expand(bs,-1)
    attention=io.text.attention_mask.bool().expand(bs,-1)
    offsets=torch.arange(50,device="cuda")
    # Clamp padded targets to the last sample of the same episode, mask them out of loss.
    indices=torch.arange(len(ids),device="cuda")
    future=indices[:,None]+offsets
    valid=(future<len(ids)) & (ids[future.clamp(max=len(ids)-1)]==ids[:,None])
    lookups=torch.minimum(future,(indices+valid.sum(1)-1)[:,None])
    assert torch.equal(ids[lookups],ids[:,None].expand_as(lookups))
    net.train()
    torch.manual_seed(a.seed)
    total=0.
    n=0
    print("Training begins",flush=True)
    then=time.perf_counter()
    # Only skip the frozen vision transformer. The language/state path and expert retain gradients.
    with patch.object(net.model.vlm_with_expert,"embed_image",new=lambda emb: emb):
        for step in range(1,a.steps+1):
            scale=step/a.warmup if step<a.warmup else .55+.45*math.cos(math.pi*(step-a.warmup)/max(1,a.steps-a.warmup))
            optimizer.param_groups[0]["lr"]=lr=a.lr*scale
            idx=torch.randint(len(ids),(bs,),device="cuda")
            v=valid[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",torch.bfloat16):
                losses=net.model([x[idx] for x in imgs],[mask,mask],tokens,attention,state[idx],act[lookups[idx]])
                loss=(losses[:,:,:7]*v.unsqueeze(-1)).sum()/(7*v.sum())
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True)
            optimizer.step()
            total+=loss.detach()
            n+=1
            if step in (1,5,10,a.steps) or step%25==0:
                avg=float(total/n)
                row=dict(step=step,lr=lr,mean_loss=avg,grad_norm=float(grad),seconds=time.perf_counter()-then,
                         gpu_mib=round(torch.cuda.max_memory_allocated()/2**20,2))
                print(row,flush=True)
                with (out/"metrics.jsonl").open("a") as fp: fp.write(json.dumps(row,allow_nan=False)+"\n")
                total,n=0.,0
            if step%a.save_every==0 or step==a.steps:
                snapshot(net,out/f"step-{step}",{**meta,**row})
                print("saved",step,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",default="local01")
    p.add_argument("--start",default="base")
    p.add_argument("--steps",type=int,default=1500)
    p.add_argument("--warmup",type=int,default=100)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--encode-batch",type=int,default=8)
    p.add_argument("--save-every",type=int,default=500)
    p.add_argument("--seed",type=int,default=42)
    run(p.parse_args())
