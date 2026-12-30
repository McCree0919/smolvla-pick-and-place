"""Joint flow matching on ten language-conditioned LIBERO tasks. Single GPU."""
import argparse, math, time, json
from unittest.mock import patch
import torch
import torch.nn.functional as F
from safetensors.torch import load_model
from policy import build,IO
from train import snapshot
from stage4.common import *

def load_training(net,io,keys):
    info={k:read(cache(k).with_suffix(".json")) for k in keys}
    sizes=[info[k]["frames"] for k in keys]
    n=sum(sizes)
    print("Loading features",n,flush=True)
    z=[torch.empty(n,64,960,device="cuda",dtype=torch.bfloat16) for _ in range(2)]
    states=[];actions=[];episodes=[];tasks=[]
    already=set()
    off=0
    base=digest(ROOT/"models/base/model.safetensors")
    for k,size in zip(keys,sizes):
        with np.load(source(k)) as d:
            assert str(d["instruction"])==TASKS[k]
            ep=d["episode_index"]
            assert not already.intersection(ep)
            already.update(ep.tolist())
            states.append(d["state"]);actions.append(d["action"]);episodes.append(ep)
            tasks.append(torch.full((size,),k,dtype=torch.long))
        assert info[k]["base"]==base and info[k]["source"]==digest(source(k)) and info[k]["features"]==digest(cache(k))
        blocks=torch.load(cache(k),weights_only=True,map_location="cpu")
        for dest,block in zip(z,blocks,strict=True):
            assert block.dtype==torch.bfloat16
            dest[off:off+size].copy_(block)
        off+=size
        del blocks,block
    rawstate,rawaction,ids=(torch.as_tensor(np.concatenate(x),device="cuda") for x in [states,actions,episodes])
    state=F.pad((rawstate-io.smean)/(io.sstd+1e-8),(0,24))
    act=F.pad((rawaction-io.amean)/(io.astd+1e-8),(0,25))
    tasks=torch.cat(tasks).cuda()
    tok=net.model.vlm_with_expert.processor.tokenizer
    txt=tok([x+"\n" for x in TASKS],padding="max_length",truncation=True,max_length=48,return_tensors="pt").to("cuda")
    assert len(torch.unique(txt.input_ids,dim=0))==10
    ix=torch.arange(n,device="cuda")
    future=ix[:,None]+torch.arange(50,device="cuda")
    valid=(future<n)&(ids[future.clamp(max=n-1)]==ids[:,None])
    target=torch.minimum(future,(ix+valid.sum(1)-1)[:,None])
    assert (ids[target]==ids[:,None]).all()
    return (z,state,act,tasks,txt.input_ids,txt.attention_mask.bool(),target,valid),info

def fit(net,dataset,info,args,seed):
    out=OUT/args.name/f"s{seed}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.jsonl").exists():raise FileExistsError(out)
    net.train()
    torch.manual_seed(seed)
    z,state,act,tasks,tokens,language_masks,target,valid=dataset
    n=len(state);bs=args.batch
    idx=torch.zeros(bs,dtype=torch.long,device="cuda")
    noise=torch.zeros((bs,50,32),device="cuda")
    times=torch.zeros(bs,device="cuda")
    mask=torch.ones(bs,device="cuda",dtype=torch.bool)
    params=[p for p in net.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=args.lr,betas=(.9,.95),weight_decay=1e-10,fused=True)
    def sample():
        idx.random_(n)
        noise.normal_()
        # Inverse CDF of Beta(1.5, 1) as used in SmolVLA.
        times.uniform_().pow_(2/3).mul_(.999).add_(.001)
    def step_fn():
        optimizer.zero_grad(set_to_none=True)
        v=valid[idx]
        t=tasks[idx]
        with torch.autocast("cuda",torch.bfloat16,cache_enabled=False):
            losses=net.model([m[idx] for m in z],[mask,mask],tokens[t],language_masks[t],
                             state[idx],act[target[idx]],noise=noise,time=times)
            loss=(losses[:,:,:7]*v[:,:,None]).sum()/(7*v.sum())
        loss.backward()
        return loss.detach()
    print("setup",seed,bs,n,flush=True)
    then=time.perf_counter()
    meta=dict(**vars(args),seed=seed,frames=n,files=info,trainable=sum(p.numel() for p in params),
              source=digest(ROOT/"models/base/model.safetensors"),peak_lr=args.lr,
              stats=digest(ROOT/"data/stats.json"),trainer=digest(Path(__file__)),device=torch.cuda.get_device_name(),
              pytorch=torch.__version__)
    with patch.object(net.model.vlm_with_expert,"embed_image",new=lambda x:x):
        if not args.eager:
            # Cache the constant attention masks for the fixed token layout during capture.
            const={};ctor=torch.tensor
            def constant(val,*a,**kw):
                if not str(kw.get("device","cpu")).startswith("cuda"):return ctor(val,*a,**kw)
                key=repr((val,a,kw))
                if key not in const:
                    if torch.cuda.is_current_stream_capturing():raise ValueError(key)
                    const[key]=ctor(val,*a,**kw)
                return const[key]
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream),patch.object(torch,"tensor",constant):
                for _ in range(3):
                    sample()
                    ref=step_fn()
                grad_ref=net.model.action_out_proj.weight.grad.detach().clone()
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream),patch.object(torch,"tensor",constant):
                graph_loss=step_fn()
            for _ in range(2):
                graph.replay()
                torch.testing.assert_close(ref,graph_loss,rtol=1e-4,atol=1e-5)
                torch.testing.assert_close(grad_ref,net.model.action_out_proj.weight.grad,rtol=1e-3,atol=1e-5)
            print("graph matched eager loss and output projection gradient twice",flush=True)
        total=0.;count=0
        torch.manual_seed(seed)
        for i in range(1,args.steps+1):
            lr=args.lr*(i/args.warm if i<args.warm else .55+.45*math.cos(math.pi*(i-args.warm)/max(1,args.steps-args.warm)))
            optimizer.param_groups[0]["lr"]=lr
            sample()
            if args.eager:loss=step_fn()
            else:
                graph.replay()
                loss=graph_loss
            norm=torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True)
            optimizer.step()
            total+=loss
            count+=1
            if i in (1,5,10,args.steps) or i%50==0:
                row=dict(step=i,lr=lr,loss=float(total/count),grad_norm=float(norm),seconds=time.perf_counter()-then,
                         gpu_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
                with (out/"metrics.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
                print(seed,row,flush=True)
                count=0;total=0.
            if i==args.steps or i%args.save_every==0:
                snapshot(net,out/f"step-{i}",{**meta,**row})
                print("saved",seed,i,flush=True)

def main(a):
    keys=[int(x) for x in a.tasks.split(",")]
    net=build("base")
    deadline=time.time()+1800
    while not all(cache(k).with_suffix(".json").exists() for k in keys):
        if time.time()>deadline:raise TimeoutError("Features missing")
        time.sleep(3)
    data,info=load_training(net,IO(net),keys)
    for i,s in enumerate(a.seeds.split(",")):
        if i:
            net.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            load_model(net,str(ROOT/"models/base/model.safetensors"),strict=True)
        fit(net,data,info,a,int(s))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tasks",default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--seeds",default="42,137")
    p.add_argument("--name",default="multi")
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--warm",type=int,default=160)
    p.add_argument("--save-every",type=int,default=1500)
    p.add_argument("--eager",action="store_true")
    main(p.parse_args())
