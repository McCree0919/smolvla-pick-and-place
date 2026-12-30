"""Fit a compact ensemble world model on matched counterfactual outcomes."""
from collections import Counter
from pathlib import Path
import hashlib, json, time
import numpy as np
from stage4.common import ROOT,save,digest,read
from stage6.world import RUN,OUTPUTS,SCALE,N,features,forward,score,select,utility,FIXED
from stage6.collect import sources,OUT

VALID=(27,37,47)
ENSEMBLE=8
UPDATES=1100

def targets(branch,goal):
    phases=branch['phases']
    c=phases['close'];end=phases['end'];probe=phases['probe1']
    def gap(p):
        s=p['state']
        return (s[6]-s[7])*.5
    vector=np.r_[np.array(c['state'][:3])-goal,c['t'],gap(phases.get('prelift',end)),
                 end['delta'],gap(end),float(end['contact']),probe['delta'],gap(probe),float(probe['contact']),
                 float(probe['lift']>.03 and probe['contact'])]
    return (vector/SCALE).astype(np.float32)

def dataset():
    meta=read(OUT/'manifest.json')
    if any(digest(ROOT/f)!=v for f,v in meta.items()):raise ValueError('changed collection inputs')
    x=[];y=[];ids=[];checks={};executed=0
    for key,(folder,row) in sorted(sources().items()):
        task,i,seed=key
        path=OUT/f't{task}_i{i}_s{seed}.json'
        sample=read(path)
        checks[path.name]=digest(path)
        if list(key)!=sample['key'] or sample['source']!=row['trace_sha256']:raise ValueError(path)
        goal=np.array(sample['target'],np.float32)
        x.append(features(task,goal,sample['context']))
        matrix=np.full((N,2,len(OUTPUTS)),np.nan,dtype=np.float32)
        for b in sample['branches']:
            cell=matrix[b['option'],int(b['stress'])]
            if np.isfinite(cell).any():raise ValueError('repeated branch')
            cell[:]=targets(b,goal)
            executed+=int('identical_to' not in b)
        if not np.isfinite(matrix).all():raise ValueError('incomplete state')
        ids.append(key);y.append(matrix)
    if len(ids)!=280 or not len(set(ids))==len(ids):raise ValueError('wrong training grid')
    return np.stack(x),np.stack(y),np.array(ids),checks,executed

def train(x,y,seed):
    import torch
    if torch.cuda.device_count()!=1 or '5080' not in torch.cuda.get_device_name():raise RuntimeError('requires the local RTX 5080')
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    k=ENSEMBLE
    tx=torch.tensor(x,device='cuda');ty=torch.tensor(y,device='cuda')
    shapes=(x.shape[-1],64,64,48,2*len(OUTPUTS))
    params={}
    for j,(a,b) in enumerate(zip(shapes,shapes[1:])):
        w=torch.randn((k,a,b),device='cuda')*(1.55/a)**.5
        params[f'w{j}']=torch.nn.Parameter(w)
        params[f'b{j}']=torch.nn.Parameter(torch.zeros((k,1,b),device='cuda'))
    opt=torch.optim.AdamW(params.values(),lr=.003,weight_decay=.012,fused=True)
    # One resampling unit contains an entire prefix and its 12 potential responses.
    bags=torch.randint(len(x),(k,len(x)),device='cuda')
    ix=tx[bags].flatten(1,2);iy=ty[bags].flatten(1,2)
    weights=torch.tensor([1.,1.,2.,.5,.6,.4,.4,.7,.35,.25,.5,.5,1.,.3,.7,2.],device='cuda')
    # Upweight the sparse failures without giving the model a condition flag.
    weights=weights*(1.+1.5*(1.-iy[...,15:16]))
    history=[]
    for i in range(UPDATES):
        if i in (750,970):opt.param_groups[0]['lr']*=.32
        opt.zero_grad(set_to_none=True)
        v=ix
        for j in range(4):
            v=torch.baddbmm(params[f'b{j}'],v,params[f'w{j}'])
            if j<3:v=torch.nn.functional.silu(v)
        pred=v.reshape_as(iy)
        loss=((pred-iy).square()*weights).mean()
        loss.backward()
        opt.step()
        if i in (0,99,499,UPDATES-1):
            history.append([i+1,float(loss.detach().item())])
    if not all(np.isfinite(v) for _,v in history):raise RuntimeError('unstable fit')
    arrays={n:p.detach().cpu().numpy() for n,p in params.items()}
    arrays['prior']=y.mean(0)
    # Verify CPU rollout inference agrees with the GPU model.
    with torch.no_grad():
        v=tx[0].expand(k,-1,-1)
        for j in range(4):
            v=torch.baddbmm(params[f'b{j}'],v,params[f'w{j}'])
            if j<3:v=torch.nn.functional.silu(v)
        err=np.max(np.abs(v.cpu().numpy().reshape(k,N,2,-1)-forward(arrays,x[0])))
        if err>2e-5:raise ValueError('CPU/GPU forward mismatch')
    return arrays,dict(loss=history,max_export_error=float(err),device=torch.cuda.get_device_name(),
                       parameters=sum(p.numel() for p in params.values()),max_alloc_mib=torch.cuda.max_memory_allocated()/2**20)

def evaluate(weights,x,y):
    predictions=np.array([forward(weights,z) for z in x])
    mean=predictions.mean(1)
    choice=np.array([select(score(p)) for p in predictions])
    def metric(p):
        err=(p-y)*SCALE
        return dict(close_mm=float(1000*np.linalg.norm(err[...,:3],axis=-1).mean()),
                    handoff_mm=float(1000*np.linalg.norm(err[...,5:8],axis=-1).mean()),
                    lifted_mm=float(1000*np.linalg.norm(err[...,10:13],axis=-1).mean()),
                    retention_mse=float(np.square(p[...,15].clip(0,1)-y[...,15]).mean()))
    def describe(o):
        v=y[np.arange(len(y)),o]
        return dict(n=int(v[...,15].size),retained=int(v[...,15].sum()),
                    vertical_mm=float(v[...,12].mean()*90),utility=float(utility(v).mean()))
    prior=select(score(weights['prior'][None]))
    return dict(prefixes=len(x),outcomes=int(len(x)*N*2),model=metric(mean),
                shuffled_options=metric(np.roll(mean,2,axis=1)),no_context=metric(weights['prior'][None]),
                action_average=metric(mean.mean(1,keepdims=True)),
                option_counts=np.bincount(choice,minlength=N).tolist(),
                fixed_option=FIXED,prior_option=prior,branches=[describe(o) for o in range(N)],
                selected=describe(choice))

def main():
    import os
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    start=time.monotonic()
    x,y,ids,hashes,executed=dataset()
    train_mask=~np.isin(ids[:,1],VALID)
    print('collected',x.shape,y.shape,'train',int(train_mask.sum()),flush=True)
    dev,diag=train(x[train_mask],y[train_mask],6142)
    val=evaluate(dev,x[~train_mask],y[~train_mask])
    print('validation',val,flush=True)
    final,training=train(x,y,6137)
    path=RUN/'model.npz'
    if path.exists():raise FileExistsError(path)
    np.savez(path,**final)
    report=dict(source_files=hashes,source_manifest=read(OUT/'manifest.json'),
                prefixes=len(x),branches=len(x)*2*N,executed=executed,ensemble=ENSEMBLE,
                output_fields=list(OUTPUTS),output_scales=SCALE.tolist(),
                updates=UPDATES,dev_seed=6142,fit_seed=6137,validation_starts=list(VALID),
                dev=diag,validation=val,refit=training,refit_in_sample=evaluate(final,x,y),
                total_seconds=time.monotonic()-start,model_sha256=digest(path))
    save(RUN/'fit.json',report)
    print(training,report['refit_in_sample'],flush=True)
if __name__=='__main__':main()
