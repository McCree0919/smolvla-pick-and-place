"""Grouped, bootstrap-ensemble training on development trajectories only."""
import numpy as np
from stage4.common import ROOT,read,save,digest
from stage7.world import PHASES,FIELDS,N,BASE,SCALE,inputs,forward,rank
from stage7.env import offline,gpu
from stage7.scenes import disturbance
from stage7.options import candidates

K=8
UPDATES=880

def label(b):
    items=[]
    for phase in PHASES:
        sample=b[phase]
        xyz=np.array(sample['xyz'])
        tool=np.array(sample['tool'])
        d=xyz-tool[:3]
        support=sample['contact'] or (phase=='end' and sample['terminal'])
        if phase in ('lift','carry'):support=bool(support and sample['d'][2]>.04)
        # A detached object's exact position is not a gripper-frame regression target.
        items.append(np.r_[np.clip(d/SCALE[:3],-2.,2.),float(support),float(sample['grasp']),
                         .5*(tool[6]-tool[7])/SCALE[5],np.clip(sample['d'][2]/SCALE[6],-.5,1.5)])
    return np.asarray(items,np.float32)

def dataset():
    dest=BASE/'branches'
    sources=read(dest/'inputs.json')
    for rel,sha in sources.items():
        if digest(ROOT/rel)!=sha:raise ValueError('changed collector: '+rel)
    spec=read(ROOT/'stage7/protocol.json')['development']
    if spec['fit']!=[0,31] or spec['validation']!=[32,39] or spec['master_seed']!=970710:raise ValueError('wrong split')
    x=[];y=[];ids=[];files={};skips=[];physical=0
    for task in range(10):
        for i in range(40):
            file=dest/f't{task}_i{i}.json'
            r=read(file)
            if [r['task'],r['init'],r['seed']]!=[task,i,42]:raise ValueError(file)
            files[file.name]=digest(file)
            if 'skip' in r:
                if r['skip']!='no unused close' or 'branches' in r:raise ValueError(file)
                skips.append([task,i]);continue
            if r['delay']!=disturbance(970710,task,i,'dev')[2] or len(r['branches'])!=N:raise ValueError(file)
            menu=candidates(np.array(r['target'],np.float32),np.array(r['visual'],np.float32))
            if len(set(a.tobytes() for a in menu))!=r['physical']:raise ValueError('bad physical branch count')
            physical+=r['physical']
            x.append(inputs(r['target'],r['visual'],r['context']))
            y.append(np.stack([label(b) for b in r['branches']]))
            ids.append([task,i])
    if len(x)<360 or not np.isfinite(y).all():raise ValueError('insufficient live development prefixes')
    return np.stack(x),np.stack(y),np.array(ids),dict(files=files,collector=sources,skips=skips,physical=physical)

def train(x,y,seed):
    import torch
    device=gpu()
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    tx=torch.tensor(x,device='cuda')
    ty=torch.tensor(y,device='cuda')
    idx=torch.randint(len(tx),(K,len(tx)),device='cuda')
    xx=tx[idx].flatten(1,2)
    yy=ty[idx].flatten(1,2)
    dims=[x.shape[-1],64,80,48,len(PHASES)*len(FIELDS)]
    params={}
    for j,(a,b) in enumerate(zip(dims,dims[1:])):
        params[f'w{j}']=torch.nn.Parameter(torch.randn(K,a,b,device='cuda')*(1.65/a)**.5)
        params[f'b{j}']=torch.nn.Parameter(torch.zeros(K,1,b,device='cuda'))
    opt=torch.optim.AdamW(params.values(),lr=.003,weight_decay=.015,fused=True)
    def model(v):
        for j in range(4):
            v=torch.baddbmm(params[f'b{j}'],v,params[f'w{j}'])
            if j<3:v=torch.nn.functional.silu(v)
        return v
    weights=torch.tensor([1.1,1.1,.65,1.8,.75,.44,1.3],device='cuda').expand_as(yy).clone()
    weights[...,:3]*=yy[...,3:4]
    weights[...,3]*=1+1.7*(1-yy[...,3])
    losses=[]
    for i in range(UPDATES):
        if i in (590,790):opt.param_groups[0]['lr']*=.32
        opt.zero_grad(set_to_none=True)
        pred=model(xx).reshape_as(yy)
        loss=((pred-yy).square()*weights).mean()
        loss.backward()
        opt.step()
        if i in (0,99,399,UPDATES-1):losses.append([i+1,loss.item()])
    arrays={n:p.detach().cpu().numpy() for n,p in params.items()}
    arrays['prior']=y.mean(0)
    with torch.no_grad():
        v=model(tx[0].expand(K,-1,-1)).cpu().numpy().reshape(K,N,4,7)
    err=float(np.max(abs(v-forward(arrays,x[0]))))
    if not np.isfinite(err) or err>3e-5:raise ValueError('numpy export drift')
    return arrays,dict(device=device,parameters=sum(p.numel() for p in params.values()),loss=losses,seed=seed,
                       peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,export_error=err)

def assess(weights,x,y):
    p=np.stack([forward(weights,a) for a in x])
    avg=p.mean(1)
    def error(a):
        distance=np.linalg.norm((a-y)[:,:,2,:3]*SCALE[:3],axis=-1)
        held=y[:,:,2,3].astype(bool)
        mse=((np.clip(a[:,:,2,3],0,1)-y[:,:,2,3])**2).mean()
        return dict(attached_mm=float(1000*distance[held].mean()),carry_mse=float(mse))
    def performance(chosen):
        targets=y[np.arange(len(y)),chosen]
        return dict(contacts=int(targets[:,2,3].sum()),end_support=int(targets[:,3,3].sum()),
                    xy_mm=float(1000*np.linalg.norm(targets[:,2,:2]*SCALE[:2],axis=1)[targets[:,2,3]>0].mean()))
    prior=rank(weights['prior'][None])[0]
    picks=np.asarray([rank(z)[0] for z in p])
    return dict(prefixes=len(y),outcomes=len(y)*N,model=error(avg),
        prior=error(np.broadcast_to(weights['prior'],y.shape)),scrambled=error(np.roll(avg,3,axis=1)),
        no_action=error(np.broadcast_to(avg.mean(1,keepdims=True),y.shape)),option_counts=np.bincount(picks,minlength=N).tolist(),
        options=[performance(j) for j in range(N)],selected=performance(picks),prior_index=prior)

def main():
    offline()
    out=BASE/'model.npz'
    if out.exists() or (BASE/'fit.json').exists() or (ROOT/'stage7/candidate.json').exists():raise FileExistsError(out)
    x,y,ids,meta=dataset()
    mask=ids[:,1]<32
    print('development grid',x.shape,y.shape,'validation',int((~mask).sum()),flush=True)
    w,record=train(x[mask],y[mask],71242)
    report=assess(w,x[~mask],y[~mask])
    print('held out development',report,flush=True)
    # Keep the validation rows out of the final weights, even after model selection.
    tmp=BASE/'model.pending.npz'
    np.savez(tmp,**w)
    meta.update(fit=record,validation=report,train_rows=ids[mask].tolist(),validation_rows=ids[~mask].tolist(),
          sources={n:digest(ROOT/n) for n in ('stage7/fit.py','stage7/world.py','stage7/protocol.json')},
          ensemble=K,updates=UPDATES,phases=PHASES,fields=FIELDS,scale=SCALE.tolist(),model_sha256=digest(tmp))
    save(BASE/'fit.pending.json',meta)
    tmp.rename(out)
    (BASE/'fit.pending.json').rename(BASE/'fit.json')
    print('saved',record,flush=True)
if __name__=='__main__':main()
