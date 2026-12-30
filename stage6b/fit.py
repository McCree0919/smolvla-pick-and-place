"""Train and validate object transport dynamics. Earlier studies only."""
import os,time
import numpy as np
from stage4.common import digest,read,save,ROOT
from stage6b.dynamics import encode,forward,rank,SCALE,ORIGIN,N,RUN,utility
from stage6b.sample import gather,FOLDER
from stage6.evaluate import load_log
VALID=(27,32,15)
K=8
STEPS=1000

def label(p):
    s=p['state']
    return np.r_[np.asarray(p['xyz'])-ORIGIN,(s[6]-s[7])*.5,float(p['contact']),float(p['success'])]

def dataset():
    paths=list(FOLDER.glob('?_t*.json'))
    hashes={};xx=[];yy=[];index=[]
    prior={r['trace_sha256'] for r,_ in gather()}
    records=[r for split in ('final','stress') for r in load_log(split,True).values()]
    assert len(records)==400 and len(prior)==240
    prior.update(r['trace_sha256'] for r in records if not r['success'] or r['init']==10)
    reserved=read(ROOT/'stage6b/protocol.json')['starts']
    for p in sorted(paths):
        d=read(p);hs=d['source']
        if d['init'] in reserved or hs not in prior:raise ValueError(p)
        prior.remove(hs);hashes[p.name]=digest(p)
        if not d['branches']:continue
        xx.append(encode(d['task'],d['history'],d['plan']))
        assert [b['option'] for b in d['branches']]==list(range(N))
        yy.append(np.array([np.r_[label(b['early']),label(b['end'])] for b in d['branches']],np.float32)/SCALE)
        index.append(d['init'])
    if prior:raise ValueError('incomplete sample')
    return np.stack(xx),np.stack(yy),np.array(index),hashes

def fit(x,y,seed):
    import torch
    if torch.cuda.device_count()!=1 or '5080' not in torch.cuda.get_device_name():raise RuntimeError('local GPU required')
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    inputs=torch.tensor(x,device='cuda');labels=torch.tensor(y,device='cuda')
    group=torch.randint(len(x),(K,len(x)),device='cuda')
    inputs=inputs[group].flatten(1,2);labels=labels[group].flatten(1,2)
    params={}
    dims=(x.shape[-1],64,64,48,y.shape[-1])
    for i,(a,b) in enumerate(zip(dims,dims[1:])):
        params['w'+str(i)]=torch.nn.Parameter(torch.randn((K,a,b),device='cuda')*(1.5/a)**.5)
        params['b'+str(i)]=torch.nn.Parameter(torch.zeros((K,1,b),device='cuda'))
    optim=torch.optim.AdamW(params.values(),lr=.003,weight_decay=.02,fused=True)
    weights=torch.tensor([.6,.6,.6,.3,.25,.4,1.,1.,1.,.3,.3,1.6],device='cuda')
    loss_log=[]
    def network(v):
        for j in range(4):
            v=torch.baddbmm(params['b'+str(j)],v,params['w'+str(j)])
            if j<3:v=torch.nn.functional.silu(v)
        return v
    for it in range(STEPS):
        if it in (620,875):optim.param_groups[0]['lr']*=.32
        optim.zero_grad(set_to_none=True)
        v=network(inputs)
        loss=(torch.nn.functional.smooth_l1_loss(v,labels,beta=.4,reduction='none')*weights).mean()
        loss.backward()
        optim.step()
        if it in (0,99,499,STEPS-1):loss_log.append([it+1,float(loss.detach().item())])
    arrays={n:p.detach().cpu().numpy() for n,p in params.items()}
    arrays['prior']=y.mean(0)
    with torch.no_grad():
        err=np.max(np.abs(network(inputs[:,:N]).cpu().numpy()-forward(arrays,inputs[:,:N].cpu().numpy())))
        if not np.isfinite(err) or err>2e-5:raise ValueError('inference export')
    return arrays,dict(device=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in params.values()),
                       updates=STEPS,loss=loss_log,max_export_error=float(err),seed=seed)

def report(model,x,y):
    forecasts=np.stack([forward(model,z) for z in x])
    pred=forecasts.mean(1);pri=model['prior']
    def metrics(p):
        err=(p-y)*SCALE
        return dict(early_mm=float(1000*np.linalg.norm(err[...,:3],axis=-1).mean()),
                    end_mm=float(1000*np.linalg.norm(err[...,6:9],axis=-1).mean()),
                    success_mse=float(np.square(p[...,11].clip(0,1)-y[...,11]).mean()))
    selected=[rank(v)[0] for v in forecasts]
    return dict(n=len(x),forecast=metrics(pred),no_context=metrics(pri[None]),wrong_option=metrics(np.roll(pred,1,axis=1)),
                no_action=metrics(pred.mean(1,keepdims=True)),option_counts=np.bincount(selected,minlength=N).tolist(),
                selected_completed=int(y[np.arange(len(y)),selected,-1].sum()),prior_option=rank(pri[None])[0],
                completed=y[:,:,-1].sum(0).astype(int).tolist())

def main():
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    x,y,ids,hashes=dataset()
    keep=~np.isin(ids,VALID)
    print('training',x.shape,keep.sum(),flush=True)
    dev,d=fit(x[keep],y[keep],72)
    validation=report(dev,x[~keep],y[~keep])
    print('validation',validation,flush=True)
    model,full=fit(x,y,73)
    path=RUN/'model.npz'
    if path.exists():raise FileExistsError(path)
    np.savez(path,**model)
    result=dict(dev=d,validation=validation,refit=full,training=report(model,x,y),
                model_sha256=digest(path),files=hashes,validation_starts=list(VALID),
                source_manifest={**read(FOLDER/'manifest.json'),**read(FOLDER/'extra.json')})
    save(RUN/'fit.json',result);print(result['training'],full)
if __name__=='__main__':main()
