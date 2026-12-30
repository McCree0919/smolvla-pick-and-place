"""Matched fit using only the frozen Stage 4 and 5 trajectory prefixes."""
import os,sys
import numpy as np
from stage4.common import ROOT, save, digest, read
from stage6.fit import train, VALID, ENSEMBLE, UPDATES
from stage6.world import N,features,forward,FIXED
from stage6c.follow import OLD, OUT, DEST
from stage6c.dynamics import RUN, ABOVE, INSIDE, SCALE, OUTPUTS, plan, value

def labels(b):
    h,t,e=b['high'],b['transit'],b['end']
    def gap(p):return .5*(p['state'][6]-p['state'][7])
    def held(p):return bool(p['contact'] and p['delta'][2]>.030)
    v=np.r_[h['delta'], np.array(t['position'][:2])-t['state'][:2],
            np.array(t['position'])-ABOVE,gap(t),float(t['grasp']),
            np.array(e['position'])-INSIDE,gap(e),float(e['success'] or held(e)),float(held(t))]
    return (v/SCALE).astype(np.float32)

def dataset():
    x=[];y=[];ids=[];hashes={};executed=0
    sources=read(DEST/'manifest.json')
    for n,h in sources.items():
        if digest(ROOT/n)!=h:raise ValueError(n)
    for name,sha in sorted(OLD.items()):
        if digest(OUT/name)!=sha:raise ValueError(name)
        old=read(OUT/name);r=read(DEST/name)
        if r['history']!=sha or old['key']!=r['key']:raise ValueError('source mismatch')
        hashes[name]=digest(DEST/name)
        targets=np.full((N,2,len(OUTPUTS)),np.nan,np.float32)
        for b in r['branches']:
            pos=targets[b['option'],int(b['stress'])]
            if np.isfinite(pos).any():raise ValueError('duplicate outcome')
            pos[:]=labels(b)
            executed+=int('identical_to' not in b)
        if not np.isfinite(targets).all():raise ValueError('invalid forecast labels')
        ids.append(old['key']);y.append(targets)
        x.append(features(old['key'][0],old['target'],old['context']))
    if len(ids)!=280 or executed!=2816:raise ValueError('incomplete training grid')
    return np.stack(x),np.stack(y),np.asarray(ids),hashes,executed,sources

def report(model,x,y):
    full=np.stack([forward(model,a) for a in x])
    pred=full.mean(1)
    def metrics(a):
        error=(a-y)*SCALE
        def mm(i):return float(1000*np.linalg.norm(error[...,i:i+3],axis=-1).mean())
        return dict(transport_mm=mm(5),descent_mm=mm(10),
                    retention_mse=float(((a[...,15].clip(0,1)-y[...,15])**2).mean()))
    def chosen(z):
        u=y[np.arange(len(y)),z]
        return dict(retained=int(u[...,15].sum()),supported=int(u[...,14].sum()),
                    mean_utility=float(value(u).mean()),attempts=int(2*len(u)))
    idx=np.array([plan(v)[0] for v in full])
    prior=plan(model['prior'][None])[0]
    return dict(prefixes=len(x),outcomes=len(x)*N*2,model=metrics(pred),no_context=metrics(model['prior'][None]),
                shuffled_options=metrics(np.roll(pred,2,axis=1)),action_average=metrics(pred.mean(1,keepdims=True)),
                prior_option=prior,fixed_option=FIXED,option_counts=np.bincount(idx,minlength=N).tolist(),
                options=[chosen(i) for i in range(N)],selected=chosen(idx))

def main():
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    path=RUN/'model.npz'
    if path.exists() or (ROOT/'stage6c/candidate.json').exists():raise FileExistsError(path)
    x,y,ids,files,executed,sources=dataset()
    split=~np.isin(ids[:,1],VALID)
    if split.sum()!=220:raise ValueError('development split')
    print('training',x.shape,y.shape,flush=True)
    dev,d=train(x[split],y[split],7042)
    val=report(dev,x[~split],y[~split])
    print('validation',val,flush=True)
    final,f=train(x,y,7137)
    refit=report(final,x,y)
    tmp=path.with_name('weights.partial.npz')
    np.savez(tmp,**final)
    temp=RUN/'fit.pending.json'
    save(temp,dict(files=files,source_manifest=sources,prefixes=len(x),outcomes=len(x)*N*2,
          executed=executed,ensemble=ENSEMBLE,updates=UPDATES,output_fields=OUTPUTS,scales=SCALE.tolist(),
          validation_starts=list(VALID),dev=d,refit=f,dev_seed=7042,fit_seed=7137,validation=val,
          refit_in_sample=refit,model_sha256=digest(tmp)))
    tmp.rename(path)
    temp.rename(RUN/'fit.json')
    print('fitted',f,refit)
if __name__=='__main__':main()
