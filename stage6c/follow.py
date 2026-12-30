"""Longer-horizon counterfactual targets for grasp choices, development only.

Every row starts with the exact old (stage 4 or 5) pre-contact trajectory.
Re-run each unique option under each actuator mode. After the short lift probe
follow an identical move-to-center policy, then a descent. This additional
measurement is never executed as part of the evaluation action budget.
"""
import time, sys
from pathlib import Path
import numpy as np
from stage4.common import ROOT,save,read,digest
from stage5.control import gap,repeat
from stage6.collect import sources,rollout,OUT,Libero,N
from stage6b.paths import CENTER
from stage6.offline import guard
DEST=ROOT/'runs/stage6c/probe'
FIT=ROOT/'stage6/evidence/fit.json'
OLD=read(FIT)['source_files']

def transfer(env,s):
    history=[s];terminal=False;success=False
    def step(xyz,n):
        nonlocal terminal,success
        if terminal:return
        obs,_,terminal,info=env.chunk(repeat(xyz,1,n))[0]
        history.extend(np.asarray(info['state_history'],np.float32))
        success=bool(info['is_success'])
    def sample():
        lab=env.labels()
        return dict(t=len(history)-1,state=history[-1].tolist(),
                    position=lab['xyz'],contact=lab['contact'],grasp=lab['grasp'],
                    success=success,delta=lab['delta'])
    start=sample()
    # Move above the rim first, then carry the object under lateral load.
    for j in range(5):
        z=history[-1][2]
        step([0,0,np.clip((.321-z)/.072,-.42,.72)],3)
    high=sample()
    for j in range(15):
        q=history[-1][:3]
        if np.linalg.norm(q[:2]-CENTER)<.010:break
        step(np.clip((np.r_[CENTER,.321]-q)/.068,-.81,.81),3)
    transit=sample()
    for j in range(8):
        q=history[-1][:3]
        if q[2]<.185:break
        step(np.clip((np.r_[CENTER,.173]-q)/.070,-.61,.61),3)
    return dict(start=start,high=high,transit=transit,end=sample())

def one(env,key,src):
    task,init,seed=key
    name=f't{task}_i{init}_s{seed}.json'
    path=DEST/name
    if path.exists():
        if read(path)['history']!=OLD[name]:raise ValueError('wrong historical prefix')
        return
    old=OUT/name
    if digest(old)!=OLD[name]:raise ValueError(name)
    sample=read(old)
    folder,r=src
    recorded=folder/r['trace']
    if digest(recorded)!=sample['source']:raise ValueError('trace changed')
    with np.load(recorded,allow_pickle=False) as data:
        t=sample['t'];a=data['action'][:t];h=data['state'][:t+1]
    first=env.reset(init,task)
    _,_,done,info=env.chunk(a)[0]
    observed=np.array([first['state'],*info['state_history']],np.float32)
    if done or not np.array_equal(observed,h) or not np.array_equal(h[-4:],np.array(sample['context'],np.float32)):
        raise ValueError('drift before grasp')
    env.save()
    branches=[]
    for b in sample['branches']:
        opt,stress=b['option'],b['stress']
        if 'identical_to' in b:
            assert opt==1 and b['identical_to']==0 and branches[-1]['stress']==stress
            result=dict(branches[-1],option=1,identical_to=0)
        else:
            actual,_=rollout(env,h,np.array(sample['target'],np.float32),opt,stress)
            if actual!=b:raise ValueError(f'grasp drift {key} {opt} {stress}')
            s=np.array(actual['phases']['probe1']['state'],np.float32)
            branch=transfer(env,s)
            result=dict(option=opt,stress=stress,**branch)
        branches.append(result)
    assert len(branches)==2*N
    save(path,dict(key=key,history=OLD[name],branches=branches))
    print(name,' '.join(str(int(b['end']['success'])) for b in branches),flush=True)

def main():
    sys.addaudithook(guard)
    data=sources()
    if len(data)!=len(OLD) or len(data)!=280:raise ValueError('historical batch changed')
    DEST.mkdir(parents=True,exist_ok=True)
    records={n:digest(ROOT/n) for n in ('stage6c/follow.py','stage6/collect.py','stage6b/paths.py',
             'stage6/fast_sim.py','stage6/fast_sim_worker.py','stage6/evidence/fit.json')}
    f=DEST/'manifest.json'
    if f.exists() and read(f)!=records:raise ValueError('source changed')
    if not f.exists():save(f,records)
    with Libero(training=True,headless=True) as env:
        for k,v in sorted(data.items()):
            one(env,k,v)
    print('done',len(data))
if __name__=='__main__':main()
