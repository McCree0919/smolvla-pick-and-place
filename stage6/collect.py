"""Generate counterfactual actions exclusively from historical policy prefixes.
No object poses are passed to the controller. Positions and contacts are training targets.
"""
import argparse,json,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from stage4.common import ROOT,digest,read,save
from stage4.control import Delay,gap
from stage5.control import repeat
from stage5.target import Target
from stage6.options import align,N
from stage6.fast_sim import Libero

OUT=ROOT/'runs/stage6/training'
OLD=['stage5/confirm/final','stage4/final','stage4/holdout/final','stage4/stress','stage4/holdout/stress']

def sources():
    reserved=set(read(ROOT/'stage6/protocol.json')['starts'])
    rows={}
    for label in OLD:
        folder=ROOT/'runs'/label
        for row in map(json.loads,(folder/'rollouts.jsonl').read_text().splitlines()):
            if row['arm']!=('servo' if label.startswith('stage5') else 'heuristic'):continue
            key=(row['task'],row['init'],row['seed'])
            if key[1] in reserved or key in rows:raise ValueError(key)
            rows[key]=(folder,row)
    return rows

def rollout(env,h0,target,opt,stress):
    obs=env.restore()
    if not np.array_equal(obs['state'],h0[-1]):raise ValueError('bad restore')
    states=list(h0)
    t=len(h0)-1
    delay=Delay(stress)
    events=[]; phases={}; issued=[]
    def now():return len(states)-1
    def inspect(name):
        lab=env.labels()
        phases[name]=dict(t=now()-t,state=states[-1].tolist(),lift=lab['lift'],delta=lab['delta'],grasp=lab['grasp'],contact=lab['contact'])
    def issue(a):
        a=delay.apply(a[:50-(now()-t)],now())
        issued.extend(a)
        _,rew,done,info=env.chunk(a)[0]
        if done: raise ValueError('terminal during approach')
        states.extend(np.array(info['state_history'],np.float32))
        return now()-t>=50
    align(opt,target,states,issue,events,now,inspect)
    inspect('end')
    # Fixed 10-step hold/lift probe measures retained object motion for training only.
    # Relieve right censoring at the 50-step option boundary in late closures.
    for sample in range(2):
        a=delay.apply(repeat([0,0,.38],1,5),now())
        obs,_,done,info=env.chunk(a)[0]
        states.extend(np.array(info['state_history'],np.float32))
        if done:raise ValueError('terminal during probe')
        inspect('probe'+str(sample))
    return dict(option=opt,stress=stress,events=events,phases=phases),np.asarray(states[:t+len(issued)+1])

def one(env,key,src,model):
    task,init,seed=key
    folder,r=src
    dest=OUT/f"t{task}_i{init}_s{seed}.json"
    if dest.exists():return
    file=folder/r['trace']
    if digest(file)!=r['trace_sha256']:raise ValueError(file)
    with np.load(file) as data:
        if r['arm']=='servo':t=dict(r['events'])['align']
        else:t=next(int(j) for j,plan in zip(data['query_steps'],data['plans']) if j>=20 and np.any(plan[:20,6]>0))
        act=data['action'][:t];state=data['state'];target=model(data['initial1'],task)
    if np.any(act[:,6]>0):raise ValueError((key,'prefix contains close'))
    first=env.reset(init,task)
    obs,_,done,info=env.chunk(act)[0]
    history=np.array([first['state'],*info['state_history']],np.float32)
    if done or not np.array_equal(history,state[:t+1]):raise ValueError((key,'prefix mismatch'))
    env.save()
    branches=[]
    for stress in (False,True):
        for opt in range(N):
            if opt==1 and 'prelift' in branches[-1]['phases'] and gap(branches[-1]['phases']['prelift']['state'])<=.034:
                branches.append(dict(branches[-1],option=1,identical_to=0))
                continue
            b,s=rollout(env,history,target,opt,stress)
            if not stress and opt==0 and r['arm']=='servo' and not np.array_equal(state[:len(s)],s):
                raise ValueError((key,'option zero drift'))
            branches.append(b)
    save(dest,dict(key=key,source=r['trace_sha256'],t=t,context=history[-4:].tolist(),target=target.tolist(),branches=branches))

def main(workers):
    OUT.mkdir(parents=True,exist_ok=True)
    files=['stage6/'+s+'.py' for s in ('options','collect','fast_sim','fast_sim_worker')]+['runs/stage5/target.npz','stage5/target.py']
    meta={n:digest(ROOT/n) for n in files}
    lock=OUT/'manifest.json'
    if lock.exists() and read(lock)!=meta:raise ValueError('collection code changed')
    save(lock,meta)
    rows=sources()
    print('prefixes',len(rows),'workers',workers,flush=True)
    def worker(tasks):
        with Libero(training=True,headless=True) as env:
            model=Target()
            for task in tasks:
                for key,src in rows.items():
                    if key[0]!=task:continue
                    then=time.perf_counter()
                    one(env,key,src,model)
                    print('ok',key,round(time.perf_counter()-then,2),flush=True)
    with ThreadPoolExecutor(workers) as pool:
        tasks=[2,6,3,0,5,7,8,1,4,9]
        list(pool.map(worker,[tasks[i::workers] for i in range(workers)]))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    main(parser.parse_args().workers)

