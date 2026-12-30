"""Collect transport continuations from frozen Stage 5 trials only."""
import numpy as np
import json,time
from stage4.common import ROOT,digest,save,read
from stage6.fast_sim import Libero
from stage6b.paths import near,place,PATHS

FOLDER=ROOT/'runs/stage6b/transit'
def gather():
    for split in ('final','stress'):
        p=ROOT/'runs/stage5/confirm'/split
        for r in map(json.loads,(p/'rollouts.jsonl').read_text().splitlines()):
            if r['arm']=='servo':yield r,p/r['trace']

def one(env,r,path):
    fname=FOLDER/((('s_' if r['stress'] else 'n_')+path.stem)+'.json')
    if fname.exists():return
    if digest(path)!=r['trace_sha256']:raise ValueError(path)
    rec=dict(source=r['trace_sha256'],task=r['task'],init=r['init'],seed=r['seed'],stress=r['stress'])
    with np.load(path) as d:
        h=d['state'];u=d['requested'];a=d['action'];raw=d['raw_plans'];queries=d['query_steps']
        start=next((k for k,t in enumerate(queries) if near(h[:t+1],u[:t])),None)
        if start is None:
            save(fname,dict(**rec,branches=[]))
            return
        t=int(queries[start])
        rec.update(t=t,history=h[t-5:t+1].tolist(),plan=raw[start].tolist())
    first=env.reset(r['init'],r['task'])
    obs,_,done,info=env.chunk(a[:t])[0]
    if done or not np.array_equal(np.array(info['state_history'],np.float32),h[1:t+1]):raise ValueError(path)
    env.save()
    branches=[]
    for opt in range(len(PATHS)):
        env.restore()
        history=list(h[:t+1])
        states=[]
        def record(success):
            out=env.labels();lab=dict(t=len(history)-1-t,xyz=out['xyz'],contact=out['contact'],
                          grasp=out['grasp'],success=bool(success),state=history[-1].tolist())
            states.append(lab)
        def issue(act):
            n=len(history)-1-t
            seq=act[:50-n]
            # Align a measurement at step 18 without altering any command.
            if n<18<n+len(seq):
                if issue(seq[:18-n]):return True
                return issue(seq[18-n:])
            obs,reward,done,detail=env.chunk(seq)[0]
            history.extend(np.array(detail['state_history'],np.float32))
            record(detail['is_success'])
            return done or len(history)-1-t>=50
        if opt==0:
            issue(a[t:t+50])
            if not np.array_equal(np.array(history),h[:len(history)]):raise ValueError('replay drift')
        else:place(opt,history,issue)
        # Let SmolVLA resume during evaluation; here success reflects the option alone.
        if not states:raise ValueError('missing branch')
        early=next((s for s in states if s['t']>=18),states[-1])
        branches.append(dict(option=opt,early=early,end=states[-1]))
    save(fname,dict(**rec,branches=branches))
    print(fname.name, t, [int(b['end']['success']) for b in branches],flush=True)

def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    files=['stage6b/paths.py','stage6b/sample.py','stage6/fast_sim.py','stage6/fast_sim_worker.py']
    meta={f:digest(ROOT/f) for f in files}
    lock=FOLDER/'manifest.json'
    if lock.exists() and read(lock)!=meta:raise ValueError('different training inputs')
    save(lock,meta)
    with Libero(training=True,headless=True) as env:
        for r,path in sorted(gather(),key=lambda x:(x[0]['task'],x[0]['init'],x[0]['seed'])):
            one(env,r,path)
if __name__=='__main__':main()
