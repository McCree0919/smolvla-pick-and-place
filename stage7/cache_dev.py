"""Optional low-memory scheduler. Replay the exact policy queries on development rows.

Record mode stops before the first fork. Replay mode launches no VLA, checks
every instruction, camera, robot state, and noise token before returning the
stored float32 plan. The original collect.one executes all simulator branches.
"""
import argparse,io,json
import numpy as np
from stage4.common import ROOT,read,digest
from stage5.target import Target
from stage6c.draw import encoded,sha
from stage7.env import Env,offline
from stage7.trial import stamp
from stage7.archive import _install
from stage7.scenes import BASE
from stage7 import collect as c

CACHE=BASE/'plans'
KNOWN=((0,0),(1,1),(2,2),(3,3),(4,4))
class EndPrefix(Exception):pass
class Prefix:
    def __init__(self,env):self.env=env
    def __getattr__(self,key):return getattr(self.env,key)
    def save(self):raise EndPrefix()

def identify(obs,token):
    return dict(language=obs['task'],observation=stamp(obs),token=int(token))

class Recording:
    def __init__(self,policy):
        self.policy=policy
        self.rows=[]
    def query(self,obs,token):
        result=self.policy.query(obs,token)
        if result.dtype!=np.float32 or not np.isfinite(result).all():raise ValueError('invalid model output')
        self.rows.append(dict(**identify(obs,token),plan=result.tolist()))
        return result

class Replay:
    def __init__(self,rows):
        self.rows=iter(rows)
    def query(self,obs,token):
        rec=next(self.rows)
        if identify(obs,token)!={k:v for k,v in rec.items() if k!='plan'}:
            raise ValueError('observation or policy time changed')
        value=np.array(rec['plan'],np.float32)
        if not np.isfinite(value).all() or value.shape!=(50,7):raise ValueError('plan corrupted')
        return value
    def done(self):
        if next(self.rows,None) is not None:raise ValueError('not all decisions consumed')

def verify():
    for name,h in read(c.DEST/'inputs.json').items():
        if digest(ROOT/name)!=h:raise ValueError('different source '+name)
    files={path:digest(ROOT/path) for path in ('stage7/cache_dev.py','stage7/collect.py',
            'runs/stage7/branches/inputs.json','stage7/trial.py','stage7/archive.py')}
    _install(CACHE/'schedule.json',encoded(files))

def jobs(check):
    for t in range(10):
        for i in range(40):
            name=f't{t}_i{i}.json'
            saved=c.DEST/name
            if check:
                if (t,i) not in KNOWN:continue
                if not saved.exists():raise ValueError('no reference for parity check')
            elif saved.exists():continue
            yield t,i,CACHE/name,saved

def row(path):
    doc=read(path)
    if doc['sha256']!=sha(encoded(doc['rows'])):raise ValueError('plan digest')
    return doc['rows']

def run(mode,check):
    from unittest.mock import patch
    verify()
    work=list(jobs(check))
    dest=CACHE/('parity' if check else 'record-state')
    dest.mkdir(exist_ok=True)
    target=Target()
    if mode=='record':
        selected=[j for j in (work if check else list(jobs(True))+work) if not j[2].exists()]
        if not selected:return
        net=c.build(42)
        with Env('dev','dev',True) as env:
            for task,i,path,old in selected:
                policy=Recording(net)
                with patch.object(c,'DEST',dest):
                    try:
                        c.one(Prefix(env),policy,target,task,i,42)
                    except EndPrefix:pass
                if not policy.rows:raise ValueError('missing prefix')
                _install(path,encoded(dict(rows=policy.rows,sha256=sha(encoded(policy.rows)))))
                print('saved decisions',task,i,len(policy.rows),flush=True)
        return
    if not check:
        if not (CACHE/'parity.json').exists():raise ValueError('run matched parity first')
        proof=read(CACHE/'parity.json')
        if proof['schedule']!=digest(CACHE/'schedule.json') or len(proof['cases'])!=len(KNOWN):raise ValueError('integrity')
        for name,h in proof['cases'].items():
            if digest(c.DEST/name)!=h or digest(CACHE/'parity'/name)!=h:raise ValueError('parity')
    hashes={}
    with Env('dev','dev',True) as env:
        for task,i,path,old in work:
            model=Replay(row(path))
            with patch.object(c,'DEST',dest if check else c.DEST):
                if check and (dest/path.name).exists():
                    if digest(dest/path.name)!=digest(old):raise ValueError('failed parity')
                else:
                    c.one(env,model,target,task,i,42)
                    model.done()
            if check:
                if digest(dest/path.name)!=digest(old):raise ValueError('branch or metadata changed')
                hashes[path.name]=digest(old)
    if check:
        _install(CACHE/'parity.json',encoded(dict(schedule=digest(CACHE/'schedule.json'),cases=hashes)))
        print('byte-identical branch records',len(hashes),flush=True)
    else:
        _install(CACHE/'replayed.json',encoded({f.name:digest(f) for f in CACHE.glob('t*_i*.json')}))
        print('development replay complete',flush=True)

if __name__=='__main__':
    offline()
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['record','replay'])
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    run(a.mode,a.check)
