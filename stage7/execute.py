"""Run matched cases with a persistent policy and exact, donor-verified replay."""
import argparse,os,json,time,shutil
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from stage4.common import ROOT,digest,read
from stage5.target import Target
from stage6c.draw import sha,encoded
from stage7.policy7 import build
from stage7.env import Env,offline
from stage7.scenes import BASE,disturbance,PANELS
from stage7.archive import paths,store,_install
from stage7.control import ARMS
from stage7.world import World
from stage7.trial import play,verify,Mismatch

SPEC=ROOT/'stage7/protocol.json'
LOCK=ROOT/'stage7/candidate.json'
PILOT={'clean':range(40,46),'delay':range(46,52),'random':range(52,56)}
PILOT_ARMS=('fixed','direct','script','grasp','full')
DRIVER=('control','options','policy7','env','scenes','trial','execute','world','visual','archive','worker7')
def scope(pilot):
    if pilot:return PILOT
    return {k:range(a,b+1) for k,(a,b) in read(SPEC)['confirmation']['rows_inclusive'].items()}

def scene(panel,task,i,seed,pilot):
    if panel not in scope(pilot) or i not in scope(pilot)[panel] or task not in range(10):raise ValueError('out of scope')
    if seed not in ([42] if pilot else [42,137]):raise ValueError('wrong seed')
    master=970710 if pilot else 970721
    return panel,task,i,seed,disturbance(master,task,i,panel)[2]

def compute(folder,key,arms,env,policy,world,targeter,locked,expected):
    panel,task,i,seed,delay=key
    path,trace=paths(folder,task,i,seed)
    header=dict(panel=panel,task=task,init=i,seed=seed,delay=delay,lock=locked)
    if path.exists():
        done=read(path)
        if (not all(done[k]==v for k,v in header.items()) or set(done['arms'])!=set(arms)
            or done['trace_sha256']!=digest(trace)):raise ValueError('invalid resume marker')
        return
    if shutil.disk_usage(folder).free<8*2**30:raise RuntimeError('insufficient disk space, resume from markers')
    physical={};records={}
    for arm in arms:
        for owner,trial in physical.items():
            try:
                rec,_=play(arm,key,world,targeter,donor=trial)
                break
            except Mismatch:continue
        else:
            rec,data=play(arm,key,world,targeter,env=env,policy=policy)
            verify(data,key)
            owner=arm
            physical[arm]=data
        if expected is None:expected=rec['initial_hash']
        if rec['initial_hash']!=expected:raise ValueError('initial observation mismatch')
        records[arm]=dict(rec,owner=owner)
    store(folder,dict(**header,arms=records,initial_hash=expected),physical)

def pilot_setup(dest):
    files=['stage7/'+n+'.py' for n in DRIVER]+['stage7/protocol.json','runs/stage7/model.npz',
           'runs/stage7/fit.json','runs/stage7/dev/manifest.json','runs/stage5/target.npz','stage6c/candidate.json']
    if read(BASE/'fit.json')['model_sha256']!=digest(BASE/'model.npz'):raise ValueError('fit mismatch')
    header=dict(arms=list(PILOT_ARMS),files={f:digest(ROOT/f) for f in files},rows={s:list(r) for s,r in PILOT.items()})
    _install(dest/'setup.json',encoded(header))
    return digest(dest/'setup.json')

def run(pilot,workers,folder=None):
    offline()
    cv2.setNumThreads(1)
    grid=scope(pilot)
    if pilot:
        if LOCK.exists():raise PermissionError('candidate already frozen')
        dest=BASE/(folder or 'pilot')
        if dest.parent!=BASE or not dest.name.startswith('pilot'):raise ValueError('pilot output')
        locked=pilot_setup(dest)
        expected={}
        seeds=[42]
        arms=PILOT_ARMS
    else:
        from stage7.freeze import verify_lock
        verify_lock()
        dest=BASE/'confirm'
        locked=digest(LOCK)
        expected={(r['panel'],r['task'],r['init']):r['initial_hash'] for r in read(BASE/'initial.json')['samples']}
        seeds=[42,137]
        arms=ARMS
        _install(dest/'setup.json',encoded(dict(arms=arms,lock=locked)))
    model=World()
    target=Target()
    for seed in seeds:
        def missing(panel,task,i):
            folder=dest if pilot else dest/panel
            return not paths(folder,task,i,seed)[0].exists()
        if not any(missing(p,t,i) for p in grid for t in range(10) for i in grid[p]):continue
        policy=build(seed,grid)
        for panel,indices in grid.items():
            output=dest if pilot else dest/panel
            output.mkdir(exist_ok=True,parents=True)
            jobs=[t for t in range(10) if any(missing(panel,t,i) for i in indices)]
            if not jobs:continue
            def worker(tasks):
                if not tasks:return
                with Env('dev' if pilot else 'rep1',panel) as env:
                    for task in tasks:
                        for i in indices:
                            ref=None if pilot else expected[panel,task,i]
                            compute(output,scene(panel,task,i,seed,pilot),arms,env,policy,model,target,locked,ref)
                            if i%4==3:print('complete',panel,task,i,seed,flush=True)
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(worker,[jobs[j::workers] for j in range(workers)]))
            policy.plans.clear()
        # Each checkpoint gets a fresh CUDA graph, token table and observation cache.
        del policy
        import torch,gc
        gc.collect()
        torch.cuda.empty_cache()
    if pilot:
        from stage7.audit import audit_pilot
        audit_pilot(dest)
    else:
        from stage7.audit import final
        final()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['pilot','confirm'])
    p.add_argument('--workers',type=int,choices=range(1,6),default=3)
    p.add_argument('--pilot-folder')
    a=p.parse_args()
    run(a.mode=='pilot',a.workers,a.pilot_folder)
