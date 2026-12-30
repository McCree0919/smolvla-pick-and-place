"""Verify every action, boundary, score, frozen reference and donor reuse.

No module in this audit selects weights or alters any policy decision. Formal
results are emitted only after all prespecified grid points pass. No test-arm
outcomes are printed while incomplete.
"""
import itertools
import argparse
from collections import Counter
import cv2
import numpy as np
from stage4.common import ROOT,read,digest
from stage5.target import Target
from stage6c.draw import sha,encoded
from stage7.archive import paths,unpack,_install
from stage7.control import ARMS
from stage7.env import offline
from stage7.execute import SPEC,LOCK,PILOT_ARMS,scope,scene
from stage7.scenes import BASE
from stage7.trial import play,stamp,verify
from stage7.world import World
from stage7.score import analyze

def require(cond,msg):
    if not cond:raise ValueError(msg)

def consistent(physical):
    """All byte-identical prefixes of applied controls must reach the same state."""
    for a,b in itertools.combinations(physical.values(),2):
        n=min(len(a['action']),len(b['action']))
        different=np.flatnonzero(np.any(a['action'][:n]!=b['action'][:n],axis=-1))
        t=int(different[0]) if len(different) else n
        for field,end in [('state',t+1),('reward',t),('done',t)]:
            require(np.array_equal(a[field][:end],b[field][:end]),'prefix drift: '+field)
        for time in (set(a['queries'])&set(b['queries'])):
            if time>t:continue
            u=int(np.searchsorted(a['queries'],time))
            v=int(np.searchsorted(b['queries'],time))
            for field in ('rgb','plans'):
                require(np.array_equal(a[field][u],b[field][v]),'query drift: '+field)

def check_case(folder,key,arms,world,targeter,locked,expected,queries):
    p,t,i,s,d=key
    path,trace=paths(folder,t,i,s)
    r=read(path)
    identity=dict(panel=p,task=t,init=i,seed=s,delay=d,lock=locked)
    require(all(type(r[k])==type(v) and r[k]==v for k,v in identity.items()),'wrong case')
    require(set(r['arms'])==set(arms) and digest(trace)==r['trace_sha256'],'trace or arm mismatch')
    actual=unpack(trace)
    require(set(actual)=={k for k,x in r['arms'].items() if x['owner']==k},'owner mismatch')
    consistent(actual)
    steps=0
    for owner,data in actual.items():
        verify(data,key)
        steps+=len(data['action'])
        for j,step in enumerate(data['queries']):
            images=data['rgb'][j];states=data['state'][step]
            token=s+t*1000000+i*10000+int(step)
            tag=(p if p in ('object','platform') else 'native',t,s,token,
                 sha(images.tobytes()+states.tobytes()))
            value=sha(data['plans'][j].tobytes())
            if queries.setdefault(tag,value)!=value:raise ValueError('policy disagreement')
    rows=[]
    for name in arms:
        record=r['arms'][name]
        owner=record['owner']
        require(owner in actual and arms.index(owner)<=arms.index(name),'indirect or forward reuse')
        reproduced,_=play(name,key,world,targeter,donor=actual[owner])
        require(encoded(dict(reproduced,owner=owner))==encoded(record),'changed decision or result')
        require(r['initial_hash']==record['initial_hash'] and expected in (None,record['initial_hash']),'reset identity')
        rows.append(dict(panel=p,task=t,init=i,seed=s,arm=name,success=record['success']))
    return rows,len(actual),steps,digest(path)

def check_all(dest,pilot):
    cv2.setNumThreads(1)
    grid=scope(pilot)
    if pilot:
        arms=PILOT_ARMS
        locked=digest(dest/'setup.json')
        setup=read(dest/'setup.json')
        for file,h in setup['files'].items():require(digest(ROOT/file)==h,'changed pilot input '+file)
        require(setup['arms']==list(arms),'changed pilot groups')
        seeds=[42]
        expected={}
    else:
        from stage7.freeze import verify_lock
        verify_lock()
        locked=digest(LOCK)
        arms=ARMS
        require(read(dest/'setup.json')==dict(arms=list(arms),lock=locked),'invalid lock')
        seeds=[42,137]
        expected={(r['panel'],r['task'],r['init']):r['initial_hash'] for r in read(BASE/'initial.json')['samples']}
    manifest={}
    for panel,idx in grid.items():
        folder=dest if pilot else dest/panel
        selection=list(itertools.chain(*grid.values())) if pilot else idx
        all_keys=[paths(folder,t,i,s) for t,i,s in itertools.product(range(10),selection,seeds)]
        for j,(kind,ext) in enumerate((('cases','json'),('traces','npz'))):
            wanted={pair[j] for pair in all_keys}
            require(wanted==set((folder/kind).glob('*.'+ext)),'grid or orphan mismatch: '+panel+' '+kind)
    rows=[];physical=steps=0
    queries={}
    model=World();target=Target()
    for panel,idx in grid.items():
        folder=dest if pilot else dest/panel
        for t,i,s in itertools.product(range(10),idx,seeds):
            key=scene(panel,t,i,s,pilot)
            ref=None if pilot else expected[panel,t,i]
            paired,count,length,stamp=check_case(folder,key,arms,model,target,locked,ref,queries)
            rows.extend(paired);physical+=count;steps+=length
            manifest[f'{panel}/{t}/{i}/{s}']=stamp
        print('audited',panel,len(manifest),'matched cases so far',flush=True)
    proof=dict(ok=True,lock=locked,cases=len(manifest),scored=len(rows),physical=physical,steps=steps,
               reuse=len(rows)-physical,unique_queries=len(queries),case_sha256=manifest)
    return proof,rows

def audit_pilot(dest):
    proof,rows=check_all(dest,True)
    settings=scope(True)
    results={}
    for group in ('all',*settings):
        results[group]={}
        for a in PILOT_ARMS:
            subset=[r for r in rows if r['arm']==a and (group=='all' or group==r['panel'])]
            results[group][a]=dict(success=sum(x['success'] for x in subset),n=len(subset))
    _install(dest/'audit.json',encoded(proof))
    _install(dest/'results.json',encoded(results))
    print('development pilot only',results,flush=True)
    return results

def final():
    dest=BASE/'confirm'
    proof,rows=check_all(dest,False)
    result=analyze(rows,ARMS,read(SPEC))
    require(proof['scored']==result['n_scored'] and proof['cases']==3520,'incomplete evidence')
    _install(dest/'audit.json',encoded(proof))
    _install(dest/'rows.json',encoded(rows))
    _install(dest/'results.json',encoded(result))
    print('statistical gates after audit',result['gates'],flush=True)
    return result
if __name__=='__main__':
    offline()
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    if a.pilot:audit_pilot(BASE/'pilot')
    else:final()
