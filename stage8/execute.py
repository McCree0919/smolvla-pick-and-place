"""Strictly sequential A/B with durable markers and separate post-grid audits."""
import argparse, csv, gc, io, itertools, shutil
import cv2, numpy as np
from stage4.common import ROOT, digest, read
from stage5.target import Target
from stage6c.draw import encoded,sha
from stage7.archive import _install,store,paths,unpack
from stage7.audit import consistent,require
from stage7.trial import play as original,verify
from stage7.policy7 import build
from stage7c.world import World
from stage8 import score,trial
from stage8.env import Env,offline
from stage8.preflight import BASE,TASKS,SEEDS,ROWS,PROOF,BANK,validate
from stage8.test_control import main as test_control
HERE=ROOT/'stage8'
LOCK=BASE/'lock.json'
SOURCES=('stage4','stage5','stage6','stage6b','stage6c','stage7','stage7b','stage7c','sim','stage8')
ARMS=('base','height','path')
FOLDERS={1:BASE/'s8a-height-980801',2:BASE/'s8b-approach-980801'}
GRID=list(itertools.product(TASKS,ROWS,SEEDS))

def snap():
    files=[ROOT/k for k in ('policy.py','inference.py','run.ps1','data/stats.json',
                 'runs/stage5/target.npz','runs/stage7c/model.npz','stage7c/lock.json','stage6c/candidate.json')]
    files += [HERE/'protocol.json',PROOF]
    for p in SOURCES:files+=list((ROOT/p).glob('*.py'))
    files+=list(BANK.glob('*.*'))+list((BASE/'custom/object').glob('*.bddl'))
    return {f.relative_to(ROOT).as_posix():digest(f) for f in files}

def freeze():
    if not __debug__ or LOCK.exists() or any(f.exists() for f in FOLDERS.values()):raise RuntimeError('Not a fresh study')
    previous=validate()
    data=read(PROOF)
    samples=data['samples']
    assert data['resets']==2 and data['sha256']==sha(encoded(samples)) and data['bank']==digest(BANK/'manifest.json')
    assert [(x['panel'],x['task'],x['init']) for x in samples]==[('object',t,i) for t in TASKS for i in ROWS]
    hashes={x['initial_hash'] for x in samples}
    assert not hashes.intersection(previous) and len(hashes)==64
    test_control()
    spec=read(HERE/'protocol.json')
    assert list(TASKS)==spec['physical_tasks'] and spec['layouts_per_task']==len(ROWS)
    assert spec['policy_checkpoints']==list(SEEDS) and spec['paired_arm_ids']==list(ARMS)
    assert spec['run_ids']==[x.name for x in FOLDERS.values()]
    _install(LOCK,encoded(dict(files=snap(),protocol=spec,policies=read(ROOT/'stage6c/candidate.json')['policies'])))
    print('Locked both contrasts',digest(LOCK),flush=True)

def checked():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    lock=read(LOCK)
    require(lock['files']==snap(),'Frozen file mismatch')
    require(lock['protocol']==read(HERE/'protocol.json'),'Protocol drift')
    expected={(r['task'],r['init']):r['initial_hash'] for r in read(PROOF)['samples']}
    require(len(expected)==64,'reset list')
    return digest(LOCK),expected

def file_pair(arm,t,i,s):
    return paths(FOLDERS[2 if arm=='path' else 1]/arm,t,i,s)

def tag(t,i,s,arm):return f'{arm}/t{t}_i{i}_s{s}'

def read_one(arm,key,locked,initial):
    _,t,i,s,_=key
    m,f=file_pair(arm,t,i,s)
    doc=read(m)
    require((doc['panel'],doc['task'],doc['init'],doc['seed'],doc['delay'])==key,'marker identity')
    require(doc['lock']==locked and doc['initial_hash']==initial and doc['trace_sha256']==digest(f),'trace identity')
    physical=unpack(f)
    require(set(physical)=={arm} and set(doc['arms'])=={arm},'arm')
    data=physical[arm]
    verify(data,key)
    return doc,data

def run_arm(arm,key,model,target,env,policy,lock,initial,donor):
    _,t,i,s,_=key
    m,f=file_pair(arm,t,i,s)
    if m.exists():return read_one(arm,key,lock,initial)[1]
    reused=False
    if arm=='base':
        rec,data=original('full',key,model,target,env=env,policy=policy)
    else:
        try:
            rec,data=trial.play(arm,key,model,target,donor=donor)
            reused=True
        except trial.Mismatch:
            rec,data=trial.play(arm,key,model,target,env=env,policy=policy)
    verify(data,key)
    require(rec['initial_hash']==initial,'incorrect initial observations')
    entry=dict(task=t,init=i,seed=s,panel='object',delay=0,lock=lock,initial_hash=initial,
               arms={arm:rec},reused=reused)
    store(m.parents[1],entry,{arm:data})
    return data

def audit(step):
    lock,expected=checked()
    arms=ARMS[:1+step]
    folder=FOLDERS[step]
    for arm in arms:
        directory=file_pair(arm,*GRID[0])[0].parents[1]
        for j,pattern in enumerate(('cases/*.json','traces/*.npz')):
            require(set(directory.glob(pattern))=={file_pair(arm,*k)[j] for k in GRID},'grid mismatch '+arm)
    model,target=World(),Target()
    counts=steps=0
    receipts={};queries={};rows=[]
    for t,i,s in GRID:
        key=('object',t,i,s,0)
        physical={};records={}
        for j,arm in enumerate(arms):
            doc,data=read_one(arm,key,lock,expected[t,i])
            rec=doc['arms'][arm]
            if arm=='base':
                require(not doc['reused'],'unexpected base reuse')
                rep,_=original('full',key,model,target,donor=data)
            else:
                rep,_=trial.play(arm,key,model,target,donor=data)
                if doc['reused']:
                    prior=physical[arms[j-1]]
                    require(all(np.array_equal(data[k],prior[k]) for k in prior),'unproven reuse')
                    duplicate,_=trial.play(arm,key,model,target,donor=prior)
                    require(encoded(duplicate)==encoded(rep),'donor reproduction')
            require(encoded(rec)==encoded(rep) and rec['initial_hash']==expected[t,i],'replay mismatch')
            require(rec['success']==bool(data['reward'][-1]),'inconsistent success')
            for ix,u in enumerate(data['queries']):
                stamp=(t,i,s,int(u),sha(data['rgb'][ix].tobytes()+data['state'][u].tobytes()))
                plan=sha(data['plans'][ix].tobytes())
                require(queries.setdefault(stamp,plan)==plan,'changed plan at identical query')
            if not doc['reused']:
                counts+=1;steps+=len(data['action'])
            receipts[tag(t,i,s,arm)]=digest(file_pair(arm,t,i,s)[0])
            records[arm]=rec
            physical[arm]=data
            dec=rec['decision'] or {}
            shape=dec.get('shape') or {}
            goal=dec.get('goal',[None]*3)
            rows.append(dict(task=t,init=i,seed=s,arm=arm,success=int(rec['success']),steps=rec['steps'],
                   reused=int(doc['reused']),chosen=dec.get('index'),original_z=dec.get('original_z',goal[2]),
                   z=goal[2],estimate_m=shape.get('estimate_m'),pixels=shape.get('pixels'),
                   routed=int(bool(dec.get('routed'))),carry=int('carry' in dict(rec['events'])),
                   align=dict(rec['events']).get('align'),close=dict(rec['events']).get('close')))
        consistent(physical)
        # A is strictly a Z edit after the original decision. No retroactive rank or XY change.
        a,b=(records[k]['decision'] for k in arms[:2])
        if a is None or b is None:require(a==b,'first intervention')
        else:
            require(b['original_z']==a['goal'][2] and b['goal'][:2]==a['goal'][:2],'non-Z change')
            require(all(a[k]==b[k] for k in ('at','index','offset','forecast','scores')),'forecast drift')
        if step==2 and not any(k=='overhead' for k,_ in records['path']['events']):
            require(all(np.array_equal(physical['height'][k],physical['path'][k]) for k in physical['height']),'inactive path drift')
    if step==2:
        previous=read(FOLDERS[1]/'audit.json')
        require(all(receipts[k]==v for k,v in previous['files'].items()),'step A changed')
    require(len(rows)==len(arms)*128 and checked()[0]==lock,'final count/lock mismatch')
    proof=dict(ok=True,lock=lock,files=receipts,scores=len(rows),physical=counts,steps=steps,
               unique_queries=len(queries),reused=len(rows)-counts)
    _install(folder/'audit.json',encoded(proof))
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    payload=buf.getvalue().encode()
    _install(folder/'rows.csv',payload)
    result=score.analyze(payload,SEEDS,tuple(ROWS))
    require(result['n_scored']==len(rows),'score count')
    _install(folder/'summary.json',encoded(result))
    print('Audit and scoring complete for',folder.name,'outcomes',len(rows),'physical',counts,flush=True)

def run(step):
    lock,expected=checked()
    folder=FOLDERS[step]
    if step==2:
        prior=FOLDERS[1]
        require(read(prior/'audit.json')['ok'] and read(prior/'summary.json')['n_scored']==256,'step A missing')
        require(read(prior/'audit.json')['lock']==lock,'changed lock')
    _install(folder/'spec.json',encoded(dict(step=step,lock=lock)))
    model,target=World(),Target()
    subset=ARMS[:2] if step==1 else ARMS[2:]
    for seed in SEEDS:
        todo=[(t,i) for t,i,s in GRID if s==seed and not all(file_pair(k,t,i,s)[0].exists() for k in subset)]
        if not todo:continue
        policy=build(seed,('object',))
        with Env('object') as env:
            for t,i in todo:
                if shutil.disk_usage(folder).free<8*2**30:raise RuntimeError('low disk')
                key=('object',t,i,seed,0)
                ref=expected[t,i]
                donor=None if step==1 else read_one('height',key,lock,ref)[1]
                for arm in subset:
                    donor=run_arm(arm,key,model,target,env,policy,lock,ref,donor)
                if i%4==3:print('Completed',step,t,i,seed,flush=True)
        policy.plans.clear()
        del policy
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    audit(step)

if __name__=='__main__':
    offline();cv2.setNumThreads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','A','B','checkA','checkB'])
    mode=parser.parse_args().action
    if mode=='freeze':freeze()
    elif mode in ('A','B'):run(1 if mode=='A' else 2)
    else:audit(1 if mode=='checkA' else 2)
