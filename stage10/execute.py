"""Frozen, resumable paired evaluation. Score only a complete step after auditing."""
from concurrent.futures import ThreadPoolExecutor
import argparse, csv, gc, io, itertools, shutil
import cv2, numpy as np
from stage4.common import ROOT, digest, read
from stage5.target import Target
from stage6c.draw import encoded,sha
from stage7.archive import _install,store,paths,unpack
from stage7.audit import consistent,require

from stage7.trial import verify
from stage7.policy7 import build
from stage7c.world import World
from stage9 import trial as upstream,score
from stage10 import trial
from stage10.env import Env,offline
from stage10.preflight import BASE,TASKS,SEEDS,ROWS,PROOF,BANK,validate,validate_samples
from stage10.test_control import main as test_control
HERE=ROOT/'stage10'
LOCK=BASE/'lock.json'
SOURCES=('stage4','stage5','stage6','stage6b','stage6c','stage7','stage7b','stage7c','sim','stage8','stage9','stage10')
ARMS=('place','center','slow','both')
ARMLIST={1:ARMS[:2],2:ARMS,3:ARMS}
PARENT={'center':'place','slow':'place','both':'center'}
FOLDERS={1:BASE/'s10a-center-101001',2:BASE/'s10b-transit-101001',3:BASE/'s10c-regression-101001'}
def axes(step):
    if step in (1,2):
        yield 'object',TASKS,ROWS
    else:
        for panel in ('object','clean','delay'):
            yield panel,range(10),range(32,64) if panel=='object' else range(64,80)

def keys(step):
    for p,tasks,rows in axes(step):
        for t,i,s in itertools.product(tasks,rows,SEEDS):
            yield p,t,i,s,14 if p=='delay' else 0

def snap():
    files=[ROOT/k for k in ('policy.py','inference.py','run.ps1','data/stats.json',
                 'runs/stage5/target.npz','runs/stage7c/model.npz','stage7c/lock.json','stage6c/candidate.json')]
    files += [HERE/'protocol.json',PROOF,ROOT/'runs/stage8/lock.json',ROOT/'runs/stage9/lock.json']
    for p in SOURCES:files+=list((ROOT/p).glob('*.py'))
    files+=list(BANK.glob('*.*'))+list((BASE/'custom/object').glob('*.bddl'))
    return {f.relative_to(ROOT).as_posix():digest(f) for f in files}

def freeze():
    if not __debug__ or LOCK.exists() or any(f.exists() for f in FOLDERS.values()):raise RuntimeError('Not a fresh study')
    previous=validate()
    data=read(PROOF)
    samples=data['samples']
    assert data['resets']==2 and data['sha256']==sha(encoded(samples)) and data['bank']==digest(BANK/'manifest.json')

    validate_samples(samples,previous)
    test_control()
    spec=read(HERE/'protocol.json')
    assert list(TASKS)==spec['physical_tasks'] and spec['layouts_per_task']==len(ROWS)
    assert spec['policy_checkpoints']==list(SEEDS) and spec['paired_arm_ids']==list(ARMS)
    assert spec['run_ids']==[x.name for x in FOLDERS.values()]

    assert spec['master_seed']==101001 and spec['delay_first_close_steps']==14
    assert [len(list(keys(j))) for j in FOLDERS]==[128,128,1280]
    _install(LOCK,encoded(dict(files=snap(),protocol=spec,policies=read(ROOT/'stage6c/candidate.json')['policies'])))
    print('Locked all steps',digest(LOCK),flush=True)

def checked():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    lock=read(LOCK)
    require(lock['files']==snap(),'Frozen file mismatch')
    require(lock['protocol']==read(HERE/'protocol.json'),'Protocol drift')
    expected={(r['panel'],r['task'],r['init']):r['initial_hash'] for r in read(PROOF)['samples']}
    require(len(expected)==704,'reset list')
    return digest(LOCK),expected


def file_pair(step,arm,key):
    p,t,i,s,_=key
    folder=FOLDERS[1 if step==2 and arm in ARMLIST[1] else step]
    return paths(folder/p/arm,t,i,s)
def driver(arm):
    return upstream if arm=='place' else trial

def read_one(step,arm,key,locked,initial):
    _,t,i,s,_=key
    m,f=file_pair(step,arm,key)
    doc=read(m)
    require((doc['panel'],doc['task'],doc['init'],doc['seed'],doc['delay'])==key,'marker identity')
    require(doc['lock']==locked and doc['initial_hash']==initial and doc['trace_sha256']==digest(f),'trace identity')
    physical=unpack(f)
    require(set(physical)=={arm} and set(doc['arms'])=={arm},'arm')
    data=physical[arm]
    verify(data,key)
    return doc,data


def run_arm(step,arm,key,model,target,env,policy,lock,initial,donor):
    p,t,i,s,d=key
    m,_=file_pair(step,arm,key)
    if m.exists():return read_one(step,arm,key,lock,initial)[1]
    agent=driver(arm)
    reused=False
    if donor is not None:
        try:
            rec,data=agent.play(arm,key,model,target,donor=donor)
            reused=True
        except agent.Mismatch:
            pass
    if not reused:
        rec,data=agent.play(arm,key,model,target,env=env,policy=policy)
    verify(data,key)
    require(rec['initial_hash']==initial,'incorrect initial observations')
    entry=dict(task=t,init=i,seed=s,panel=p,delay=d,lock=lock,initial_hash=initial,
               arms={arm:rec},reused=reused)
    store(m.parents[1],entry,{arm:data})
    return data

def same(a,b):
    return set(a)==set(b) and all(np.array_equal(a[k],b[k]) for k in a)

def ablations(physical,records):
    ref=records['place']
    for arm in records:
        if arm=='place':continue
        rec=records[arm]
        for k in ('target','visual'):
            require(encoded(rec[k])==encoded(ref[k]),'initial target drift')
        a,b=ref['decision'],rec['decision']
        log=rec['bread']
        if not log.get('active'):
            require(same(physical['place'],physical[arm]),'inactive drift')
        if a is None:
            require(b is None and not log,'unexpected decision')
            continue
        require(set(a)==set(b) and all(encoded(a[k])==encoded(b[k]) for k in a if k!='goal'),'choice drift')
        require(a['goal'][1:]==b['goal'][1:] and a['goal'][0]==log['original_x'],'non-X goal change')
        if log['active'] and arm in ('center','both'):
            require(b['goal'][0]==float(np.float32(log['estimated_x'])),'incorrect depth estimate')
        else:require(a['goal']==b['goal'],'unexpected goal change')
        u=a['at']
        require(np.array_equal(physical[arm]['requested'][:u],physical['place']['requested'][:u]),'before grasp selection')
    for arm,base in [('slow','place'),('both','center')]:
        if arm not in records:continue
        rec=records[arm]
        require(encoded(rec['decision'])==encoded(records[base]['decision']),'speed changed grasp')
        u=rec['bread'].get('limited_at')
        x,y=physical[base]['requested'],physical[arm]['requested']
        if u is None:require(same(physical[base],physical[arm]),'inactive speed drift')
        else:
            require(np.array_equal(x[:u],y[:u]) and np.array_equal(x[u,2:],y[u,2:]),'speed prefix')
            require(np.max(np.abs(x[u,:2]))>.60 and np.array_equal(y[u,:2],np.clip(x[u,:2],-.60,.60)),'wrong cap')

def audit(step):
    lock,expected=checked()
    arms=ARMLIST[step]
    folder=FOLDERS[step]
    grid=list(keys(step))
    for p,_,_ in axes(step):
        subset=[k for k in grid if k[0]==p]
        for arm in arms:
            directory=file_pair(step,arm,subset[0])[0].parents[1]
            for j,pattern in enumerate(('cases/*.json','traces/*.npz')):
                require(set(directory.glob(pattern))=={file_pair(step,arm,k)[j] for k in subset},'grid mismatch '+arm)
    model,target=World(),Target()
    counts=steps=0
    receipts={};queries={};rows=[]
    for key in grid:
        p,t,i,s,d=key
        physical={};records={}
        for j,arm in enumerate(arms):
            doc,data=read_one(step,arm,key,lock,expected[p,t,i])
            rec=doc['arms'][arm]
            agent=driver(arm)
            rep,_=agent.play(arm,key,model,target,donor=data)
            if doc['reused']:
                require(j>0,'base donor')
                prior=physical[PARENT[arm]]
                require(same(data,prior),'unproven reuse')
                duplicate,_=agent.play(arm,key,model,target,donor=prior)
                require(encoded(duplicate)==encoded(rep),'donor reproduction')
            require(encoded(rec)==encoded(rep) and rec['initial_hash']==expected[p,t,i],'replay mismatch')
            require(rec['success']==bool(data['reward'][-1]),'inconsistent success')
            for ix,u in enumerate(data['queries']):
                stamp=('object' if p=='object' else 'native',t,i,s,int(u),sha(data['rgb'][ix].tobytes()+data['state'][u].tobytes()))
                plan=sha(data['plans'][ix].tobytes())
                require(queries.setdefault(stamp,plan)==plan,'changed plan at identical query')
            if not doc['reused']:
                counts+=1;steps+=len(data['action'])
            receipts[f'{p}/{arm}/t{t}_i{i}_s{s}']=digest(file_pair(step,arm,key)[0])
            records[arm]=rec
            physical[arm]=data
            dec=rec['decision'] or {}
            log=rec.get('bread',{})
            row=dict(panel=p,task=t,init=i,seed=s,arm=arm,success=int(rec['success']),steps=rec['steps'],
                     reused=int(doc['reused']),routed=int(bool(dec.get('routed'))),carry=int('carry' in dict(rec['events'])))
            row.update(goal_x=dec.get('goal',[None])[0],close=dict(rec['events']).get('close'),retry=next(iter(rec['retries']),None))
            row.update({k:log.get(k) for k in ('original_x','estimated_x','active','limited_at','blocks')})
            rows.append(row)
        consistent(physical)
        ablations(physical,records)
    if step==2:
        previous=read(FOLDERS[1]/'audit.json')
        require(all(receipts[k]==v for k,v in previous['files'].items()),'step A changed')
    require(len(rows)==len(arms)*len(grid) and checked()[0]==lock,'final count/lock mismatch')
    proof=dict(ok=True,lock=lock,files=receipts,scores=len(rows),physical=counts,steps=steps,
               unique_queries=len(queries),reused=len(rows)-counts)
    _install(folder/'audit.json',encoded(proof))
    result=dict(panels={},n_scored=0,arms=list(arms),lock=lock)
    for p,tasks,indices in axes(step):
        buf=io.StringIO(newline='')
        writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(row for row in rows if row['panel']==p)
        payload=buf.getvalue().encode()
        _install(folder/p/'rows.csv',payload)
        report=score.analyze(payload,[p],tasks,indices,arms,SEEDS)
        _install(folder/p/'summary.json',encoded(report))
        result['panels'].update(report['panels'])
        result['n_scored']+=report['n_scored']
    require(result['n_scored']==len(rows),'score count')
    _install(folder/'summary.json',encoded(result))
    print('Audit and scoring complete for',folder.name,'outcomes',len(rows),'physical',counts,flush=True)
def run(step,workers):
    lock,expected=checked()
    folder=FOLDERS[step]
    if step>1:
        prior=FOLDERS[step-1]
        require(read(prior/'audit.json')['ok'] and read(prior/'summary.json')['n_scored']==(256 if step==2 else 512),'prior step missing')
        require(read(prior/'audit.json')['lock']==lock,'changed lock')
    _install(folder/'spec.json',encoded(dict(step=step,lock=lock)))
    subset=ARMLIST[step] if step!=2 else ARMS[2:]
    for seed in SEEDS:
        pending=[key for key in keys(step) if key[3]==seed and
                     not all(file_pair(step,arm,key)[0].exists() for arm in subset)]
        if not pending:continue
        policy=build(seed,tuple(p for p,_,_ in axes(step)))
        for panel,tasks,_ in axes(step):
            jobs=[k for k in pending if k[0]==panel]
            if not jobs:continue
            def work(batch):
                if not batch:return
                model,target=World(),Target()
                with Env(panel) as env:
                    for key in batch:
                        p,t,i,s,_=key
                        if shutil.disk_usage(folder).free<8*2**30:raise RuntimeError('low disk')
                        ref=expected[p,t,i]
                        live={}
                        if step==2:
                            for arm in ARMLIST[1]:live[arm]=read_one(2,arm,key,lock,ref)[1]
                        for arm in subset:
                            donor=live.get(PARENT.get(arm))
                            live[arm]=run_arm(step,arm,key,model,target,env,policy,lock,ref,donor)
                        if i%8==7:print('Completed',step,p,t,i,seed,flush=True)
            if step==3:
                blocks=[[k for k in jobs if k[1] in list(tasks)[w::workers]] for w in range(workers)]
            else:
                blocks=[jobs[w::workers] for w in range(workers)]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(work,blocks))
            policy.plans.clear()
        del policy
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    audit(step)

if __name__=='__main__':
    offline();cv2.setNumThreads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','A','B','C','checkA','checkB','checkC'])
    parser.add_argument('--workers',type=int,choices=(1,2,3),default=1)
    args=parser.parse_args()
    if args.action=='freeze':freeze()
    elif args.action.startswith('check'):audit('ABC'.index(args.action[-1])+1)
    else:run('ABC'.index(args.action)+1,args.workers)
