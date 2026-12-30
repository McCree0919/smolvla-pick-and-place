"""Evaluate the frozen alternatives. Reuse a trajectory only after exact command replay."""
import json,time,hashlib
from pathlib import Path
import numpy as np
from stage4.common import ROOT,read,save,digest,TASKS
from stage4.audit import check
from stage4.control import bounded
from stage6b.decision import Decisions,FOLDER,SPEC,LOCK,reference,trace,load,frozen,proposal,matches,opening,real_prefix
from stage6b.trial import run_episode

def checkprefix(base,d):
    k=opening(base)
    if k is None:
        check(opening(d) is None,'unexpected intervention')
        return
    check(k==opening(d),'different pre-intervention query')
    prefix=real_prefix(base,k)
    for name,a in real_prefix(d,k).items():
        check(np.array_equal(a,prefix[name]),'divergent prefix '+name)

def prime(policy,data,task,init,seed):
    # Caching exactly identical policy queries across methods. Rewards are never read here.
    for t,rgb,p in zip(data['query_steps'],data['query_rgb'],data['raw_plans']):
        key=hashlib.sha256()
        for v in (rgb[0],rgb[1],data['state'][t]): key.update(v.tobytes())
        identifier=(key.digest(),TASKS[task],int(seed+1000000*task+10000*init+t))
        prev=policy.plans.setdefault(identifier,p.copy())
        check(np.array_equal(bounded(prev),p),'different output for identical input')

def load_log(split,servo=False):
    path=(reference(split) if servo else FOLDER/split)/'rollouts.jsonl'
    records={}
    if path.exists():
        for line in path.read_text().splitlines():
            row=json.loads(line)
            k=(row['task'],row['init'],row['seed'],row['arm'])
            check(k not in records,'duplicate episode')
            records[k]=row
    return records

def append(path,row):
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n')

def identity(row):return tuple(row[k] for k in ('task','init','seed'))

def process(split,master,done,arms,model,env,policy):
    task,init,seed=identity(master)
    path=FOLDER/split
    log=path/'rollouts.jsonl'
    key=(task,init,seed)
    if all((*key,a) in done for a in arms):
        for a in arms: trace(split,done[(*key,a)])
        return
    base=load(trace(split,master))
    decision=proposal(model,base,task)
    donors={}
    for arm in arms:
        option=decision['choices'][arm]
        uid=(*key,arm)
        if uid in done:
            row=done[uid]
            trace(split,row)
            check(option==row['option'],'different choice after resume')
            if not row.get('reuse'):donors[arm]=(row,load(trace(split,row)))
            continue
        if arm=='servo':
            row=dict(master,option=0,motion=None,reuse=None)
            check(matches(base,0,model,arm,task)==(row['events'],None),'original servo changed')
            donors[arm]=(row,base)
        else:
            row=None
            for owner,(old,samples) in donors.items():
                same=matches(samples,option,model,arm,task)
                if same is not None:
                    # Only now are terminal outcome and lengths copied to this arm.
                    row=dict(old,arm=arm,option=option,reuse=owner,
                             events=same[0],motion=same[1],risk_checks=len(same[0]))
                    break
            if row is None:
                for _,samples in donors.values():prime(policy,samples,task,init,seed)
                row=run_episode(env,policy,model,path,task,init,seed,arm,split=='stress')
                row.update(reuse=None)
                data=load(trace(split,row))
                checkprefix(base,data)
                check(row['option']==option and matches(data,option,model,arm,task)==(row['events'],row['motion']),'live choice drift')
                donors[arm]=(row,data)
        if arm=='wam':
            row['scores']=decision['scores']
            row['forecast_sha256']=hashlib.sha256(np.asarray(decision['forecast'],np.float32).tobytes()).hexdigest()
        row['candidate_sha256']=digest(LOCK)
        append(log,row)
        done[uid]=row
    print('case',split,task,init,seed,'unique',len(donors),'rows',len(done),flush=True)

def main():
    rec=frozen()
    spec=read(SPEC)
    FOLDER.mkdir(exist_ok=True,parents=True)
    checkpoint=FOLDER/'lock.json'
    tag=dict(candidate=digest(LOCK),protocol=digest(SPEC))
    if checkpoint.exists():check(read(checkpoint)==tag,'changed run')
    save(checkpoint,tag)
    import torch
    from safetensors.torch import load_model
    from stage5.confirm import Cached
    from stage4 import experiment as exp
    from sim.multi_client import Libero
    if torch.cuda.device_count()!=1 or '5080' not in torch.cuda.get_device_name():raise RuntimeError('local 5080 required')
    seeds=spec['seeds'];arms=spec['arms']
    for split in spec['splits']:
        (FOLDER/split/'traces').mkdir(exist_ok=True,parents=True)
        setup=read(reference(split)/'setup.json')
        check(setup['arms']==['servo'] and setup['device']==torch.cuda.get_device_name(),'baseline metadata')
        for field in ('tasks','starts','seeds'):check(setup[field]==spec[field],'different layouts')
        check(setup['stress']==(split=='stress'),'baseline condition')
        check(setup['policies']==rec['policies'],'baseline policy changed')
        for k,v in setup['files'].items():check(digest(ROOT/k)==v,'reference input '+k)
        check(len(load_log(split,True))==len(spec['tasks'])*len(spec['starts'])*len(seeds),'missing reference trials')
    for seed in seeds:check(digest(exp.modelpath(seed))==rec['policies'][str(seed)]['sha256'],'checkpoint')
    torch.manual_seed(101)
    net=exp.build(str(exp.modelpath(seeds[0]).parent))
    policy=Cached(exp.FastPolicy(net))
    model=Decisions()
    with Libero(seed=1000) as env:
        for i,seed in enumerate(seeds):
            if i:load_model(net,str(exp.modelpath(seed)),strict=True)
            checks=policy.validate()
            save(FOLDER/f'graph_{seed}.json',checks)
            for split in spec['splits']:
                refs=load_log(split,True)
                done=load_log(split)
                for task in spec['tasks']:
                    for init in spec['starts']:
                        master=refs[task,init,seed,'servo']
                        process(split,master,done,arms,model,env,policy)
    save(FOLDER/'last_invocation.json',dict(hits=policy.hits,misses=policy.misses))
if __name__=='__main__': main()
