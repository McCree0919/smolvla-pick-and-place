"""Verify hashed traces, full causal replay, shared decisions, pairing and scores."""
from collections import Counter
import hashlib,json
import numpy as np
from stage4 import audit as base
from stage4.audit import check
from stage4.common import ROOT,read,save,digest
from stage6b.statistics_b import read_logs,analyze,csv_bytes
from stage6b.decision import *
from stage6b.evaluate import checkprefix,load_log

def audit():
    rec=frozen()
    spec=read(SPEC)
    model=Decisions()
    rows,sources=read_logs(FOLDER)
    lock=digest(LOCK)
    unique=steps=0
    motions={arm:Counter() for arm in spec['arms']}
    options={arm:Counter() for arm in spec['arms']}
    checks=Counter()
    for split in spec['splits']:
        refs=load_log(split,True)
        setup=read(reference(split)/'setup.json')
        check(setup['policies']==rec['policies'],'checkpoint IDs changed')
        for file,sha in setup['files'].items():check(digest(ROOT/file)==sha,'baseline audit '+file)
        for seed in spec['seeds']:
            for task in spec['tasks']:
                for init in spec['starts']:
                    key=(task,init,seed)
                    r0=refs[(*key,'servo')]
                    donors={}
                    for arm in spec['arms']:
                        row=rows[(split,*key,arm)]
                        base.validate_meta(row)
                        check(row['candidate_sha256']==lock,'model changed')
                        if arm=='servo':
                            check(all(row[k]==v for k,v in r0.items()) and not row['reuse'],'servo changed')
                        reuse=row.get('reuse')
                        if reuse is None:
                            path=trace(split,row)
                            base.verify_trace(path,row,split=='stress',formal=True)
                            data=load(path)
                            check(np.array_equal(data['query_rgb'][0],np.stack([data['initial1'],data['initial2']])),'initial RGB')
                            check(data['raw_plans'].shape==(row['queries'],50,7) and np.isfinite(data['raw_plans']).all()
                                  and (np.abs(data['raw_plans'])<=1).all() and (np.abs(data['raw_plans'][...,6])==1).all(),'plans')
                            donors[arm]=(row,data)
                            unique+=1; steps+=row['steps']
                        else:
                            check(reuse in donors,'indirect reuse')
                            owner,data=donors[reuse]
                            for f in ('trace','trace_sha256','steps','queries','success','retry_steps','first_delayed','initial_hash'):
                                check(row[f]==owner[f],'donor mismatch '+f)
                        if arm=='servo':
                            original=data
                            choice=proposal(model,original,task)
                        else:
                            checkprefix(original,data)
                            check(proposal(model,data,task)==choice,'different candidate context')
                            checks['matched_prefixes']+=1
                        opt=choice['choices'][arm]
                        check(opt==row['option'],'action choice')
                        options[arm][opt]+=1
                        slot=opening(data)
                        if slot is not None:
                            check(dict(row['events']).get('align')==int(data['query_steps'][slot]),'earlier retry')
                        result=matches(data,opt,model,arm,task)
                        check(result is not None,'command divergence')
                        events,motion=result
                        check(row['motion']==motion,'different final decision')
                        motions[arm]['inactive' if motion is None else str(motion)]+=1
                        check(events is not None and events==row['events'],'controller replay')
                        check(row['risk_checks']==len(events),'events')
                        if arm=='wam':
                            h=hashlib.sha256(np.asarray(choice['forecast'],np.float32).tobytes()).hexdigest()
                            check(row['scores']==choice['scores'] and h==row['forecast_sha256'],'forecast')
                            checks['forecasts']+=1
                    checks['cases']+=1
            print('checked',split,seed,unique,flush=True)
    report=analyze(FOLDER)
    check(report['sources']==sources,'logs changed during audit')
    save(FOLDER/'results.json',report)
    (FOLDER/'summary.csv').write_bytes(csv_bytes(report))
    evidence=dict(ok=True,candidate_sha256=lock,rollouts_sha256={s:v['sha256'] for s,v in sources.items()},
                  distinct_simulations=unique,unique_steps=steps,reused=len(rows)-unique,logical_trials=len(rows),
                  options={a:dict(c) for a,c in options.items()},motions={a:dict(c) for a,c in motions.items()},**checks)
    save(FOLDER/'audit.json',evidence)
    print(evidence,report['stability'],report['attribution'])
if __name__=='__main__':audit()
