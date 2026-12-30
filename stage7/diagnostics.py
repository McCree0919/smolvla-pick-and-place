"""Post-audit descriptive motion and contribution checks. No changes to the frozen scorer.

The timeout labels are observations of commands and gripper poses. None can
identify which item was grasped, actual contact, slipping, or the cause of failure.
"""
import csv
import gzip
import io
from collections import Counter
from pathlib import Path
import numpy as np

from stage4.common import read,digest
from stage6c.draw import encoded,sha
from stage7.archive import paths,_install
from stage7.objects import MESHES
from stage7.scenes import BASE,PANELS

LABELS=('no_applied_close','no_sustained_lift_signal','lift_without_approach',
        'approach_without_open_near_center','opened_near_center')
TERMS=(('direct','fixed'),('script','direct'),('full','script'),('full','fixed'),
       ('grasp','direct'),('full','prior'),('full','shuffle'),('grasp','fixed'),
       ('full','transport'),('transport','fixed'),('full','grasp'))

def timeout(state,action,radius=.060):
    """Furthest observed milestone within one uninterrupted applied grip attempt."""
    n=len(action)
    if (n!=280 or state.shape!=(n+1,8) or action.shape!=(n,7) or not np.isfinite(state).all()
        or not np.isfinite(action).all() or not (np.abs(action[:,6])==1).all()):
        raise ValueError('requires a verified 280-step timeout')
    level=0
    start=None
    for j,u in enumerate(action):
        if u[6]<0:
            # An open command begins from the current pose, before any response.
            if start is not None and lift and near:level=4
            start=None
            continue
        if start is None:
            start=j
            level=max(level,1)
            near=lift=False
            count=0
            low=state[j,2]
        s=state[j+1]
        low=min(low,s[2])
        q=(s[6]-s[7])/2
        if not .0065<q<.037:
            lift=near=False
            count=0
            low=s[2]
            continue
        count+=1
        near=np.hypot(s[0],s[1]-.25)<=radius
        if count>=6 and s[2]-low>=.050 and not near:
            level=max(level,2)
            lift=True
        if lift and near:level=max(level,3)
    return LABELS[level]

def difference(entries,a,b):
    wins=losses=0
    units=Counter()
    for e in entries:
        d=int(e[a])-int(e[b])
        wins+=int(d==1)
        losses+=int(d==-1)
        units[e['task'],e['init']]+=d
    net=wins-losses
    return dict(n=len(entries),wins=wins,losses=losses,net=net,
                pp=(100*net/len(entries)) if entries else None,
                starts=len(units),positive_starts=sum(x>0 for x in units.values()),
                negative_starts=sum(x<0 for x in units.values()))

def summarize(entries,arms):
    terms={a+'_minus_'+b:difference(entries,a,b) for a,b in TERMS}
    net=lambda label:terms[label]['net']
    if net('full_minus_fixed')!=sum(net(k) for k in ('direct_minus_fixed','script_minus_direct','full_minus_script')):
        raise ValueError('incoherent ordered decomposition')
    controls=('fixed','direct','script')
    unique=sum(e['full'] and not any(e[k] for k in controls) for e in entries)
    lost=sum(not e['full'] and all(e[k] for k in controls) for e in entries)
    subsets={}
    for group in ('no_choice','different_goal','same_goal_no_carry','same_goal_carry'):
        group_rows=[e for e in entries if e['path']==group]
        subsets[group]=difference(group_rows,'full','script')
    if sum(v['n'] for v in subsets.values())!=len(entries):raise ValueError('incomplete goal strata')
    counts={arm:dict(Counter(e['failure'][arm] for e in entries if not e[arm])) for arm in arms}
    return dict(n=len(entries),comparisons=terms,full_unique_vs_three=unique,full_lost_vs_three=lost,
                full_vs_script_by_goal=subsets,timeout_counts=counts)

def choice(record):
    return None if record['decision'] is None else tuple(record['decision']['goal'])

def carry(record):
    return any(name=='carry' for name,_ in record['events'])

def categorize(arms):
    f,s=arms['full'],arms['script']
    if choice(f)!=choice(arms['grasp']) or choice(s)!=choice(arms['direct']):
        raise ValueError('different goals inside coupled arm pair')
    if choice(f)==choice(s):
        if arms['grasp']['success']!=arms['direct']['success']:
            raise ValueError('equal goals with identical downstream controls disagree')
        if carry(f) or carry(s):return 'same_goal_carry'
        if f['success']!=s['success']:raise ValueError('different outcome without changed command')
        return 'no_choice' if choice(f) is None else 'same_goal_no_carry'
    return 'different_goal'

def extract(key,r,trace,arms):
    p,t,i,seed=key
    methods=r['arms']
    e=dict(panel=p,task=t,init=i,seed=seed,path=categorize(methods),failure={})
    timeouts=[]
    with np.load(trace,allow_pickle=False) as f:
        cache={}
        for name in arms:
            meta=methods[name]
            e[name]=meta['success']
            if e[name]:continue
            source=meta['owner']
            if source not in cache:
                state=f[source+'_state']
                a=f[source+'_action']
                if f[source+'_reward'].any() or len(a)!=280:raise ValueError('not a timeout')
                cache[source]=(timeout(state,a),timeout(state,a,.040))
            label,tight=cache[source]
            e['failure'][name]=label
            timeouts.append(dict(panel=p,task=t,init=i,seed=seed,arm=name,owner=source,
                              milestone_60mm=label,milestone_40mm=tight,transfer_command=carry(meta),
                              decision=meta['decision'] is not None,retries=len(meta['retries'])))
    return e,timeouts

def by_group(records,arms):
    data={'primary':summarize([e for e in records if e['panel'] in ('clean','delay')],arms)}
    for panel in PANELS:
        subset=[e for e in records if e['panel']==panel]
        data[panel]=summarize(subset,arms)
        if panel=='object':
            data[panel]['meshes']={m:summarize([e for e in subset if MESHES[e['task']]==m],arms)
                                   for m in sorted(set(MESHES))}
    return data

def run():
    from stage7.demo import audited,FOLDER,ARMS
    index,result,manifest,evidence=audited()
    records=[]
    timeouts=[]
    for key,observed in index.items():
        p,t,i,s=key
        marker,trace=paths(FOLDER/p,t,i,s)
        label='/'.join(map(str,key))
        raw=marker.read_bytes()
        if sha(raw)!=manifest[label]:raise ValueError('changed receipt')
        import json
        doc=json.loads(raw)
        if digest(trace)!=doc['trace_sha256']:raise ValueError('changed trace')
        e,lost=extract(key,doc,trace,ARMS)
        if any(e[a]!=observed[a] for a in ARMS):raise ValueError('changed outcome')
        records.append(dict(e,receipt_sha256=manifest[label]))
        timeouts.extend(lost)
    counts=by_group(records,ARMS)
    for name,d in counts.items():
        official=result['primary'] if name=='primary' else result['panels'][name]
        if d['n']!=official['n']:raise ValueError('wrong denominator')
        for arm in ARMS:
            if sum(d['timeout_counts'][arm].values())!=official['arms'][arm]['failures']:
                raise ValueError('unclassified failure')
    out=io.StringIO()
    fields=('panel','task','init','seed','arm','owner','milestone_60mm','milestone_40mm',
            'transfer_command','decision','retries')
    writer=csv.DictWriter(out,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    writer.writerows(timeouts)
    _install(FOLDER/'timeouts.csv',out.getvalue().encode())
    _install(FOLDER/'motion_cases.json.gz',gzip.compress(encoded(records),mtime=0))
    _install(FOLDER/'diagnostics.json',encoded(dict(study=evidence,comparisons=counts,
         code_sha256=digest(Path(__file__)),sensitivity_changes=sum(x['milestone_60mm']!=x['milestone_40mm'] for x in timeouts),
         cases_sha256=digest(FOLDER/'motion_cases.json.gz'),timeouts_sha256=digest(FOLDER/'timeouts.csv'))))
    print('Verified post-audit description:',len(records),'matched cases and',len(timeouts),'logical timeouts')
if __name__=='__main__':run()
