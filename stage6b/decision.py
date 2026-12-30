"""Prospective action selection and deterministic off-policy equality checks.
A different command always forces a fresh physical rollout. Never estimate that outcome.
"""
from pathlib import Path
import numpy as np
from stage4.common import ROOT,digest,read
from stage4.audit import check
from stage6b.controller import Transport
from stage6.world import World
from stage6b.dynamics import RUN,Placement
from stage5.control import Control
from stage5.target import Target

FOLDER=RUN/'challenge'
SPEC=ROOT/'stage6b/protocol.json'
LOCK=ROOT/'stage6b/candidate.json'

def frozen():
    rec=read(LOCK)
    for path,expected in rec['files'].items():
        check(digest(ROOT/path)==expected,'frozen input mismatch '+path)
    return rec

def reference(split):
    return RUN/'reference'/split

def trace(split,row):
    parent=reference(split) if (row.get('reuse') or row['arm'])=='servo' else FOLDER/split
    path=parent/row['trace']
    check(path.resolve().parent==parent/'traces' and digest(path)==row['trace_sha256'],'bad trace')
    return path

class Decisions:
    def __init__(self):
        self.world=World()
        self.placement=Placement()
        self.target=Target()

    def propose(self,task,target,history):
        choices,scores,pred=self.world.choices(task,target,history)
        choices["grasp"]=choices["wam"]
        return dict(choices=choices,scores=scores.tolist(),at=len(history)-1,
                    forecast=pred.mean(0).tolist())

def real_prefix(data,k):
    # Query k includes the plan that first declares intent to close.
    t=int(data['query_steps'][k])
    return {f:data[f][:n] for f,n in (('state',t+1),('requested',t),('action',t),
                    ('query_steps',k+1),('raw_plans',k+1),('query_rgb',k+1))}

def opening(data):
    for k,(t,raw) in enumerate(zip(data['query_steps'],data['raw_plans'])):
        if t>=20 and np.any(raw[:20,6]>0):
            return k
    return None

def proposal(model,data,task):
    target=model.target(data['initial1'],task)
    check(np.array_equal(target,data['target']),'observation target mismatch')
    k=opening(data)
    if k is None: return dict(choices={a:0 for a in ('servo','fixed','prior','grasp','wam')},scores=[],at=None,forecast=[])
    return model.propose(task,target,data['state'][:int(data['query_steps'][k])+1])

class Divergence(Exception):
    pass

def matches(data,option,model,arm,task):
    """Replay commands against a potential donor, rejecting at the first mismatch.

    Only observations that follow a fully matching action prefix are revealed.
    Do not read the donor reward, its success label, or its retry decisions.
    """
    target=data['target'];states=data['state'];req=data['requested']
    raw,starts=data['raw_plans'],data['query_steps']
    blocks=data['blocks']; plans=data['plans'];total=len(req)
    ctrl=Control('servo',target,None) if arm=='servo' else Transport(target,lambda *_:option,model.placement,task,arm)
    history=[states[0]];commands=[];retry=[];ends=[]
    def issue(a):
        t=len(commands)
        n=min(len(a),50-(t-start),total-t)
        if (n<1 or not np.array_equal(req[t:t+n],a[:n])
            or len(ends)>=len(blocks) or blocks[len(ends)]!=t+n):raise Divergence()
        commands.extend(a[:n]);ends.append(t+n)
        history.extend(states[t+1:t+n+1])
        return t+n==total or t+n-start==50
    try:
        for k,p in enumerate(raw):
            start=len(commands)
            if starts[k]!=start or start>=total:return None
            if ctrl.execute(p,history,commands,len(retry),issue):retry.append(start)
            n=len(commands)-start
            if not 1<=n<=50 or n!=data['horizons'][k]:return None
            expected=p.copy();expected[:n]=commands[start:]
            if not np.array_equal(plans[k],expected):return None
    except Divergence:
        return None
    if len(commands)!=total or len(ends)!=len(blocks) or retry!=data['retry_steps'].tolist():return None
    return ctrl.events,getattr(ctrl,"motion",None)

def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}
