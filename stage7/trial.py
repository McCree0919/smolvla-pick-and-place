"""Shared real/replay driver. Replay fails *before* reading mismatched transitions."""
import hashlib
import numpy as np
from stage4.control import bounded,LIMIT
from stage7.scenes import Actuator,language
from stage7.control import Choose
from stage7.visual import measure
from stage7.policy7 import MUTEX

class Mismatch(Exception):
    """The donor is incompatible. A new rollout must be performed."""

def stamp(obs):
    return hashlib.sha256(b''.join(obs[k].tobytes() for k in ('image','image2','state'))).hexdigest()

def equal(a,b):
    if not np.array_equal(a,b):raise Mismatch('different commands or observations')

def play(arm,scene,world,targeter,*,env=None,policy=None,donor=None):
    panel,task,i,seed,latency=scene
    replay=donor is not None
    if replay != (env is None and policy is None):raise ValueError('ambiguous mode')
    text=language(panel,task)
    if replay:
        def frame(k,s):
            if k>=len(donor['rgb']):raise Mismatch('missing query')
            return dict(image=donor['rgb'][k,0],image2=donor['rgb'][k,1],state=s,task=text)
        first=frame(0,donor['state'][0])
    else:
        first=env.reset(i,task)
        if first['task']!=text:raise ValueError('instruction mismatch')
    obs=first
    goal=targeter(first['image'],task)
    visual=measure(first['image'],task,goal)
    ctrl=Choose(arm,world,goal,visual)
    motor=Actuator(latency)
    states=[first['state']];requests=[];actions=[];rewards=[];done=[];ends=[]
    queries=[];plans=[];rgb=[];retries=[]
    terminal=False
    def advance(a):
        nonlocal terminal
        t=len(actions)
        seq=a[:min(LIMIT-t,50-(t-queries[-1]))]
        if not len(seq):raise ValueError('empty command')
        applied=motor.apply(seq,t)
        if replay:
            if len(ends)>=len(donor['ends']):raise Mismatch('extra feedback')
            stop=int(donor['ends'][len(ends)])
            n=stop-t
            if n!=min(len(seq),len(donor['action'])-t) or n<=0:raise Mismatch('feedback boundary mismatch')
            equal(donor['requested'][t:stop],seq[:n])
            equal(donor['action'][t:stop],applied[:n])
            # A transition is available only after all preceding commands matched.
            hist=donor['state'][t+1:stop+1]
            rew=donor['reward'][t:stop]
            terminal=bool(donor['done'][stop-1])
        else:
            o,_,terminal,info=env.chunk(applied,images=False)[0]
            stop=int(info['step'])
            n=stop-t
            hist=np.asarray(info['state_history'],np.float32)
            rew=info['reward_history']
            if terminal and (bool(info['is_success'])!=bool(rew[-1]>0)):
                raise ValueError('terminal/reward mismatch')
            if not np.array_equal(hist[-1],o['state']):raise ValueError('feedback mismatch')
        if not(0<n<=len(seq) and (n==len(seq) or terminal) and len(hist)==len(rew)==n):raise ValueError('bad response')
        states.extend(hist)
        rewards.extend(rew)
        done.extend([False]*(n-1)+[terminal])
        requests.extend(seq[:n])
        actions.extend(applied[:n])
        ends.append(stop)
        return terminal or stop-queries[-1]>=50
    while not terminal:
        t=len(actions)
        k=len(queries)
        if t>=LIMIT:raise ValueError('unreported timeout')
        token=int(seed+task*1000000+i*10000+t)
        if replay:
            if k>=len(donor['queries']) or t!=donor['queries'][k]:raise Mismatch('query clock')
            obs=frame(k,states[-1])
            plan=donor['plans'][k]
        else:
            if t:obs=env.observe()
            if obs['task']!=text or not np.array_equal(obs['state'],states[-1]):raise ValueError('bad observation')
            with MUTEX:plan=bounded(policy.query(obs,token))
        queries.append(t)
        plans.append(plan)
        rgb.append((obs['image'],obs['image2']))
        if ctrl.execute(plan,states,requests,len(retries),advance):retries.append(t)
        if not 1<=len(actions)-t<=50:raise ValueError('chunk budget')
    if replay and (len(actions)!=len(donor['action']) or len(ends)!=len(donor['ends']) or
                   len(queries)!=len(donor['queries']) or retries!=donor['retries'].tolist()):
        raise Mismatch('incomplete replay')
    arrays=donor if replay else dict(
        state=np.asarray(states,np.float32),requested=np.asarray(requests,np.float32),
        action=np.asarray(actions,np.float32),reward=np.asarray(rewards,np.float32),
        done=np.asarray(done,bool),ends=np.asarray(ends,np.int32),queries=np.asarray(queries,np.int32),
        plans=np.asarray(plans,np.float32),rgb=np.asarray(rgb,np.uint8),retries=np.asarray(retries,np.int32))
    result=dict(arm=arm,steps=len(actions),success=bool(rewards[-1]>0),queries=len(queries),
                initial_hash=stamp(first),target=goal.tolist(),visual=visual.tolist(),
                events=ctrl.events,decision=ctrl.decision,retries=retries,first_delayed=motor.first)
    return result,arrays

def verify(data,scene):
    """Validate a physical trajectory without using the controller."""
    panel,task,i,seed,delay=scene
    n=len(data['action']);k=len(data['queries']);b=len(data['ends'])
    shapes=dict(state=(n+1,8),action=(n,7),requested=(n,7),reward=(n,),done=(n,),
             ends=(b,),queries=(k,),plans=(k,50,7),rgb=(k,2,256,256,3),retries=(len(data['retries']),))
    if set(data)!=set(shapes):raise ValueError('trace keys')
    for name,shape in shapes.items():
        a=data[name]
        dtype=dict(rgb=np.uint8,done=bool,queries=np.int32,ends=np.int32,retries=np.int32).get(name,np.float32)
        if a.shape!=shape or a.dtype!=dtype or not np.isfinite(a).all():raise ValueError(name)
    for field in ('action','requested','plans'):
        a=data[field]
        if np.abs(a).max()>1 or not (np.abs(a[...,6])==1).all():raise ValueError('unbounded controls')
    if not np.array_equal(data['action'],Actuator(delay).apply(data['requested'],0)):raise ValueError('latency')
    if not (1<=n<=LIMIT and 0<k<=b<=n and data['queries'][0]==0 and data['ends'][-1]==n):raise ValueError('counts')
    if np.any(np.diff(np.r_[0,data['ends']])<=0):raise ValueError('bad boundaries')
    lengths=np.diff(np.r_[data['queries'],n])
    if lengths.min()<1 or lengths.max()>50 or not set(data['queries'][1:])<=set(data['ends']):raise ValueError('query budget')
    if not data['done'][-1] or data['done'][:-1].any() or data['reward'][:-1].any():raise ValueError('early success')
    if data['reward'][-1] not in (0.,1.) or (n<LIMIT and not data['reward'][-1]):raise ValueError('terminal outcome')
    if data['retries'].size>1 or not set(data['retries'])<=set(data['queries']):raise ValueError('retries')
