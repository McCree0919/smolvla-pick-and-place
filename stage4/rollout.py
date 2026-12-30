"""Paired evaluation. Only camera observations, task and proprioception reach the controller."""
import hashlib,json,time,threading
from pathlib import Path
import numpy as np
from stage4.control import ARMS, MODEL_ARMS, H, Delay, decide, bounded, retreat, LIMIT
from stage4.common import TASKS,digest

GPU=threading.Lock()
ENV_SEED=1000

def run_episode(env,policy,world,folder,task,init,seed,arm,stress=False):
    start=time.perf_counter()
    first=env.reset(init=init,task=task,seed=ENV_SEED)
    assert first["task"]==TASKS[task]
    obs=first
    initial_hash=hashlib.sha256(b"".join(first[k].tobytes() for k in ("image","image2","state"))).hexdigest()
    states=[first["state"]]; actions=[]; requested=[]; rewards=[]; terminals=[]
    queries=[]; forecasts=[]; horizons=[]; times=[]; retry_steps=[]; model_times=[]
    qimages=[]; query_commands=[]
    closed=0;terminal=False;success=False;prior_gap=None
    delay=Delay(stress)
    def advance(proposed):
        nonlocal obs,closed,terminal,success
        t=len(actions)
        commands=proposed[:LIMIT-t]
        issued=delay.apply(commands,t)
        result=env.chunk(issued,sparse=True)
        obs,reward,terminal,info=result[-1]
        n=info["step"]-t
        assert 0<n<=len(commands) and (terminal or n==len(commands))
        assert n==len(info["state_history"])==len(info["reward_history"])
        states.extend(np.asarray(info["state_history"],dtype=np.float32))
        rewards.extend(info["reward_history"])
        terminals.extend([False]*(n-1)+[terminal])
        requested.extend(commands[:n])
        actions.extend(issued[:n])
        for g in commands[:n,6]:closed=closed+1 if g>0 else 0
        if not np.array_equal(obs["state"],states[-1]):raise ValueError("state history")
        success=bool(info["is_success"])
        if len(actions)>=LIMIT and not terminal:raise RuntimeError("timeout")
    while not terminal:
        t=len(actions);queries.append(t)
        qimages.append(np.stack([obs["image"],obs["image2"]]))
        # Common random numbers at corresponding absolute control times.
        with GPU:
            now=time.perf_counter()
            plan=bounded(policy.query(obs,seed+task*1000000+init*10000+t))
            before=time.perf_counter()
            f=world(obs,plan,task) if arm in MODEL_ARMS else np.zeros((4,6),np.float32)
            end=time.perf_counter()
        times.append(round((end-now)*1000,4));model_times.append(round((end-before)*1000,4))
        query_commands.append(plan)
        forecasts.append(f)
        n,retry=decide(arm,obs["state"],plan,f,closed,t,len(retry_steps),prior_gap)
        prior_gap=None if retry or arm not in MODEL_ARMS else float(f[H.index(n),3])
        if retry:
            # Retreat is bounded and consumes actual steps, with no simulator reset.
            retry_steps.append(t)
            for j in range(10):
                advance(retreat(obs["state"],first["state"],j))
                if terminal or (j>=5 and np.linalg.norm(obs["state"][:3]-first["state"][:3])<.018):break
            horizons.append(len(actions)-t)
        else:
            horizons.append(n)
            advance(plan[:n])
    duration=time.perf_counter()-start
    identity=dict(seed=int(seed),task=int(task),init=int(init),arm=arm,success=success)
    trace=folder/"traces"/f"t{task}_i{init}_s{seed}_{arm}.npz"
    tmp=trace.with_suffix(".tmp.npz")
    np.savez(tmp,**identity,action=np.array(actions,np.float32),requested=np.array(requested,np.float32),
           state=np.array(states,np.float32),reward=np.array(rewards,np.float32),done=np.array(terminals,bool),
           initial1=first["image"],initial2=first["image2"],query_steps=np.asarray(queries,np.int64),
           horizons=np.asarray(horizons,np.int64),forecasts=np.array(forecasts,np.float32),
           retry_steps=np.array(retry_steps,np.int64),plans=np.array(query_commands,np.float32),
           query_rgb=np.array(qimages,np.uint8))
    tmp.replace(trace)
    return dict(**identity,initial_hash=initial_hash,steps=len(actions),queries=len(queries),
                latencies_ms=times,model_ms=model_times,risk_checks=len(queries) if arm in MODEL_ARMS else 0,
                retries=len(retry_steps),retry_steps=retry_steps,seconds=duration,video=None,
                stress=stress,first_delayed=delay.first,trace=trace.relative_to(folder).as_posix(),trace_sha256=digest(trace))
