"""Stage 5 rollout loop, with action selection deferred to the first grasp."""
import hashlib,json,time,threading
from pathlib import Path
import numpy as np
from stage4.control import Delay, bounded, LIMIT
from stage6b.controller import Transport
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
    terminal=False;success=False
    delay=Delay(stress)
    raw=[];blocks=[]
    tic=time.perf_counter()
    target=world.target(first["image"],task)
    choice={}
    def choose(goal,history):
        choice.update(world.propose(task,goal,history))
        return choice['choices'][arm]
    ctrl=Transport(target,choose,world.placement,task,arm)
    target_ms=(time.perf_counter()-tic)*1000
    def advance(proposed):
        nonlocal obs,terminal,success
        t=len(actions)
        commands=proposed[:min(LIMIT-t,50-(t-queries[-1]))]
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
        if not np.array_equal(obs["state"],states[-1]):raise ValueError("state history")
        success=bool(info["is_success"])
        if len(actions)>=LIMIT and not terminal:raise RuntimeError("timeout")
        blocks.append(len(actions))
        return terminal or len(actions)-queries[-1]>=50
    while not terminal:
        t=len(actions);queries.append(t)
        qimages.append(np.stack([obs["image"],obs["image2"]]))
        # Common random numbers at corresponding absolute control times.
        with GPU:
            now=time.perf_counter()
            plan=bounded(policy.query(obs,seed+task*1000000+init*10000+t))
            before=time.perf_counter()
        times.append(round((before-now)*1000,4))
        now=time.perf_counter()
        raw.append(plan)
        retry=ctrl.execute(plan,states,requested,len(retry_steps),advance)
        model_times.append(round((time.perf_counter()-now)*1000,4))
        if retry:retry_steps.append(t)
        n=len(actions)-t
        assert 1<=n<=50
        executed=plan.copy()
        executed[:n]=np.asarray(requested[t:])
        query_commands.append(executed)
        forecasts.append(np.zeros((4,6),np.float32))
        horizons.append(n)
    duration=time.perf_counter()-start
    identity=dict(seed=int(seed),task=int(task),init=int(init),arm=arm,success=success)
    trace=folder/"traces"/f"t{task}_i{init}_s{seed}_{arm}.npz"
    tmp=trace.with_suffix(".tmp.npz")
    np.savez(tmp,**identity,raw_plans=np.array(raw),blocks=np.array(blocks),target=np.asarray(target),action=np.array(actions,np.float32),requested=np.array(requested,np.float32),
           state=np.array(states,np.float32),reward=np.array(rewards,np.float32),done=np.array(terminals,bool),
           initial1=first["image"],initial2=first["image2"],query_steps=np.asarray(queries,np.int64),
           horizons=np.asarray(horizons,np.int64),forecasts=np.array(forecasts,np.float32),
           retry_steps=np.array(retry_steps,np.int64),plans=np.array(query_commands,np.float32),
           query_rgb=np.array(qimages,np.uint8))
    tmp.replace(trace)
    return dict(**identity,option=ctrl.option,motion=ctrl.motion,initial_hash=initial_hash,steps=len(actions),queries=len(queries),
                latencies_ms=times,feedback_with_sim_ms=model_times,model_ms=[0.]*len(model_times),risk_checks=len(ctrl.events),events=ctrl.events,target_ms=target_ms,
                retries=len(retry_steps),retry_steps=retry_steps,seconds=duration,video=None,
                stress=stress,first_delayed=delay.first,trace=trace.relative_to(folder).as_posix(),trace_sha256=digest(trace))
