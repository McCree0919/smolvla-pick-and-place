"""Training only. Branch the same pre-contact observation across grasp alternatives.

Use independent development rows 0..31 to fit and 32..39 for grouped validation.
Never train on the transfer suites, pilot rows 40..55 or any confirmation data.
"""
import time,sys,argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from stage4.common import ROOT,digest,read,save
from stage4.control import bounded, gap
from stage5.control import Control, repeat
from stage5.target import Target
from stage6.options import align
from stage7.env import Env,offline
from stage7.scenes import BASE,Actuator,disturbance
from stage7.options import candidates
from stage7.policy7 import build,MUTEX
from stage7.visual import measure

DEST=BASE/'branches'
MASTER=970710

def branch(env,prefix,goal,delay):
    obs=env.restore()
    if not np.array_equal(obs['state'],prefix[-1]):raise ValueError('restore drift')
    states=list(prefix)
    t=len(states)-1
    motor=Actuator(delay)
    events=[]
    terminal=False
    def now():return len(states)-1
    def send(a):
        nonlocal terminal
        if terminal:return True
        row=env.chunk(motor.apply(a,now()),images=False)[0]
        info=row[-1]
        states.extend(np.asarray(info['state_history'],np.float32))
        terminal=row[2]
        return terminal
    def issue(a):
        send(a[:50-(now()-t)])
        return terminal or now()-t>=50
    def sample():
        label=env.labels()
        return dict(t=now()-t,tool=states[-1].tolist(),xyz=label['xyz'],d=label['delta'],
                    contact=label['contact'],grasp=label['grasp'],terminal=bool(terminal))
    align(2,goal,states,issue,events,now)
    close=sample()
    for _ in range(8):
        s=states[-1]
        if s[2]>.30:break
        if send(repeat([0,0,np.clip((.32-s[2])/.071,.0,.70)],1,3)):break
    lifted=sample()
    for _ in range(17):
        s=states[-1]
        err=np.array([.0,.25,.313])-s[:3]
        if np.linalg.norm(err[:2])<.011:break
        if send(repeat(np.clip(err/.073,-.74,.74),1,3)):break
    carry=sample()
    for _ in range(8):
        s=states[-1]
        if s[2]<.165:break
        if send(repeat(np.clip((np.array([.0,.25,.149])-s[:3])/.07,-.56,.56),1,3)):break
    end=sample()
    return dict(close=close,lift=lifted,carry=carry,end=end,events=events)

def one(env,policy,target,task,i,seed):
    path=DEST/f't{task}_i{i}.json'
    if path.exists():
        record=read(path)
        if (record['task'],record['init'],record['seed'])!=(task,i,seed):raise ValueError('wrong prefix')
        return
    first=obs=env.reset(i,task)
    label=env.labels()
    goal=target(first['image'],task)
    visual=measure(first['image'],task,goal)
    ctrl=Control('heuristic',goal,None)
    hist=[first['state']]
    commands=[]
    done=False
    query=[]
    def issue(a):
        nonlocal obs,done
        obs,_,done,info=env.chunk(a)[0]
        hist.extend(np.asarray(info['state_history'],np.float32))
        commands.extend(a[:len(info['state_history'])])
        return done
    while not done:
        t=len(commands)
        with MUTEX:
            plan=bounded(policy.query(obs,seed+task*1000000+i*10000+t))
        query.append(t)
        if t>=20 and (plan[:20,6]>0).any():break
        if ctrl.execute(plan,hist,commands,0,issue):raise RuntimeError('unexpected retry before first grasp')
    info=dict(task=task,init=i,seed=seed,target=goal.tolist(),visual=visual.tolist(),
              initial=label['xyz'],context=np.asarray(hist[-5:]).tolist(),at=len(commands),query=query)
    if done or any(a[6]>0 for a in commands):
        save(path,dict(**info,skip='no unused close'))
        print('no prefix',task,i,flush=True)
        return
    if env.save()!=t:raise ValueError('snapshot clock')
    delay=disturbance(MASTER,task,i,'dev')[2]
    rows=[]
    seen={}
    for point in candidates(goal,visual):
        key=point.tobytes()
        if key not in seen:seen[key]=branch(env,hist,point,delay)
        rows.append(seen[key])
    save(path,dict(**info,delay=delay,physical=len(seen),branches=rows))
    print('prefix',task,i,t,'carry',''.join(str(int(b['carry']['contact'] and b['carry']['d'][2]>.04)) for b in rows),flush=True)

def main(workers,limit):
    if not 0<limit<=40:raise ValueError(limit)
    if read(BASE/'dev/protocol.json')['master_seed']!=MASTER:raise ValueError('wrong dev bank')
    DEST.mkdir(exist_ok=True)
    files=['stage7/'+k+'.py' for k in ('env','worker7','collect','policy7','visual','scenes','options')]
    files+=['runs/stage7/dev/manifest.json','runs/stage5/target.npz','stage6c/candidate.json']
    hashes={k:digest(ROOT/k) for k in files}
    file=DEST/'inputs.json'
    if file.exists() and read(file)!=hashes:raise ValueError('source drift')
    if not file.exists():save(file,hashes)
    policy=build(42)
    def run(tasks):
        with Env('dev','dev',True) as env:
            target=Target()
            for task in tasks:
                for i in range(limit):
                    one(env,policy,target,task,i,42)
    with ThreadPoolExecutor(workers) as pool:
        grid=[list(range(10))[j::workers] for j in range(workers)]
        list(pool.map(run,grid))
    print('complete',limit*10,'prefixes',flush=True)

if __name__=='__main__':
    offline()
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--limit',type=int,default=40)
    a=p.parse_args()
    main(a.workers,a.limit)
