"""Shared 42 mm approach, different source of action selection.

No simulation imports, state queries, task id, latency flag or reward are
available to the learned decision functions. They receive only robot sensors
and the shared initial-camera estimate. All transfers consume real commands.
"""
import numpy as np
from stage5.control import repeat,gap
from stage6.options import Controller
from stage6b.paths import CENTER
from stage7.world import rank,SCALE
from stage7.options import candidates

ARMS=('fixed','direct','script','prior','grasp','transport','shuffle','full')
def predict(arm,world,target,visual,history):
    if arm not in ARMS:raise ValueError(arm)
    grid=candidates(target,visual)
    rec={'at':len(history)-1}
    if arm in ('fixed','direct','script'):
        pick=int(arm!='fixed')
        transfer=np.zeros(3,np.float32) if arm=='script' else None
    else:
        if arm=='prior':
            y=world.prior
        else:
            y=world.predict(target,visual,history)
        if arm=='shuffle':y=np.roll(y,3,axis=1)
        pick,scores=rank(y)
        if arm=='transport':pick=0
        pred=y.mean(0)
        # Predict object position relative to the hand during and after
        # transit. Limit recentering to avoid gross extrapolation.
        rel=(.65*pred[pick,2,:3]+.35*pred[pick,3,:3])*SCALE[:3]
        transfer=np.clip(rel,[-.018,-.018,-.055],[.018,.018,.018]).astype(np.float32)
        if arm=='grasp':transfer=None
        rec.update(forecast=pred.tolist(),scores=scores.tolist())
    rec.update(index=pick,goal=grid[pick].tolist(),offset=None if transfer is None else transfer.tolist())
    return grid[pick],transfer,rec

def trajectory(offset,history):
    """Receding feedback for a centered carry. A lost grasp cancels the option.

    Each yield contains a new physical block. The driver splits a block exactly
    at the query boundary and keeps the remaining commands for the next call.
    """
    def ok():return .0065 < gap(history[-1]) < .037
    if not ok():return
    center=CENTER-offset[:2]
    for _ in range(8):
        s=history[-1]
        if not ok():return
        if s[2]>.30:break
        yield repeat([0,0,np.clip((.32-s[2])/.071,.0,.70)],1,3)
    if history[-1][2]<.254:return
    for _ in range(17):
        if not ok():return
        err=np.r_[center,.313]-history[-1][:3]
        if np.linalg.norm(err[:2])<.011:break
        yield repeat(np.clip(err/.073,-.74,.74),1,3)
    # Aim to center the object itself. If the low command would hit a
    # rim while still travelling, abandon this action and re-query the VLA.
    z=float(np.clip(.106-offset[2],.101,.164))
    for _ in range(11):
        if not ok() or np.linalg.norm(history[-1][:2]-center)>.032:return
        if history[-1][2]<z+.012:break
        err=np.r_[center,z]-history[-1][:3]
        yield repeat(np.clip(err/.070,-.56,.56),1,3)
    if ok() and np.linalg.norm(history[-1][:2]-center)<.027 and history[-1][2]<z+.032:
        yield repeat([0,0,0],-1,9)

class Choose(Controller):
    def __init__(self,arm,world,target,visual):
        if arm not in ARMS:raise ValueError(arm)
        self.variant=arm
        self.world=world
        self.visual=visual
        self.move=None
        self.remaining=None
        self.decision=None
        self.offset=None
        super().__init__(target,self.grasp)

    def grasp(self,target,history):
        goal,self.offset,self.decision=predict(self.variant,self.world,target,self.visual,history)
        self.target=goal
        return 2

    def execute(self,plan,history,commands,retries,issue):
        t=len(commands)
        if self.used and self.offset is not None:
            if self.move is None:
                self.move=trajectory(self.offset,history)
            while True:
                if self.remaining is None:
                    self.remaining=next(self.move,None)
                if self.remaining is None:
                    self.offset=None
                    break
                if not self.events or self.events[-1][0]!='carry':
                    self.events.append(['carry',len(commands)])
                before=len(commands)
                stop=issue(self.remaining)
                self.remaining=self.remaining[len(commands)-before:]
                if not len(self.remaining):self.remaining=None
                if stop:return False
            if len(commands)>t:return False
        return super().execute(plan,history,commands,retries,issue)
