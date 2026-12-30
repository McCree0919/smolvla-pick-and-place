"""Only change the vertical setpoint if a high, narrow grasp stalls above the basket."""
import numpy as np
from stage5.control import gap,repeat
from stage6b.paths import CENTER
from stage7.control import trajectory as baseline
from stage8.control import Adaptive, high_target

RISE=.048
PAUSE=3

def stalled(history,center,z,blocks):
    if blocks<4:return False
    recent=history[-13::3]  # five observations spanning four complete feedback blocks
    return (len(recent)==5 and all(.0065<gap(s)<.020 and .210<s[2]<.280 and s[2]>z+.05
                                    and np.linalg.norm(s[:2]-center)<.027 for s in recent)
            and all(abs(float(a[2])-float(b[2]))<.004 for a,b in zip(recent,recent[1:])))

def placement(offset,history,high,delay,log):
    """Receding feedback for a centered carry. A lost grasp cancels the option.

    Each yield contains a new physical block. The driver splits a block exactly
    at the query boundary and keeps the remaining commands for the next call.
    """
    if not high:
        yield from baseline(offset,history)
        return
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
    log['base_z']=z
    for block in range(11):
        s=history[-1]
        if not ok() or np.linalg.norm(s[:2]-center)>.032:return
        if 'stall' not in log and stalled(history,center,z,block):
            # Unload vertically inside the original 11-block budget. Same XY servo,
            # grip, gain, and 12 mm stopping tolerance, now approaching Z from below.
            z=float(s[2])+RISE
            log.update(z=z,stall=len(history)-1,observed=float(s[2]),
                       gap=gap(s),xy=float(np.linalg.norm(s[:2]-center)))
        if 'stall' in log:
            if abs(s[2]-z)<=.012:break
        elif s[2]<z+.012:break
        err=np.r_[center,z]-s[:3]
        yield repeat(np.clip(err/.070,-.56,.56),1,3)
    def ready():
        return ok() and np.linalg.norm(history[-1][:2]-center)<.027 and history[-1][2]<z+.032
    if ready():
        if delay and 'stall' in log:
            # Timing ablation: postpone opening by exactly one three-step feedback block.
            log['pause']=len(history)-1
            yield repeat([0,0,0],1,PAUSE)
            if not ready():return
        log.update(open=len(history)-1,open_z=float(history[-1][2]))
        yield repeat([0,0,0],-1,9)

class Placement(Adaptive):
    def __init__(self,arm,world,target,visual,image):
        if arm not in ('place','release'):raise ValueError(arm)
        super().__init__('path',world,target,visual,image)
        self.delay=arm=='release'
        self.place_log={}

    def execute(self,plan,history,commands,retries,issue):
        if self.used and self.offset is not None and self.move is None:
            self.move=placement(self.offset,history,high_target(self.shape),self.delay,self.place_log)
        return super().execute(plan,history,commands,retries,issue)
