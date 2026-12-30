"""Bounded candidate moves for a held object nearing the basket."""
import numpy as np
from stage5.control import gap,repeat

# Center estimated by rounding the median end-effector position in old successes.
CENTER=np.array([.0,.25],np.float32)
# Target translation, clearance, speed. Option zero delegates to SmolVLA.
PATHS=((0.,0.,0.,0.),(0.,0.,.284,.57),(0.,.007,.318,.71),(-.013,.002,.310,.60),(.013,-.005,.304,.58))

def near(history,commands):
    if len(commands)<45 or len(commands)>225:return False
    s=history[-1]
    return bool(.202<s[2]<.40 and np.linalg.norm(s[:2]-CENTER)<.170
              and all(u[6]>0 for u in commands[-6:]) and all(.007<gap(h)<.035 for h in history[-4:]))

def place(which,history,issue):
    """One bounded option. A partial closure loss cancels translational motion."""
    if not 1<=which<len(PATHS):raise ValueError(which)
    dx,dy,clear,speed=PATHS[which]
    xy=CENTER+np.array([dx,dy],np.float32)
    # Recenter at height. Suppress lateral motion if already resting on a rim.
    for j in range(10):
        s=history[-1]
        if not .007<gap(s)<.035:return
        if np.linalg.norm(s[:2]-xy)<.010 and s[2]>=clear-.017:break
        err=np.r_[xy-s[:2],clear-s[2]]
        if s[2]<.256 and np.linalg.norm(err[:2])>.022:err[:2]=0
        if issue(repeat(np.clip(err/.069,-speed,speed),1,3)):return
    for j in range(8):
        s=history[-1]
        if not .007<gap(s)<.035 or np.linalg.norm(s[:2]-xy)>.041:return
        if s[2]<.193:break
        err=np.r_[xy-s[:2],.178-s[2]]
        if issue(repeat(np.clip(err/.069,-.58,.58),1,3)):return
    s=history[-1]
    if s[2]<.211 and np.linalg.norm(s[:2]-xy)<.030:issue(repeat([0,0,0],-1,8))
