"""Closed-loop motion options. Zero reproduces the Stage 5 proportional controller.
The caller is responsible for enforcing the common 50/280-step limits.
"""
import numpy as np
from stage5.control import repeat, gap, Control

# lift clearance (mm), additional approach height (mm), protect prelift.
# First two options share identical trajectories up to the lift decision.
OPTIONS=((0,0,False),(0,0,True),(42,0,True),(77,0,True),(54,9,True),(20,-7,True))
N=len(OPTIONS)

def align(option,target,history,issue,events,now,inspect=lambda *args:None):
    clearance,height,protect=OPTIONS[option]
    goal=target.copy()
    goal[2]+=height/1000
    events.append(['align',now()])
    for j in range(9):
        s=history[-1];error=goal-s[:3]
        xy=np.linalg.norm(error[:2])
        if j>=1 and xy<.008 and abs(error[2])<.006:break
        desired=goal.copy()
        desired[2]+=min(.07,max(0,xy-.012))
        if clearance and j<3 and (j==0 or xy>.014):
            desired[2]=max(desired[2],goal[2]+clearance/1000)
        u=(desired-s[:3])/.043
        if issue(repeat(u,-1,3)):return
    events.append(['close',now()])
    inspect("close")
    for j in range(9):
        u=(goal-history[-1][:3])/.055
        if issue(repeat(np.clip(u,-.13,.13),1,3)):return
        if gap(history[-1])<.037:break
    if j>1:events.append(['wait',3*(j-1)])
    if issue(repeat([0,0,0],1,6)):return
    inspect("prelift")
    if protect and gap(history[-1])>.034:
        events.append(['settle',now()])
        for _ in range(6):
            if issue(repeat([0,0,0],1,3)):return
            if gap(history[-1])<.032:break
        if issue(repeat([0,0,0],1,4)):return
    if gap(history[-1])>.0065:
        issue(repeat([0,0,.55],1,6))

class Controller(Control):
    """Take over only the first grasp. All other branches delegate to the old heuristic."""
    def __init__(self,target,choose):
        super().__init__('heuristic',target,None)
        self.choose=choose
        self.option=None

    def execute(self,plan,history,commands,retries,issue):
        t=len(commands)
        if not self.used and t>=20 and np.any(plan[:20,6]>0):
            # Verbatim retry priority (unusual before first intervention).
            if retries==0 and t<=185 and len(commands)>=8 and all(a[6]>=0 for a in commands[-8:]) and gap(history[-1])<.0065:
                return super().execute(plan,history,commands,retries,issue)
            self.option=int(self.choose(self.target,history))
            self.used=True
            align(self.option,self.target,history,issue,self.events,lambda:len(commands))
            return False
        return super().execute(plan,history,commands,retries,issue)

