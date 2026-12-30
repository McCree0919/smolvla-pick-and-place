"""Local model predictive grasp correction, using only the two camera inputs and proprioception."""
import numpy as np
from stage4.control import decide, retreat, gap

def repeat(translation,grip,n,orientation=0.):
    a=np.zeros((n,7),np.float32)
    a[:,:3]=np.clip(translation,-.92,.92)
    a[:,3:6]=orientation
    a[:,6]=grip
    return a

class Control:
    def __init__(self,arm,target,model):
        self.arm=arm
        self.target=target
        self.model=model
        self.used=False
        self.waited=False
        self.events=[]

    def execute(self,plan,history,commands,retries,issue):
        """issue returns True at terminal. history and commands are updated after each subchunk."""
        t=len(commands)
        closed=0
        for v in reversed(commands):
            if v[6]<0:break
            closed+=1
        n,retry=decide('heuristic',history[-1],plan,None,closed,t,retries)
        if retry:
            for j in range(10):
                if issue(retreat(history[-1],history[0],j)):break
                if j>=5 and np.linalg.norm(history[-1][:3]-history[0][:3])<.018:break
            return True
        planned=np.flatnonzero(plan[:20,6]>0)
        if self.arm in ('guided','servo') and not self.used and t>=20 and len(planned):
            self.used=True
            self.events.append(['align',t])
            goal=self.target
            for j in range(9):
                s=history[-1];error=goal-s[:3]
                if j>=1 and np.linalg.norm(error[:2])<.008 and abs(error[2])<.006:break
                desired=goal.copy()
                desired[2]+=min(.07,max(0,np.linalg.norm(error[:2])-.012))
                direct=(desired-s[:3])/.043
                if self.arm=='guided':
                    predictive=self.model.control(history,desired)
                    u=.65*predictive+.35*direct
                else:u=direct
                if issue(repeat(u,-1,3)):return False
            self.events.append(['close',len(commands)])
            for j in range(9):
                u=(goal-history[-1][:3])/.055
                if issue(repeat(np.clip(u,-.13,.13),1,3)):return False
                if gap(history[-1])<.037:break
            if j>1:self.events.append(['wait',3*(j-1)])
            if issue(repeat([0,0,0],1,6)):return False
            if gap(history[-1])>.0065:
                issue(repeat([0,0,.55],1,6))
            return False
        if self.arm=='hold' and not self.waited:
            for j in range(n):
                closed=closed+1 if plan[j,6]>0 else 0
                if closed==4:
                    if issue(plan[:j+1]):return False
                    if gap(history[-1])>=.038:
                        self.waited=True
                        self.events.append(['wait',len(commands)])
                        for _ in range(8):
                            if issue(repeat([0,0,0],1,3)):return False
                            if gap(history[-1])<.037:break
                        issue(repeat([0,0,0],1,6))
                    elif j+1<n:issue(plan[j+1:n])
                    return False
        issue(plan[:n])
        return False
