"""Deterministic protocols. Simulator-only coordinates never enter policy observations."""
from pathlib import Path
import numpy as np
from stage4.common import ROOT, TASKS
from stage6c.draw import load_starts
BASE=ROOT/'runs/stage7'
NATIVE=('clean','delay')
PANELS=(*NATIVE,'random','object','platform')
def language(panel,task):
    if panel=='object':
        from stage7.objects import TASKS as names
    elif panel=='platform':
        from stage7.platform_task import TASKS as names
    elif panel in (*NATIVE,'random','dev'): names=TASKS
    else: raise ValueError(panel)
    return names[task]

def disturbance(master,task,init,panel):
    if panel=='dev':
        if init%4==0: return (0.,0.,(init//4%2)*14)
    elif panel!='random':
        if panel not in PANELS:raise ValueError(panel)
        return 0.,0.,14 if panel=='delay' else 0
    # Uniform area in a disk, independent of the native draw and close delay.
    g=np.random.default_rng(np.random.SeedSequence([master,task,init,717]))
    angle=g.uniform(0,2*np.pi)
    radius=.032*np.sqrt(g.uniform())
    return float(radius*np.cos(angle)), float(radius*np.sin(angle)),int(g.integers(0,19))

def starts(bank,task,panel):
    import json
    x=load_starts(bank,task).copy()
    master=json.loads((bank/'protocol.json').read_bytes())['master_seed']
    if panel in ('dev','random'):
        for i,row in enumerate(x):
            row[10:12]+=disturbance(master,task,i,panel)[:2]
    elif panel in ('object','platform'):
        if panel=='object':from stage7.objects import adapt
        else:from stage7.platform_task import adapt
        x=adapt(task,x)
    elif panel not in NATIVE:raise ValueError(panel)
    return x

class Actuator:
    """Delay one first-close window, preserving the control-step budget."""
    def __init__(self,steps):
        if not isinstance(steps,int) or not 0<=steps<=18:raise ValueError(steps)
        self.steps=steps
        self.first=None
    def apply(self,commands,t):
        out=commands.copy()
        close=np.flatnonzero(out[:,6]>0)
        if self.first is None and len(close) and self.steps:self.first=int(close[0])+t
        if self.first is not None:
            k=t+np.arange(len(out))
            out[(k>=self.first)&(k<self.first+self.steps),6]=-1
        return out
