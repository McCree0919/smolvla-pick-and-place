"""Choose the grasp by forecasting motion and contact through a standard carry.

The forward architecture is held constant across the two grasp studies.
Training targets and the planning objective change. No simulator access here.
"""
import numpy as np
from stage4.common import ROOT
from stage6.world import World, FIXED, N
from stage6b.dynamics import Placement

RUN = ROOT/'runs/stage6c'
ABOVE = np.array([0,.25,.30],np.float32)
INSIDE = np.array([0,.25,.15],np.float32)
OUTPUTS = ('raised_dx','raised_dy','raised_dz','lateral_x','lateral_y',
           'carry_x','carry_y','carry_z','carry_gap','both_pads',
           'lower_x','lower_y','lower_z','end_gap','supported_or_placed','carried')
SCALE = np.array([.04,.04,.25,.05,.05, .07,.07,.10,.04,1,
                  .07,.07,.10,.04,1,1],np.float32)

def value(y):
    retain = np.clip(y[...,15],0,1)
    supported = np.clip(y[...,14],0,1)
    pads = np.clip(y[...,9],0,1)
    height = np.clip(y[...,2],0,1)
    carry_error = np.clip(np.linalg.norm(y[...,5:7],axis=-1),0,1.5)
    descent_error = np.clip(np.linalg.norm(y[...,10:12],axis=-1),0,1.5)
    return (.48*retain+.24*supported+.15*pads+.13*height
            -.070*carry_error-.080*descent_error)

def plan(prediction):
    if prediction.ndim!=4 or prediction.shape[1:]!=(N,2,len(OUTPUTS)) or not np.isfinite(prediction).all():
        raise ValueError('Expected ensemble forecasts for six actions in both actuator modes')
    v=value(prediction)
    # Each sample keeps both actuator alternatives together. No fault flag.
    robust=.65*v.mean(axis=-1)+.35*v.min(axis=-1)
    mean=robust.mean(0)
    gap=robust-robust[:,FIXED:FIXED+1]
    delta=mean-mean[FIXED]-.35*gap.std(axis=0)
    # Avoid changing from the 42 mm approach on near-ties.
    cost=np.full(N,.010)
    cost[FIXED]=0.
    return int(np.argmax(delta-cost)),delta

class Carry(World):
    def __init__(self,path=RUN/'model.npz'):
        super().__init__(path)
    def choices(self,task,target,history):
        pred=self.predict(task,target,history)
        opt,scores=plan(pred)
        prior=plan(self.prior[None])[0]
        return dict(servo=0,fixed=FIXED,prior=prior,grasp=opt,wam=opt),scores,pred

class Place(Placement):
    def choose(self,arm,task,history,plan):
        # Fixed means the same guarded grasp as 6A and no placement override.
        if arm=='fixed':return 0
        return super().choose(arm,task,history,plan)
