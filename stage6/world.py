"""Action-conditioned state transitions between grasp events, for local inference.

These are closed-loop options, not individual Cartesian commands. Each model
predicts both possible actuation responses. The controller always evaluates both
heads, independently of which condition the simulator happens to execute.
"""
from pathlib import Path
import numpy as np
from stage6.options import OPTIONS, N

RUN=Path(__file__).resolve().parents[1]/'runs/stage6'
OUTPUTS=('close_dx','close_dy','close_dz','close_t','pre_gap',
         'handoff_dx','handoff_dy','handoff_dz','handoff_gap','handoff_contact',
         'probe_dx','probe_dy','probe_dz','probe_gap','probe_contact','retained')
# Model outputs use these natural units, meters or steps.
SCALE=np.array([.02,.02,.03,27,.04,.04,.04,.045,.04,1,.04,.04,.09,.04,1,1],np.float32)
FIXED=2

def features(task,target,history):
    """Only deployment observations. Never supply a layout, seed or fault ID."""
    h=np.asarray(history[-4:],np.float32)
    if h.shape!=(4,8) or not np.isfinite(h).all():raise ValueError('expected four proprioceptive samples')
    g=np.asarray(target,np.float32)
    s=h[-1]
    d=s[:3]-g;v=(s[:3]-h[0,:3])/3.
    r=np.linalg.norm(d[:2])
    angle=2*np.arctan2(s[4],s[3])
    axes=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    hand=axes@d[:2]
    lateral=abs(hand[1])
    # Kinematic features measure exposure to side contact along a straight descent.
    x=np.r_[d/.06, v/.01, s[3:6]-[np.pi,0.,0.],g/.15, r/.06,hand/.05,
            lateral/.04, (d[2]-r)/.05, lateral/max(.02,d[2]),abs(s[4]),abs(s[5]),
            np.eye(10)[task]*.55]
    result=[]
    for k,(clear,dz,guarded) in enumerate(OPTIONS):
        vertical=max(d[2],clear*.001)
        result.append(np.r_[x,clear/70,dz/10,int(guarded),np.eye(N)[k]*.45,
                          (vertical-r)/.06,lateral/max(.02,vertical),
                          (dz*.001+g[2])/.10])
    return np.clip(np.asarray(result,dtype=np.float32),-4,4)

def forward(values,x):
    """Identical SiLU MLP at inference, using only NumPy for the small ensemble."""
    for layer in range(4):
        x=x@values[f'w{layer}']+values[f'b{layer}']
        if layer<3:x=x/(1.+np.exp(np.clip(-x,-40.,40.)))
    return x.reshape(-1,N,2,len(OUTPUTS))

def utility(pred):
    # Penalize contact-induced offsets, empty lift and sideways displacement.
    # All forecasts are computed before the first alignment action.
    z=np.clip(pred[...,12],0.,1.)
    detect=np.clip(pred[...,15],0.,1.)
    offset=np.clip(np.linalg.norm(pred[...,:3],axis=-1),0,1.)
    slip=np.clip(np.linalg.norm(pred[...,10:12],axis=-1),0,1.)
    return .42*detect+.30*z+.10*np.clip(pred[...,14],0,1)-.14*offset-.04*slip

def score(pred):
    v=utility(pred)
    # Robust to both possible conditions, with a small penalty on ensemble disagreement.
    v=.6*v.mean(-1)+.4*v.min(-1)
    return v.mean(0)-.18*v.std(0)

class World:
    def __init__(self,path=RUN/'model.npz'):
        with np.load(path,allow_pickle=False) as z:
            self.weights={k:z[k] for k in z.files}
        self.prior=self.weights['prior']
    def predict(self,task,target,history):
        x=features(task,target,history)
        pred=forward(self.weights,x)
        if not np.isfinite(pred).all():raise ValueError('nonfinite forecast')
        return pred
    def choices(self,task,target,history):
        pred=self.predict(task,target,history)
        scores=score(pred)
        prior=score(self.prior[None])
        return {'servo':0,'fixed':FIXED,'prior':select(prior),'wam':select(scores)},scores,pred

def select(scores):
    # A change to the descent must earn a margin over the minimally modified
    # trajectory. Low late finger response is checked with proprioception only.
    if np.shape(scores)!=(N,) or not np.isfinite(scores).all():raise ValueError('invalid candidate scores')
    penalties=np.array([0.006,0.,.038,.050,.056,.056])
    return int(np.argmax(scores-penalties))
