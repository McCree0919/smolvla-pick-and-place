"""Action-conditional forecast of object motion while moving into the basket."""
from pathlib import Path
import numpy as np
from stage6b.paths import CENTER,PATHS
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/stage6b'
N=len(PATHS)
SCALE=np.array([.07,.07,.10,.04,1,1,.07,.07,.10,.04,1,1],np.float32)
ORIGIN=np.r_[CENTER,.14].astype(np.float32)

def encode(task,history,plan):
    h=np.array(history[-6:],np.float32)
    p=np.array(plan,np.float32)
    if h.shape!=(6,8) or p.shape!=(50,7) or not np.isfinite(p).all() or not np.isfinite(h).all():raise ValueError('history')
    q=h[-1]; v=(q[:3]-h[0,:3])/5
    d=q[:3]-ORIGIN
    # The open-loop projection is a feature, never a simulated or future observation.
    closed=p[:28,6]>0
    first=np.argmin(closed) if not closed.all() else 28
    xy=d[:2]+.011*p[:min(first,18),:2].sum(0)
    context=np.r_[d/.1,v/.009,(q[6]-q[7])/.060,q[3:6]-[np.pi,0,0],
                  abs(q[4:6]),xy/.045,abs(xy)/.05,np.linalg.norm(xy)/.05,
                  first/20,p[:18,:3].reshape(3,6,3).mean(1).ravel(),np.eye(10)[task]]
    rows=[]
    for j,(dx,dy,z,vmax) in enumerate(PATHS):
        rows.append(np.r_[context,np.eye(N)[j],dx/.014,dy/.010,(z-.30)/.045 if j else 0.,vmax])
    return np.clip(np.array(rows,np.float32),-4,4)

def forward(model,x):
    for i in range(4):
        x=x@model['w'+str(i)]+model['b'+str(i)]
        if i<3:x=x/(1+np.exp(np.clip(-x,-40,40)))
    return x

def utility(y):
    xy=np.minimum(1.5,np.linalg.norm(y[...,6:8],axis=-1))
    dz=np.clip(y[...,8],0.,1.5)
    off=np.clip(np.linalg.norm(y[...,:2],axis=-1),0.,1.5)
    # A terminal success outweighs minor residual errors. Opening just above
    # center can precede success, so also use predicted alignment and height.
    return .62*np.clip(y[...,11],0,1)-.29*xy-.21*dz-.055*off+.06*np.clip(y[...,5],0,1)

def rank(y):
    v=utility(y)
    scores=v.mean(0)-.20*v.std(0)
    if scores.shape!=(N,) or not np.isfinite(scores).all():raise ValueError('bad transport forecast')
    # Preserve the original policy if predicted gains are small.
    penalty=np.array([0,.180,.185,.200,.200])
    return int(np.argmax(scores-penalty)),scores

class Placement:
    def __init__(self,path=RUN/'model.npz'):
        with np.load(path,allow_pickle=False) as data:
            self.weights={k:data[k] for k in data.files}
    def predict(self,task,history,plan):
        return forward(self.weights,encode(task,history,plan))
    def choose(self,arm,task,history,plan):
        if arm in ('servo','grasp'):return 0
        if arm=='fixed':return 2
        if arm=='prior':return rank(self.weights['prior'][None])[0]
        if arm=='wam':return rank(self.predict(task,history,plan))[0]
        raise ValueError(arm)
