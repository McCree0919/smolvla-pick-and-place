"""Action-conditioned object motion in the moving gripper frame.

One network sees a *physical displacement*, never a candidate index. Equal
displacements yield equal predictions, even when the vision guard falls back.
Inputs contain no simulator geometry, task number, success label or fault mode.
"""
import numpy as np
from stage7.options import candidates,N
from stage7.scenes import BASE

FIELDS=('attached_x','attached_y','attached_z','support','pads','gap','height')
PHASES=('close','lift','carry','end')
SCALE=np.array([.025,.025,.055,1.,1.,.04,.30],np.float32)

def inputs(target,visual,history):
    v=np.asarray(visual,dtype=np.float32)
    h=np.asarray(history[-5:],dtype=np.float32)
    goal=np.asarray(target,np.float32)
    if v.shape!=(8,) or h.shape!=(5,8) or goal.shape!=(3,) or not all(np.isfinite(x).all() for x in (v,h,goal)):
        raise ValueError('bad camera or state features')
    menu=candidates(goal,v)
    center=menu[1]
    s=h[-1]
    # Express the physical candidate relative to the new image estimate,
    # then describe motion needed to reach it from the current hand pose.
    rel=(menu-center)/np.array([.012,.012,.009])
    reach=(menu-s[:3])/np.array([.05,.05,.13])
    context=np.r_[center/[.15,.25,.1],v[:2]/.025,v[2:5],v[5]*5,v[6:],(s[:3]-h[0,:3])/.035,
                  (s[3:6]-[np.pi,0,0])/.22,(s[6]-s[7])/.08]
    x=np.column_stack([np.tile(context,(N,1)),reach,rel,abs(rel),rel[:,:2]**2,rel[:,0]*rel[:,1]])
    return np.clip(x,-4,4).astype(np.float32)

def forward(weights,x):
    if x.ndim!=2 or x.shape[0]!=N or not np.isfinite(x).all():raise ValueError('invalid action grid')
    for j in range(4):
        x=x@weights[f'w{j}']+weights[f'b{j}']
        if j!=3:x=x/(1+np.exp(np.clip(-x,-40,40)))
    return x.reshape(-1,N,len(PHASES),len(FIELDS))

def utility(y):
    if y.ndim!=4 or y.shape[1:]!=(N,4,7) or not np.isfinite(y).all():raise ValueError('broken forecast')
    close,lift,carry,end=(y[:,:,j] for j in range(4))
    def prob(a):return np.clip(a,0,1)
    def miss(a):return np.minimum(1.5,np.linalg.norm(a[...,:2],axis=-1))
    # Predict contact, off-centre holding and low-clearance slip separately.
    return (.12*prob(lift[...,3])+.34*prob(carry[...,3])+.22*prob(end[...,3])+
            .11*prob(carry[...,4])+.07*prob(carry[...,6])+.04*prob(close[...,3])
            -.110*miss(carry)-.065*miss(end)-.025*miss(lift)
            -.030*miss(carry-lift))

def rank(y):
    u=utility(y)
    delta=u-u[:,:1]
    safe=delta.mean(0)-.32*delta.std(0)
    safe[1:]-=.009
    return int(np.argmax(safe)),safe

class World:
    def __init__(self,path=BASE/'model.npz'):
        with np.load(path,allow_pickle=False) as store:
            self.w={k:store[k] for k in store.files}
        self.prior=self.w['prior'][None]
    def predict(self,target,visual,history):
        return forward(self.w,inputs(target,visual,history))
