"""Development diagnostic only. Exact Stage 8 prefixes; no Stage 9 layouts or model queries."""
from stage8.env import Env,offline
from stage5.control import repeat,gap
from stage7.archive import unpack
from stage6b.paths import CENTER
from stage4.common import ROOT,read,digest
import numpy as np
def run(e,t,i,s,h):
    base=ROOT/'runs/stage8/s8b-approach-980801/path'
    name=f't{t}_i{i}_s{s}'
    marker=read(base/'cases'/(name+'.json'))
    f=base/'traces'/(name+'.npz')
    assert digest(f)==marker['trace_sha256']
    a=unpack(f)['path']
    center=CENTER-np.asarray(marker['arms']['path']['decision']['offset'][:2],np.float32)
    obs=e.reset(i,t)
    start=next(int(u) for u in range(130,len(a['action'])-1) if (a['requested'][u-12:u,2]<-.55).all() and a['state'][u,2]>.21 and max(abs(np.diff(a['state'][u-12:u+1:3,2])))<.004)
    for n in range(0,start,48):
        obs,_,term,info=e.chunk(a['action'][n:min(n+48,start)],images=False)[0]
    x=obs['state']
    assert np.array_equal(x,a['state'][start])
    z=min(.330,float(x[2])+h)
    j=0
    while abs(x[2]-z)>.012 and j<4 and .0065<gap(x)<.037:
        obs,_,term,info=e.chunk(repeat(np.clip((np.r_[center,z]-x[:3])/.070,-.56,.56),1,3),images=False)[0]
        x=obs['state'];j+=1
        if term:break
    pos=(x[:3]*1000).round().astype(int).tolist()
    if not term:
        obs,_,term,info=e.chunk(repeat([0,0,0],-1,24),images=False)[0]
    print(name,int(h*1000),start,pos,j,info['step'],info['is_success'],flush=True)
if __name__=='__main__':
    offline()
    with Env('object') as e:
        for t,i,s in ((7,1,42),(7,11,137),(7,13,42),(7,1,137),(7,11,42),(7,13,137),(9,12,42)):
            for h in (.040,.064,.080):
                run(e,t,i,s,h)
