"""Offline checks. Use synthetic silhouettes and old native development traces only."""
import numpy as np
import cv2
from stage8.control import silhouette,guard_height,high_target
from stage4.common import ROOT,read,digest

def main():
    a=np.full((256,256,3),180,dtype=np.uint8)
    p=np.array([.05,-.10,.09])
    assert silhouette(a,p) is None and guard_height(.09,None)==.09
    short=dict(estimate_m=.04,pixels=16)
    assert guard_height(.08,short)==.012 and guard_height(.015,short)==.015
    assert not high_target(short)
    high=dict(estimate_m=.135,pixels=41)
    assert guard_height(.08,high)==.08 and high_target(high)
    P=ROOT/'runs/stage7c/pilot'
    total=guarded=low=0
    for t in range(10):
        for i in range(40,56):
            k=f't{t}_i{i}_s42'
            doc=read(P/'cases'/(k+'.json'));meta=doc['arms']['full']
            path=P/'traces'/(k+'.npz')
            assert digest(path)==doc['trace_sha256']
            with np.load(path,allow_pickle=False) as r:
                z=r[meta['owner']+'_ids'][0]
                start,end=r['offsets'][z:z+2]
                image=cv2.imdecode(r['frames'][start:end],cv2.IMREAD_UNCHANGED)[:256]
            shape=silhouette(image,meta['target'])
            zz=meta['decision']['goal'][2]
            guarded+=int(guard_height(zz,shape)!=zz)
            low+=int(guard_height(.090,shape)!=.090)
            total+=1
    assert (total,guarded,low)==(160,0,48)
    print('Native development observations',total,'original heights changed',guarded,'detected low profiles',low)
if __name__=='__main__':main()
