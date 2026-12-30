"""Unit checks and immutable historical replay; never open new scores."""
import numpy as np
from stage4.common import ROOT,read,digest
from stage7.archive import unpack
from stage7c.world import World
from stage5.target import Target
from stage10 import trial
from stage10.control import projection,eligible,limit_xy,CAP
from stage5.control import repeat

def main():
    assert not eligible(None,0.) and not eligible(.011,0.) and not eligible(.033,0.)
    assert eligible(.02,0.) and eligible(-.02,0.)
    assert projection(np.full((256,256,3),240,np.uint8),np.array([.02,-.1,.01])) is None
    assert CAP==.60
    seq=[repeat([0,0,.7],1,3),repeat([-.69,.74,.71],1,3),repeat([.4,-.1,-.56],1,3)]
    log={}
    x,y,z=list(limit_xy(seq,[0]*10,log))
    assert np.array_equal(x,seq[0]) and np.array_equal(z,seq[2]) and log=={'limited_at':9,'blocks':1}
    assert np.array_equal(y,repeat([-.60,.60,.71],1,3))
    assert np.array_equal(seq[1],repeat([-.69,.74,.71],1,3))
    base=ROOT/'runs/stage9/s9c-regression-990901'
    assert digest(base/'audit.json')=='928e959c0cc8cec92241f8e3474cb43b3299f330e5e75cb8ba16aebe53617805'
    receipts=read(base/'audit.json')['files']
    model,target=World(),Target()
    diff={k:[] for k in ('center','slow','both')}
    for t in (1,8):
        path=base/'object/place'
        markers=sorted((path/'cases').glob(f't{t}_*.json'))
        assert len(markers)==32
        for m in markers:
            doc=read(m);f=path/'traces'/(m.stem+'.npz')
            assert digest(m)==receipts['object/place/'+m.stem] and digest(f)==doc['trace_sha256']
            key=('object',t,doc['init'],doc['seed'],0)
            data=unpack(f)['place']
            for arm in diff:
                try:
                    rec,_=trial.play(arm,key,model,target,donor=data)
                    assert rec['success']==doc['arms']['place']['success']
                except trial.Mismatch:
                    diff[arm].append(m.stem)
    assert len(diff['center'])==32 and diff['center']==diff['both']
    assert 0<len(diff['slow'])<=32 and all(name.startswith('t1_') for names in diff.values() for name in names)
    print('Synthetic and historical replay passed. Differences on 64 previous bread traces:',{k:len(v) for k,v in diff.items()},flush=True)
if __name__=='__main__':main()
