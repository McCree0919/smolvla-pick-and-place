"""Synthetic unit tests and complete replay check on historical Stage 8 cases only."""
import numpy as np
from stage4.common import ROOT,read,digest
from stage7.archive import unpack
from stage7c.world import World
from stage5.target import Target
from stage6b.paths import CENTER
from stage9 import trial
from stage9.control import placement,stalled,PAUSE,RISE

def sample(z=.255,g=.015,dx=0.):
    return np.array([dx,.250,z,0,0,0,g,-g],np.float32)
def simulated(delay):
    log={};hist=[sample(.31)];blocks=[]
    seq=placement(np.array([0.,0.,-.039],np.float32),hist,True,delay,log)
    for block in seq:
        blocks.append(block)
        if len(blocks)<=5: z=.255
        elif len(blocks)==6:z=.274
        else:z=.294
        hist.extend([sample(z)]*len(block))
    return log,np.vstack(blocks)
def main():
    assert PAUSE==3 and RISE==.048
    hist=[sample()]*13
    assert stalled(hist,CENTER,.145,4) and not stalled(hist,CENTER,.145,3)
    for bad in (sample(.250),sample(g=.004),sample(g=.025),sample(dx=.030),sample(.16)):
        assert not stalled([bad]+hist[1:],CENTER,.145,4)
    a,x=simulated(False);b,y=simulated(True)
    assert a['stall']==b['stall']==15 and a['open']==b['pause']==21 and b['open']==24
    assert np.array_equal(x,np.vstack((y[:21],y[24:]))) and np.all(y[21:24,6]==1)
    assert np.all(x[15:21,2]>0) and np.all(x[21:,6]==-1)
    base=ROOT/'runs/stage8/s8b-approach-980801'
    previous=read(base/'audit.json')['files']
    model,target=World(),Target()
    changed=[]
    for m in sorted((base/'path/cases').glob('*.json')):
        assert digest(m)==previous['path/'+m.stem]
        doc=read(m)
        f=base/'path/traces'/(m.stem+'.npz')
        assert digest(f)==doc['trace_sha256']
        data=unpack(f)['path']
        key=('object',doc['task'],doc['init'],doc['seed'],0)
        try:
            trial.play('place',key,model,target,donor=data)
        except trial.Mismatch:
            changed.append(m.stem)
    expected={f't7_i{i}_s{s}' for i in (1,11,13) for s in (42,137)}|{'t9_i12_s42'}
    assert set(changed)==expected,changed
    assert len(list((base/'path/cases').glob('*.json')))==128
    print('Synthetic and historical checks passed. Changed on 7/128 old traces.',flush=True)

if __name__=='__main__':main()
