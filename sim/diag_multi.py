import numpy as np,time,hashlib
from multi_client import Libero, TASKS
def diff(tag,a,b):
    print(tag,[(k,np.array_equal(a[k],b[k]),float(np.abs(a[k].astype(np.float64)-b[k]).max())) for k in ['state','image','image2']],flush=True)
with Libero() as e:
    rng=np.random.default_rng(23)
    acts=rng.uniform(-.4,.4,(15,7))
    acts[:,6]=1
    a=e.reset(0,hard=True)
    b=e.chunk(acts)[-1][0]
    print('reference',a['state'],b['state'],flush=True)
    t=time.monotonic()
    c=e.reset(0)
    print('soft reset took',time.monotonic()-t,flush=True)
    diff('init',a,c)
    d=e.chunk(acts,sparse=True)[-1][0]
    diff('sparse',b,d)
    f=e.reset(1,task=0)
    print(f['task'],flush=True)
    g=e.reset(0,task=6)
    diff('switch',a,g)
