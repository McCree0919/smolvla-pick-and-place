"""Offline attribution of archived Stage 9 C trajectories. Never imported by a policy."""
import sys, io, csv, json, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'sim'),str(ROOT)]
from stage6.offline import guard
sys.addaudithook(guard)
from stage6 import fast_sim_worker as fast
import numpy as np
from stage7.objects import target_name
from stage7.archive import unpack,_install
from stage9 import worker
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())

def diagnose(channel):
    base=ROOT/'runs/stage9/s9c-regression-990901'
    assert sha(base/'audit.json')=='928e959c0cc8cec92241f8e3474cb43b3299f330e5e75cb8ba16aebe53617805'
    receipts=read(base/'audit.json')['files']
    out=ROOT/'runs/stage10/diagnosis'
    for t in (1,8):
        scene=fast.Scene(t,1000,False,False)
        try:
            for i in ((24,27,29,31) if t==1 else (24,29)):
                for seed in (42,137):
                    tag=f't{t}_i{i}_s{seed}'
                    m=base/'object/place/cases'/(tag+'.json')
                    f=base/'object/place/traces'/(tag+'.npz')
                    assert sha(m)==receipts['object/place/'+tag]
                    doc=read(m)
                    assert doc['trace_sha256']==sha(f)
                    trace=unpack(f)['place']
                    scene.reset(i,False)
                    core=scene.env.env
                    name=target_name(t)
                    body=core.obj_body_id[name]
                    obj=core.objects_dict[name]
                    gg=scene.env.robots[0].gripper.important_geoms
                    table=[]
                    for u in range(len(trace['action'])+1):
                        if u:
                            scene.chunk(trace['action'][u-1:u])
                            assert scene.reward==trace['reward'][u-1] and scene.finished==trace['done'][u-1]
                        assert np.array_equal(np.asarray(scene.state,np.float32),trace['state'][u]),(tag,u)
                        if u in trace['queries']:
                            k=list(trace['queries']).index(u)
                            assert scene.observe(True)[1]==trace['rgb'][k].tobytes(),(tag,u,'rgb')
                        sim=scene.env.sim
                        xyz=sim.data.body_xpos[body].copy()
                        ori=sim.data.body_xquat[body].copy()
                        fields={'step':u}
                        for lab,coords in [('obj',xyz),('hand',trace['state'][u,:3])]:
                            fields.update({lab+'_'+k:float(v)*1000 for k,v in zip('xyz',coords)})
                        fields.update({'q'+k:float(v) for k,v in zip('wxyz',ori)})
                        fields['gap_mm']=float(trace['state'][u,6]-trace['state'][u,7])*500
                        for side in ('left','right'):
                            for part in ('fingerpad','finger'):
                                k=side+'_'+part
                                fields[k]=int(core.check_contact(gg[k],obj.contact_geoms))
                        table.append(fields)
                    buf=io.StringIO(newline='')
                    w=csv.DictWriter(buf,fieldnames=list(table[0]),lineterminator='\n')
                    w.writeheader();w.writerows(table)
                    _install(out/(tag+'.csv'),buf.getvalue().encode())
                    print(tag,'steps',len(table)-1,'peak lift',round(max(q['obj_z'] for q in table)-table[0]['obj_z'],1),flush=True)
        finally:scene.env.close()

if __name__=='__main__':
    fast.serve=diagnose
    sys.argv=[sys.argv[0],'object']
    worker.main()
