"""Render audited LIBERO trajectories without running the policy or feeding back extra views.

Run from an experiment archive using the simulator interpreter. Each stage uses
its original worker in a separate process. See docs/demo/README.md.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

CLIPS = {
    8: [
        ('lemon_before','s8a-height-980801','base',3,1,42),
        ('lemon_after','s8a-height-980801','height',3,1,42),
        ('box_before','s8a-height-980801','height',9,1,42),
        ('box_after','s8b-approach-980801','path',9,1,42),
    ],
    9: [
        ('rim_before','s9a-height-990901','path',9,4,137),
        ('rim_after','s9a-height-990901','place',9,4,137),
        ('rim_limit','s9a-height-990901','place',7,5,42),
    ],
    10: [
        ('bread_before','s10c-regression-101001','place',1,37,137),
        ('bread_after','s10c-regression-101001','center',1,37,137),
        ('can','s10c-regression-101001','center',0,32,42),
        ('bottle','s10c-regression-101001','center',2,32,42),
        ('lemon','s10c-regression-101001','center',3,32,42),
        ('cereal','s10c-regression-101001','center',9,32,42),
    ],
}

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def read(f):
    return json.loads(f.read_bytes())

def write_image(f,rgb):
    # Preserve the LIBERO RGB orientation. JPEG is only the movie intermediate.
    if not cv2.imwrite(str(f),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,96]):
        raise IOError(f)

def view(scene,w,h,name,az=145,dist=1.08,el=-32,target=(0,0,.14)):
    sim=scene.env.sim
    ctx=sim._render_context_offscreen
    if w>ctx.con.offWidth or h>ctx.con.offHeight:
        raise ValueError((w,h,ctx.con.offWidth,ctx.con.offHeight))
    view=mujoco.MjrRect(0,0,w,h)
    if name=='free':
        cam=mujoco.MjvCamera()
        cam.type=mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:]=target
        cam.azimuth=az
        cam.distance=dist
        cam.elevation=el
        mujoco.mjv_updateScene(ctx.model._model,ctx.data._data,ctx.vopt,ctx.pert,cam,
                               mujoco.mjtCatBit.mjCAT_ALL,ctx.scn)
        geom=ctx.scn
    elif scene.steps==0:
        return sim.render(width=w,height=h,camera_name=name)[::-1,::-1]
    else:
        geom=scene.cameras.scenes[name]
    mujoco.mjr_render(view,geom,ctx.con)
    pixels=ctx.read_pixels(w,h)
    return pixels[::-1] if name=='free' else pixels[::-1,::-1]

def record(channel):
    load_root=ROOT/'runs'/f'stage{args.stage}'
    for label,study,arm,t,i,s in CLIPS[args.stage]:
        if args.only and label not in args.only:continue
        source=load_root/study
        audit=read(source/'audit.json')
        key=f't{t}_i{i}_s{s}'
        folder=arm if args.stage==8 else 'object/'+arm
        marker=source/folder/'cases'/(key+'.json')
        trace=source/folder/'traces'/(key+'.npz')
        assert audit['ok'] and audit['lock']==sha(load_root/'lock.json')
        assert sha(marker)==audit['files'][folder+'/'+key]
        doc=read(marker)
        assert sha(trace)==doc['trace_sha256'] and doc['lock']==audit['lock']
        path=args.out/label
        path.mkdir(exist_ok=True,parents=True)
        data=unpack(trace)[arm]
        result=doc['arms'][arm]
        scene=fast.Scene(t,1000,False,False)
        try:
            scene.reset(i,False)
            ctx=scene.env.sim._render_context_offscreen
            print(label, 'buffer',ctx.con.offWidth,ctx.con.offHeight,'steps',result['steps'],flush=True)
            if ctx.con.offWidth<1600 or ctx.con.offHeight<1024:
                ctx.update_offscreen_size(max(1600,ctx.con.offWidth),max(1024,ctx.con.offHeight))
            for u in range(len(data['action'])+1):
                if u:
                    scene.chunk(data['action'][u-1:u])
                    assert scene.reward==data['reward'][u-1] and scene.finished==data['done'][u-1]
                assert np.array_equal(np.asarray(scene.state,np.float32),data['state'][u]),(key,u)
                if u in data['queries']:
                    k=list(data['queries']).index(u)
                    assert scene.observe(True)[1]==data['rgb'][k].tobytes(),(key,u,'rgb')
                if args.preview:
                    if u==86:
                        for a in (40,110,145,180,215,240,310):
                            write_image(path/f'angle{a}.jpg',view(scene,720,405,'free',a))
                        for name in ('agentview','robot0_eye_in_hand'):
                            write_image(path/(name+'.jpg'),view(scene,448,448,name))
                else:
                    write_image(path/f'{u:03}.jpg',view(scene,960,960,'agentview'))
                    if label in ('bread_after','bread_before','bottle','cereal','rim_after'):
                        write_image(path/f'w{u:03}.jpg',view(scene,512,512,'robot0_eye_in_hand'))
                    if label in ('bottle','cereal'):
                        write_image(path/f'h{u:03}.jpg',view(scene,1600,900,'free',
                            156+23*u/len(data['action']),1.12,-30,(-.03,-.252,.17)))
            assert result['success']==bool(data['reward'][-1])
            meta=dict(label=label,stage=args.stage,study=study,arm=arm,task=t,init=i,seed=s,
                      marker_sha256=sha(marker),trace_sha256=sha(trace),initial_hash=doc['initial_hash'],
                      steps=result['steps'],success=result['success'],events=result['events'],
                      queries=data['queries'].tolist(),verified_states=len(data['state']))
            if not args.preview:
                np.savez(path/'telemetry.npz',state=data['state'],action=data['action'])
                (path/'clip.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
            print('Verified',label,meta['steps'],len(meta['queries']),flush=True)
        finally:
            scene.env.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--stage',required=True,type=int,choices=tuple(CLIPS))
    parser.add_argument('--only',nargs='*')
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    ROOT=Path.cwd()
    sys.path[:0]=[str(ROOT/'sim'),str(ROOT)]
    from stage6.offline import guard
    sys.addaudithook(guard)
    from stage6 import fast_sim_worker as fast
    from stage7.archive import unpack
    import cv2,numpy as np,mujoco
    worker=importlib.import_module(f'stage{args.stage}.worker')
    fast.serve=record
    sys.argv=[sys.argv[0],'object']
    worker.main()
