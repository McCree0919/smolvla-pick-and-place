"""Physical integrity checks on frozen banks, without querying the policy.

Accept the entire bank, or fail closed. No filtering for task difficulty.
"""
import argparse, gc, sys
from pathlib import Path
from stage6c.draw import load_starts, check, ROOT, TASKS, encoded, sha
import numpy as np

def postwarm(before, after, solved):
    if solved or after.shape != before.shape or not np.isfinite(after).all():
        raise ValueError('Invalid or solved scene after warmup')
    q = after[10:59].reshape(7,7)
    if np.min(q[:,2]) < -.12 or not np.allclose(np.linalg.norm(q[:,3:],axis=1), 1., atol=1.e-5):
        raise ValueError('Invalid pose after warmup')
    distance = np.linalg.norm(q[:,:3]-before[10:59].reshape(7,7)[:,:3],axis=1)
    if np.max(distance) > .12:
        raise ValueError('Object displaced > 12cm in warmup')
    return float(np.max(distance))

def check_task(folder,task):
    import multi_worker
    scene = multi_worker.Scene(task,1000)
    try:
        scene.starts = load_starts(folder, task)
        samples = []
        for idx,x in enumerate(scene.starts):
            for attempt in (0,1):
                info, pixels = scene.reset(idx)
                vec = np.asarray(info['state'],np.float32)
                state = scene.env.get_sim_state()
                if not np.isfinite(vec).all() or len(pixels) != 2*256*256*3:
                    raise ValueError('Bad observation')
                vmax = postwarm(x,state,scene.env.check_success())
                stamp = dict(task=task,init=idx,initial_hash=sha(pixels+vec.tobytes()),
                         warm_state_sha256=sha(state.tobytes()),max_displacement_m=vmax)
                if attempt and samples[-1]!=stamp:
                    raise ValueError(f'Unstable replay at task {task} init {idx}')
                if not attempt:
                    samples.append(stamp)
        return samples
    finally:
        scene.env.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bank',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    sys.path.insert(0,str(ROOT/'sim'))
    check(args.bank,redraw=False)
    manifest=sha((args.bank/'manifest.json').read_bytes())
    samples=[]
    for task in TASKS:
        records=check_task(args.bank,task)
        print('task',task,'pairs',len(records),'max warmup displacement',max(r['max_displacement_m'] for r in records),flush=True)
        samples.extend(records)
        gc.collect()
    if manifest!=sha((args.bank/'manifest.json').read_bytes()):
        raise ValueError('Bank changed during replay')
    if len(set(r['initial_hash'] for r in samples))!=len(samples):
        raise ValueError('Duplicate initial observations')
    proof=encoded(dict(bank_sha256=manifest,samples=samples))
    if args.out.exists():
        if args.out.read_bytes()!=proof:
            raise ValueError('Existing record differs')
    else:
        with args.out.open('xb') as f:f.write(proof)
    print('PASS',len(samples),'pairs of independent resets')
if __name__=='__main__':main()
