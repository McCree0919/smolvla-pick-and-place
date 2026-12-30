"""Lock model, inputs and rules before unblinding. Does not read any Stage 6 outcome."""
from stage4.common import ROOT,save,read,digest
from stage6.decision import LOCK,SPEC
from stage6.world import RUN,OPTIONS,FIXED
from stage6.statistics6 import STARTS

def main():
    if LOCK.exists():raise FileExistsError(LOCK)
    modules=('collect','options','decision','fast_sim','fast_sim_worker','evaluate','trial','reference',
             'offline','fit','world','statistics6','audit','freeze')
    files=['stage6/'+n+'.py' for n in modules]+['stage6/protocol.json','runs/stage6/fit.json',
           'runs/stage6/model.npz','runs/stage5/target.npz','stage5/target.py','stage5/control.py',
           'stage5/confirm.py','stage5/runner.py','stage5/rollout.py','stage5/stats.py','stage4/predict.py',
           'stage4/common.py','stage4/control.py','stage4/experiment.py','stage4/audit.py',
           'sim/client.py','sim/multi_worker.py','sim/multi_client.py','sim/worker.py','policy.py','inference.py']
    inputs={f:digest(ROOT/f) for f in files}
    fit=read(RUN/'fit.json')
    assert fit['model_sha256']==inputs['runs/stage6/model.npz']
    assert len(fit['source_files'])==280
    for name,sha in fit['source_files'].items():
        assert digest(RUN/'training'/name)==sha and int(name.split('_')[1][1:]) not in STARTS
    for f,v in fit['source_manifest'].items():assert inputs[f]==v
    checkpoints={}
    for seed in read(SPEC)['seeds']:
        p=ROOT/f'runs/stage4/multi/s{seed}/step-3000/model.safetensors'
        sha=digest(p)
        if sha!=read(p.parent/'training.json')['sha256']:raise ValueError('unknown weights')
        checkpoints[str(seed)]=dict(path=p.relative_to(ROOT).as_posix(),sha256=sha)
    save(LOCK,dict(files=inputs,policies=checkpoints,option_parameters=OPTIONS,fixed=FIXED,
        arms=dict(servo='Stage 5 unmodified',fixed='Constant guarded clearance option',
            prior='Same utility and costs using population mean outcomes for each option',
            wam='Ensemble event dynamics forecast for each option under both possible actuation responses'),
        controls='A new simulation is required at the first diverging request. Identical actions may use an existing paired trace only with exact causal replay. No ordering based on successes. No privileged input.'))
    print('locked',digest(LOCK))
if __name__=='__main__':main()
