"""Lock model, inputs and rules before unblinding. Does not read any Stage 6 outcome."""
from stage4.common import ROOT,save,read,digest
from stage6b.decision import LOCK,SPEC
from stage6.world import OPTIONS,FIXED
from stage6b.dynamics import RUN,PATHS
from stage6b.statistics_b import STARTS

def main():
    if LOCK.exists():raise FileExistsError(LOCK)
    modules=('paths','controller','decision','dynamics','evaluate','trial','reference',
             'offline','fit','sample','extra','statistics_b','audit','freeze')
    inherited=read(ROOT/'stage6/candidate.json')['files']
    files=['stage6b/'+n+'.py' for n in modules]+['stage6b/protocol.json','runs/stage6b/fit.json',
           'runs/stage6b/model.npz','stage6/candidate.json']
    inputs={f:digest(ROOT/f) for f in files}
    for f,v in inherited.items():
        if f!='runs/stage6/fit.json':
            if digest(ROOT/f)!=v:raise ValueError(f)
            inputs[f]=v
    fit=read(RUN/'fit.json')
    assert fit['model_sha256']==inputs['runs/stage6b/model.npz']
    assert len(fit['files'])>=280
    for name,sha in fit['files'].items():
        assert digest(RUN/'transit'/name)==sha and int(name.split('_')[2][1:]) not in STARTS
    for f,v in fit['source_manifest'].items():assert inputs[f]==v
    checkpoints={}
    for seed in read(SPEC)['seeds']:
        p=ROOT/f'runs/stage4/multi/s{seed}/step-3000/model.safetensors'
        sha=digest(p)
        if sha!=read(p.parent/'training.json')['sha256']:raise ValueError('unknown weights')
        checkpoints[str(seed)]=dict(path=p.relative_to(ROOT).as_posix(),sha256=sha)
    save(LOCK,dict(files=inputs,policies=checkpoints,placement_options=PATHS,option_parameters=OPTIONS,fixed=FIXED,
        arms=dict(servo='Stage 5 unmodified',fixed='Constant guarded clearance option',
            prior='Same utility and costs using population mean outcomes for each option',
            grasp='Frozen Stage 6A grasp ensemble only',wam='Grasp and basket approach action-conditioned object dynamics'),
        controls='A new simulation is required at the first diverging request. Identical actions may use an existing paired trace only with exact causal replay. No ordering based on successes. No privileged input.'))
    print('locked',digest(LOCK))
if __name__=='__main__':main()
