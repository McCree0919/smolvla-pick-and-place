"""Lock the candidate, simulator assets, comparison arms and policy weights."""
from stage4.common import ROOT,read,digest
from stage6c.draw import sha,encoded
from stage7.env import offline
from stage7.verify_bank import PROOF,_check_samples,_ranges
from stage7.execute import SPEC,LOCK,ARMS,BASE
from stage7.archive import _install
from stage7.score import _protocol

METHODS={
    'fixed':'Stage 6C fixed guarded 42 mm and original downstream control',
    'direct':'Image displacement only with otherwise identical fixed control',
    'script':'Image displacement and centered transfer, no predicted offset',
    'prior':'Mean counterfactual outcomes without context, same menu and transfer',
    'grasp':'Learned grasp with unchanged original downstream control',
    'transport':'Stage 6C fixed grasp, learned transfer offset only',
    'shuffle':'Frozen predictions reassigned cyclically by three actions',
    'full':'Action-conditioned grasp and predicted gripper to object displacement during transfer',
}
DRIVERS=('__init__','archive','audit','collect','control','env','execute','fit','freeze',
         'objects','options','platform_task','policy7','scenes','score','stats','trial',
         'verify_bank','visual','worker7','world')

def inspect_inputs():
    if tuple(METHODS)!=ARMS:raise ValueError('unregistered arm')
    protocol=_protocol(read(SPEC))
    initial=read(PROOF)
    _check_samples(initial['samples'],_ranges(protocol))
    if initial['samples_sha256']!=sha(encoded(initial['samples'])) or initial['resets_per_sample']!=2:
        raise ValueError('incomplete double resets')
    files=dict(initial['sources'])
    if initial['bank_sha256']!=files['runs/stage7/rep1/manifest.json']:raise ValueError('wrong bank')
    legacy=read(ROOT/'stage6c/candidate.json')
    for k,h in legacy['files'].items():
        if k.startswith(('stage4/','stage5/','sim/','data/','stage6/')) or k in ('policy.py','inference.py','runs/stage5/target.npz'):
            if files.setdefault(k,h)!=h:raise ValueError(k)
    for item in legacy['policies'].values():files[item['path']]=item['sha256']
    fit=read(BASE/'fit.json')
    for k,h in {**fit['collector'],**fit['sources']}.items():
        if files.setdefault(k,h)!=h:raise ValueError(k)
    # Optional lower-memory development path: verify every plan receipt and
    # the five already collected branch records that establish byte parity.
    if (BASE/'plans/schedule.json').exists():
        schedule=read(BASE/'plans/schedule.json')
        parity=read(BASE/'plans/parity.json')
        recorded=read(BASE/'plans/replayed.json')
        if len(recorded)!=200 or parity['schedule']!=digest(BASE/'plans/schedule.json'):
            raise ValueError('incorrect cache provenance')
        if set(parity['cases'])!={f't{i}_i{i}.json' for i in range(5)}:raise ValueError('parity cases')
        for case,h in parity['cases'].items():
            if h!=fit['files'][case] or digest(BASE/'plans/parity'/case)!=h:raise ValueError('branch mismatch')
        for name,h in schedule.items():
            if files.setdefault(name,h)!=h:raise ValueError(name)
        for case,h in recorded.items():
            if case not in fit['files'] or digest(BASE/'plans'/case)!=h:raise ValueError('plan mismatch')
        for name in ('schedule','parity','replayed'):
            files['runs/stage7/plans/'+name+'.json']=digest(BASE/'plans'/(name+'.json'))
    files['runs/stage7/model.npz']=fit['model_sha256']
    if len(fit['files'])!=400 or len(fit['train_rows'])+len(fit['validation_rows'])+len(fit['skips'])!=400:
        raise ValueError('incomplete grid')
    for k,h in fit['files'].items():
        if digest(BASE/'branches'/k)!=h:raise ValueError('developer sample mismatch')
    if any(i>=32 for _,i in fit['train_rows']) or any(not 32<=i<=39 for _,i in fit['validation_rows']):
        raise ValueError('training split leakage')
    for k in [*('stage7/'+d+'.py' for d in DRIVERS),
              'stage7/protocol.json','stage6c/candidate.json','runs/stage7/initial.json',
              'runs/stage7/fit.json','runs/stage7/pilot/setup.json','runs/stage7/pilot/audit.json',
              'runs/stage7/pilot/results.json','runs/stage5/target.npz','stage6/options.py',
              'stage5/confirm.py','stage4/predict.py','policy.py','inference.py']:
        if k not in files:files[k]=digest(ROOT/k)
    for k,h in files.items():
        if digest(ROOT/k)!=h:raise ValueError('input mismatch: '+k)
    pilot=read(BASE/'pilot/audit.json')
    if not pilot['ok'] or pilot['cases']!=160:raise ValueError('incomplete pilot')
    return dict(files=files,arms=METHODS,policies=legacy['policies'],protocol_sha256=digest(SPEC),
                scope='Stage 7, replication 1. Native paired comparison. Transfer panels are exploratory.')

def verify_lock():
    if inspect_inputs()!=read(LOCK):raise ValueError('changed candidate or experiment')
    return digest(LOCK)

def main():
    offline()
    if LOCK.exists():raise FileExistsError(LOCK)
    if (BASE/'confirm').exists():raise RuntimeError('confirmation directory already exists')
    _install(LOCK,encoded(inspect_inputs()))
    print('frozen',verify_lock(),flush=True)
if __name__=='__main__':main()
