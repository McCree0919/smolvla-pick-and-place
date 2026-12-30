"""Bind the *existing* paired evaluator to a new model, scene bank and protocol.

Run in a separate process for each step. Context managers restore all old
bindings on exit. The full harness is included in the frozen source inventory.
"""
import sys, os, runpy
from contextlib import contextmanager
from unittest.mock import patch
from stage4.common import ROOT,read,save,digest
from stage6c import decision as d, statistics_c as stats
from stage6c.bank import Libero, offline
from stage6c.recheck import check_bank
from stage6b import evaluate as evaluator
from sim import multi_client

def reference():
    import torch
    from stage5 import runner
    from stage5.confirm import Cached
    from stage6c.draw import check
    check(d.RUN/'independent',False)
    check_bank(d.RUN,ROOT)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or '5080' not in torch.cuda.get_device_name():
        raise RuntimeError('Expected one local 5080')
    spec=read(d.SPEC)
    spec['arms']=['servo']
    dest=d.RUN/'reference'
    dest.mkdir(exist_ok=True)
    tag=dict(protocol=digest(d.SPEC),bank=digest(d.RUN/'initial.json'))
    stamp=dest/'bank.json'
    if stamp.exists() and read(stamp)!=tag:raise ValueError('different bank')
    save(stamp,tag)
    torch.manual_seed(101)
    seed=spec['seeds'][0]
    net=runner.exp.build(str(runner.exp.modelpath(seed).parent))
    policy=Cached(runner.exp.FastPolicy(net))
    extra=['stage6c/'+n for n in ('protocol.json','bank.py','bank_worker.py','experiment.py','consistent.py','draw.py')]
    with patch.object(runner.exp,'Libero',Libero),patch.object(runner.exp,'CODE',runner.exp.CODE+extra):
        runner.run(net,policy,dest,spec,1,False,seed)
    save(dest/'queries.json',dict(cache_hits=policy.hits,misses=policy.misses))

@contextmanager
def study():
    from stage6b import audit as auditor
    common = {k:getattr(d,k) for k in ('SPEC','FOLDER','LOCK','reference','trace','frozen','Decisions')}
    with patch.multiple(evaluator,**common), patch.object(multi_client,'Libero',Libero), \
         patch.multiple(auditor,**common,read_logs=stats.read_logs,analyze=stats.analyze,csv_bytes=stats.csv_bytes):
        yield evaluator.main,auditor.audit

def run(step):
    if step=='fit':
        from stage6c.fit import main
        return main()
    if step=='reference':return reference()
    if step not in ('evaluate','audit'):raise ValueError(step)
    d.frozen()
    initial=check_bank(d.RUN,ROOT)
    if read(d.RUN/'reference/bank.json')!=dict(protocol=digest(d.SPEC),bank=digest(d.RUN/'initial.json')):
        raise ValueError('different reference grid')
    with study() as (evaluate,audit):
        for split in stats.CONDITIONS:
            refs=evaluator.load_log(split,True)
            if len(refs)!=480:raise ValueError('missing baseline')
            if any(initial[k[:2]]!=row['initial_hash'] for k,row in refs.items()):
                raise ValueError('reference scene drift')
        if step=='evaluate':return evaluate()
        rows,_=stats.read_logs(d.FOLDER)
        if any(initial[key[1:3]]!=row['initial_hash'] for key,row in rows.items()):
            raise ValueError('scene drift')
        audit()

if __name__=='__main__':
    for key in ('HF_HUB_OFFLINE','HF_HUB_DISABLE_TELEMETRY','DISABLE_TELEMETRY','DO_NOT_TRACK',
                'TORCH_COMPILE_DISABLE','DISTUTILS_USE_SDK','VSCMD_SKIP_SENDTELEMETRY'):
        os.environ[key]='1'
    os.environ['USE_HUB_KERNELS']='NO'
    sys.addaudithook(offline)
    run(sys.argv[1])
