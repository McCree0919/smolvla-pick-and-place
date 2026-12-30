"""Lock a single conditional replication before evaluating any new start."""
from stage4.common import ROOT,read,digest,save
from stage6c.decision import LOCK,RUN,SPEC
from stage6c.recheck import PORTABLE,PREVIOUS,check_bank
from stage6c.draw import check
from stage6c.statistics_c import _design

def main():
    if LOCK.exists():raise FileExistsError(LOCK)
    if (RUN/'reference').exists() or (RUN/'challenge').exists():
        raise RuntimeError('The confirmation bank has already been used')
    if not read(ROOT/'stage6b/evidence/audit.json')['ok'] or read(ROOT/'stage6b/evidence/results.json')['stability']['passed']:
        raise RuntimeError('Independent replication is contingent on a failed Stage 6B primary test')
    _design(RUN,SPEC)
    check(RUN/'independent',False)
    check_bank(RUN,ROOT)
    if read(RUN/'independent/protocol.json')['master_seed']!=read(SPEC)['generation']['seed']:
        raise ValueError('wrong native sample')
    previous=read(ROOT/'stage6b/candidate.json')
    sources={k:v for k,v in previous['files'].items() if not k.startswith('runs/') or k in PREVIOUS}
    if any(digest(ROOT/k)!=v for k,v in sources.items()):raise ValueError('earlier implementation drift')
    sources.update({n:digest(ROOT/n) for n in PORTABLE})
    for name in ('stage6c/protocol.json','stage6b/candidate.json','stage6/evidence/fit.json','stage6c/__init__.py'):
        sources[name]=digest(ROOT/name)
    for m in ('fit','follow','dynamics','decision','experiment','bank','bank_worker','consistent','native',
              'draw','statistics_c','recheck','freeze'):
        name='stage6c/'+m+'.py'
        sources[name]=digest(ROOT/name)
    fit=read(RUN/'fit.json')
    assert len(fit['files'])==280 and fit['model_sha256']==sources['runs/stage6c/model.npz']
    for name,sha in fit['files'].items():
        if digest(RUN/'probe'/name)!=sha:raise ValueError(name)
    for name,sha in fit['source_manifest'].items():
        if sources[name]!=sha:raise ValueError(name)
    for p in previous['policies'].values():
        if digest(ROOT/p['path'])!=p['sha256']:raise ValueError('unrecognized weights')
    save(LOCK,dict(files=sources,policies=previous['policies'],arms=read(SPEC)['groups'],
         description='Long-horizon carry targets on historical action branches. Frozen Stage 6B placement. Independent native physical resets.'))
    print('locked',digest(LOCK))
if __name__=='__main__':main()
