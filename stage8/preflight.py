"""Validate unseen layouts by physical pose and two independent native resets."""
from stage4.common import ROOT,read,digest
from stage6c import draw
from stage7.verify_bank import _separate,_reset_twice,_custom
from stage7.scenes import starts
from stage7.archive import _install
from stage7c.bank import _history
from stage7c.execute import checked
from stage8.env import Env, offline
from stage6c.draw import encoded,sha

TASKS=(3,6,9,7)
SEEDS=(42,137)
ROWS=range(16)
BASE=ROOT/'runs/stage8'
BANK=BASE/'bank'
PROOF=BASE/'resets.json'
def validate():
    original,seen=checked()
    assert original=='0411773ca7b366411bfbc1b6a67627d1201502bfc514d07d2205002e36b9bd65'
    assert read(BANK/'protocol.json')==draw.protocol(980801,16)
    draw.check(BANK)
    old=ROOT/'runs/stage7c/bank'
    for t in TASKS:
        hist=_history(t)+[draw.load_starts(old,t)]+[starts(old,t,p) for p in ('object','random','platform')]
        _separate(t,draw.load_starts(BANK,t),hist,starts(BANK,t,'object'))
        (key,h),=_custom('object',t).items()
        src=ROOT/key
        dest=BASE/'custom/object'/src.name
        assert digest(src)==h
        _install(dest,src.read_bytes())
    prior=set(seen.values())
    for name in ('stage7','stage7b'):
        prior.update(r['initial_hash'] for r in read(ROOT/'runs'/name/'initial.json')['samples'])
    return prior
def prepare():
    offline()
    seen=validate()
    samples=[]
    with Env('object') as env:
        for t in TASKS:
            samples.extend(_reset_twice(env,'object',t,ROWS))
            print('Verified paired resets',t,len(samples),flush=True)
    hashes={r['initial_hash'] for r in samples}
    assert len(hashes)==64 and not hashes.intersection(seen)
    _install(PROOF,encoded(dict(samples=samples,sha256=sha(encoded(samples)),resets=2,
                           bank=digest(BANK/'manifest.json'))))
    print('Verified distinct layouts and reset images',len(hashes),flush=True)
if __name__=='__main__':prepare()
