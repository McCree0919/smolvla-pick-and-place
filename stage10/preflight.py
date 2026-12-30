"""Validate unseen layouts by physical pose and two independent native resets."""
from stage4.common import ROOT,read,digest
from stage6c import draw
from stage7.verify_bank import _separate,_reset_twice,_custom
from stage7.scenes import starts
from stage7.archive import _install
from stage7c.bank import _history
from stage7c.execute import checked
from stage10.env import Env, offline
from stage6c.draw import encoded,sha

TASKS=(1,8)
SEEDS=(42,137)
ROWS=range(32)
BASE=ROOT/'runs/stage10'
BANK=BASE/'bank'
PROOF=BASE/'resets.json'
def validate():
    original,seen=checked()
    assert original=='0411773ca7b366411bfbc1b6a67627d1201502bfc514d07d2205002e36b9bd65'
    assert read(BANK/'protocol.json')==draw.protocol(101001,80)
    draw.check(BANK)
    old=ROOT/'runs/stage7c/bank'
    eight=ROOT/'runs/stage8'
    assert digest(eight/'lock.json')=='804ee116861bb71a4be06576135bdb18bae37ecf1b723570b248f722476b7752'
    for file,h in read(eight/'lock.json')['files'].items():
        assert digest(ROOT/file)==h,file
    nine=ROOT/'runs/stage9'
    assert digest(nine/'lock.json')=='921f9aadcc4a56b0cc2d681420fe51fd8391d1424a205e2c5998409ba6af31ad'
    for file,h in read(nine/'lock.json')['files'].items():
        assert digest(ROOT/file)==h,file
    for t in range(10):
        hist=_history(t)+[draw.load_starts(old,t)]+[starts(old,t,p) for p in ('object','random','platform')]
        hist += [draw.load_starts(eight/'bank',t),starts(eight/'bank',t,'object')]
        hist += [draw.load_starts(nine/'bank',t),starts(nine/'bank',t,'object')]
        _separate(t,draw.load_starts(BANK,t),hist,starts(BANK,t,'object'))
        (key,h),=_custom('object',t).items()
        src=ROOT/key
        dest=BASE/'custom/object'/src.name
        assert digest(src)==h
        _install(dest,src.read_bytes())
    prior=set(seen.values())
    for name in ('stage7','stage7b'):
        prior.update(r['initial_hash'] for r in read(ROOT/'runs'/name/'initial.json')['samples'])
    prior.update(r['initial_hash'] for r in read(eight/'resets.json')['samples'])
    prior.update(r['initial_hash'] for r in read(nine/'resets.json')['samples'])
    return prior
def layouts():
    for p in ('object','clean','delay'):
        for t in range(10):
            yield p,t,range(0 if t in TASKS else 32,64) if p=='object' else range(64,80)
def validate_samples(samples,seen):
    assert [(r['panel'],r['task'],r['init']) for r in samples]==[(p,t,i) for p,t,rows in layouts() for i in rows]
    stamps={(r['panel'],r['task'],r['init']):r['initial_hash'] for r in samples}
    assert len(stamps)==704 and len(set(stamps.values()))==544 and not seen.intersection(stamps.values())
    for t in range(10):
        for i in range(64,80):
            assert stamps['clean',t,i]==stamps['delay',t,i]
def prepare():
    offline()
    seen=validate()
    samples=[]
    stamp=digest(BANK/'manifest.json')
    for panel in ('object','clean','delay'):
        with Env(panel) as env:
            for p,t,indices in layouts():
                if p!=panel: continue
                file=BASE/'reset-parts'/f'{p}-t{t}.json'
                part=read(file)['samples'] if file.exists() else _reset_twice(env,p,t,indices)
                _install(file,encoded(dict(samples=part,sha256=sha(encoded(part)),bank=stamp)))
                samples.extend(part)
                print('Verified paired resets',p,t,len(samples),flush=True)
    validate_samples(samples,seen)
    hashes={r['initial_hash'] for r in samples}
    _install(PROOF,encoded(dict(samples=samples,sha256=sha(encoded(samples)),resets=2,
                           bank=digest(BANK/'manifest.json'))))
    print('Verified distinct layouts and reset images',len(hashes),flush=True)
if __name__=='__main__':prepare()
