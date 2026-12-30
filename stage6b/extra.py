"""Counterfactual placement labels on a fixed subset of the previous study only."""
from stage6b.sample import FOLDER,one,Libero,save,digest,ROOT,read
from stage6.evaluate import load_log
from stage6.decision import trace
def main():
    records=[]
    for split in ('final','stress'):
        rows=load_log(split,True)
        if len(rows)!=200:raise ValueError('Need all earlier test outcomes first')
        for r in rows.values():
            if not r['success'] or r['init']==10:
                records.append((r,trace(split,r)))
    hashes={n:digest(ROOT/n) for n in ('stage6b/extra.py','stage6b/protocol.json')}
    dest=FOLDER/'extra.json'
    if dest.exists() and read(dest)!=hashes:raise ValueError('different training selection')
    save(dest,hashes)
    with Libero(training=True,headless=True) as env:
        for r,path in sorted(records,key=lambda x:x[0]['task']):
            one(env,r,path)
    print('Previous study selection',len(records),flush=True)
if __name__=='__main__':main()
