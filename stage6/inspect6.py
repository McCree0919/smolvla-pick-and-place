"""Supplement the registered audit with independent timing and physical reuse checks."""
from collections import Counter
import json
import numpy as np
from stage6.decision import trace,FOLDER,opening,load
from stage6.statistics6 import read_logs
from stage4.common import save

def main():
    rows,_=read_logs(FOLDER)
    counts=Counter()
    for key,r in rows.items():
        if r.get('reuse'): continue
        d=load(trace(key[0],r))
        k=opening(d)
        if k is None:raise ValueError('No alignment query')
        t=int(d['query_steps'][k])
        if t!=dict(r['events'])['align'] or any(i<=t for i in r['retry_steps']):
            raise ValueError('Unexpected pre-grasp retry')
        counts['timing_checked']+=1
        counts['physical_requested']+=r['steps']
    save(FOLDER/'timing.json',dict(counts))
    print(counts)
if __name__=='__main__':main()
