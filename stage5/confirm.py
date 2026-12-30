"""Execute the registered four arms. Policy memoization never skips any physics step."""
import argparse
import hashlib
from unittest.mock import patch
import numpy as np
import torch
from stage4.common import ROOT,read,save
from stage5 import runner

class Cached:
    def __init__(self,policy):
        self.policy=policy
        self.hits=self.misses=0
        self.plans={}
    def validate(self):
        # The next checkpoint may have been loaded in place. Never share predictions across seeds.
        self.plans.clear()
        return self.policy.validate()
    def query(self,obs,seed):
        # This call runs under the inference lock in stage5.rollout.
        key=hashlib.sha256()
        for field in ("image","image2","state"):
            key.update(obs[field].tobytes())
        identifier=(key.digest(),obs["task"],int(seed))
        if identifier in self.plans:
            self.hits+=1
            return self.plans[identifier].copy()
        self.misses+=1
        result=self.policy.query(obs,seed)
        self.plans[identifier]=np.array(result,copy=True)
        return result

def main(workers):
    spec=read(ROOT/"stage5/protocol.json")
    folder=runner.DEST/spec["name"]
    first=spec["seeds"][0]
    torch.manual_seed(101)
    net=runner.exp.build(str(runner.exp.modelpath(first).parent))
    policy=Cached(runner.exp.FastPolicy(net))
    with patch.object(runner,"CODE",runner.CODE+["stage5/confirm.py"]):
        runner.run(net,policy,folder,spec,workers,True,first)
    save(folder/"cache_last_invocation.json",dict(hits=policy.hits,misses=policy.misses))
    print("completed",policy.hits,policy.misses,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    main(p.parse_args().workers)
