"""Run the *unchanged* stage 5 baseline in isolation, keeping outcomes blinded."""
import torch
from stage4.common import ROOT, read, save
from stage5 import runner
from stage5.confirm import Cached

def main():
    spec=read(ROOT/"stage6b/protocol.json")
    spec["arms"]=["servo"]
    cache=ROOT/"runs/stage6b/reference"
    torch.manual_seed(101)
    seed=spec["seeds"][0]
    net=runner.exp.build(str(runner.exp.modelpath(seed).parent))
    policy=Cached(runner.exp.FastPolicy(net))
    runner.run(net,policy,cache,spec,1,False,seed)
    save(cache/"queries.json",dict(cache_hits=policy.hits,misses=policy.misses))

if __name__=="__main__":
    main()
