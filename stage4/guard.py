"""A prospective follow-up: give local regrasp a chance before commanding a global retreat."""
import numpy as np
from stage4.control import decide,MODEL_ARMS
from stage4.common import ROOT,read

def choose(arm,state,actions,forecast,closed_steps,elapsed,retries,prior_gap=None):
    if arm!="guarded":
        return decide(arm,state,actions,forecast,closed_steps,elapsed,retries,prior_gap)
    length,reset=decide("full",state,actions,forecast,closed_steps,elapsed,retries,prior_gap)
    if reset and forecasts_local_regrasp(state,actions,forecast):
        return 10,False
    return length,reset

def forecasts_local_regrasp(state,actions,forecast):
    return bool(np.sum(actions[:10,6]<0)>=5 and forecast[1,3]>=.017 and
                state[2]-forecast[2,2]>=.05)

def plan():
    registered=read(ROOT/"stage4/holdout.json")
    previous=read(ROOT/"stage4/protocol.json")
    used=set(i for v in previous["variants"].values() for i in v["starts"])
    fresh=[i for v in registered["variants"].values() for i in v["starts"]]
    assert not used.intersection(fresh) and len(fresh)==len(set(fresh))
    return registered

def main(workers):
    import torch
    from unittest.mock import patch
    from safetensors.torch import load_model
    from stage4.common import OUT,save
    from stage4 import experiment as exp,rollout
    from stage4.predict import FastPolicy,build
    from stage4.world import Forecast
    proto=plan()
    output=OUT/"holdout"
    torch.manual_seed(101)
    net=build(str(exp.modelpath(proto["seeds"][0]).parent))
    policy=FastPolicy(net)
    wm=Forecast()
    # Bind only the decision routine and arm registry in this separate process.
    # The original engine, simulator, noise, weights, observations and safety limits are unchanged.
    with patch.object(rollout,"decide",choose),patch.object(rollout,"MODEL_ARMS",MODEL_ARMS+("guarded",)),\
         patch.object(exp,"CODE",exp.CODE+["stage4/holdout.json","stage4/guard.py"]):
        params={n:exp.setup(output/n,proto["tasks"],v["starts"],proto["seeds"],proto["arms"],v["stress"],True)
                for n,v in proto["variants"].items()}
        for index,s in enumerate(proto["seeds"]):
            if index:load_model(net,str(exp.modelpath(s)),strict=True)
            checks=policy.validate()
            save(output/f"graph_equivalence_{s}.json",dict(seed=s,checks=checks))
            for name,setup in params.items():exp.part(policy,wm,output/name,setup,s,workers)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=3)
    main(p.parse_args().workers)
