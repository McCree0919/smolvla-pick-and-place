"""Same SmolVLA checkpoints and matched seeds as stage four. Separate experiment storage."""
from pathlib import Path
from unittest.mock import patch
import argparse, time, torch
from safetensors.torch import load_model
from stage4 import experiment as exp
from stage4.common import read,save,digest,ROOT
from stage5.local import Local,DEST
from stage5.target import Target
from stage5.rollout import run_episode

CODE=["stage5/"+n for n in ["runner.py","local.py","target.py","control.py","rollout.py"]]+[
    "runs/stage5/transition.npz","runs/stage5/target.npz"]
def run(net,policy,folder,spec,workers,formal,first_loaded):
    if formal:extra=["stage5/protocol.json","stage5/stats.py"]
    else:extra=[]
    with patch.object(exp,"CODE",exp.CODE+CODE+extra),patch.object(exp,"run_episode",run_episode):
        world=(Target(),Local())
        for i,seed in enumerate(spec["seeds"]):
            if i or seed!=first_loaded:load_model(net,str(exp.modelpath(seed)),strict=True)
            checks=policy.validate()
            for split in spec["splits"]:
                p=folder/split
                setup=exp.setup(p,spec["tasks"],spec["starts"],spec["seeds"],spec["arms"],split=="stress",False)
                save(folder/f"graph_{seed}.json",checks)
                exp.part(policy,world,p,setup,seed,workers)

def pilot(net,policy):
    spec=read(DEST/"ready")
    run(net,policy,DEST/spec["name"],spec,2,False,42)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dev",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    conf=read(args.dev or ROOT/"stage5/protocol.json")
    initial=conf["seeds"][0]
    torch.manual_seed(101)
    model=exp.build(str(exp.modelpath(initial).parent))
    run(model,exp.FastPolicy(model),DEST/conf["name"],conf,args.workers,not args.dev,initial)
