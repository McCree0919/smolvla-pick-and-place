"""Run one new non-scoring comparison or replay an existing recorded pair."""
import argparse
from pathlib import Path
import tempfile

from stage5.stats import ARMS, SEEDS, STARTS


def cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",type=int,choices=range(10),default=9)
    p.add_argument("--init",type=int,choices=range(50),default=34)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=["heuristic","guided"])
    p.add_argument("--stress",action="store_true")
    p.add_argument("--recorded",action="store_true",help="Replay actions instead of running the policy. Requires confirmed start.")
    args=p.parse_args(argv)
    if len(args.arms)!=len(set(args.arms)):p.error("Each controller may appear only once.")
    if args.recorded and args.init not in STARTS:p.error(f"--recorded requires one of {STARTS}")
    return args


def run(a):
    from stage4.common import read, save, digest
    from stage4.render import render, select_rows
    from stage5.local import DEST
    case="stress" if a.stress else "final"
    parent=DEST/"demo"
    parent.mkdir(exist_ok=True,parents=True)
    work=Path(tempfile.mkdtemp(prefix=f"t{a.task}_i{a.init}_s{a.seed}_",dir=parent))
    spec=dict(tasks=[a.task],starts=[a.init],seeds=[a.seed],arms=a.arms,splits=[case])
    save(work/"selection.json",dict(**spec,recorded=a.recorded))
    if a.recorded:
        directory=DEST/"confirm"/case
        verified=read(directory/"audit5.json")
        if not verified["ok"] or verified["rollouts_sha256"]!=digest(directory/"rollouts.jsonl"):
            raise ValueError("Re-run the full audit before replay")
    else:
        import gc
        import torch
        from stage5 import runner
        from stage5.verify import verify
        torch.manual_seed(101)
        net=runner.exp.build(str(runner.exp.modelpath(a.seed).parent))
        policy=runner.exp.FastPolicy(net)
        runner.run(net,policy,work,spec,1,False,a.seed)
        del net,policy
        gc.collect()
        torch.cuda.empty_cache()
        verify(work,dev=True)
        directory=work/case
    clips=work/"clips"
    rows=select_rows(directory,a.task,a.init,a.seed,a.arms)
    render(directory,a.task,a.init,a.seed,a.arms,clips)
    out=[]
    for r in rows:
        name=case+"_"+Path(r["trace"]).stem
        side=read(clips/(name+".json"))
        if not side["verified"] or digest(clips/(name+".mp4"))!=side["video_sha256"]:
            raise ValueError("Clip verification failed")
        out.append(dict(arm=r["arm"],success=r["success"],steps=r["steps"],calls=r["queries"],
                        trace_sha256=r["trace_sha256"],video=f"clips/{name}.mp4"))
        print(r["arm"],"success" if r["success"] else "timeout",r["steps"],"steps",r["queries"],"calls")
    save(work/"summary.json",dict(recorded=a.recorded,trial=spec,episodes=out))
    print(work/"summary.json")


if __name__=="__main__":
    run(cli())
