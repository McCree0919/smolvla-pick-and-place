"""Run the independent trace checks, reproduce each decision and summarize both splits."""
import argparse,json
from collections import Counter
from stage4.common import *
from stage4.audit import audit
from stage4.analysis import analyze,render,compare
from stage4.control import MODEL_ARMS,H,LIMIT,retreat
from stage4.guard import choose as decide

def check_segment(trace, start, end, horizon, retry, plan, history, commands):
    """Replay a query against requested controls, before any actuator delay."""
    total = len(commands)
    if not 0 <= start < end <= total <= LIMIT:
        raise ValueError(f"Invalid query interval in {trace} at {start}")
    if not retry:
        # The policy records its planned horizon even if the episode ends early.
        expected_end = min(start + horizon, total)
        if end != expected_end or not np.array_equal(commands[start:end], plan[:end-start]):
            raise ValueError(f"Policy query interval or plan mismatch in {trace} at {start}")
        return

    # A retry records its actual duration. Recompute each three-step command
    # from feedback until reaching home, ten chunks, or the terminal state.
    cursor = start
    home = history[0]
    for index in range(10):
        block = retreat(history[cursor], home, index)
        stop = min(cursor + len(block), total)
        if not np.array_equal(commands[cursor:stop], block[:stop-cursor]):
            raise ValueError(f"Retreat command mismatch in {trace} at {cursor}")
        cursor = stop
        if cursor == total or (index >= 5 and np.linalg.norm(history[cursor, :3] - home[:3]) < .018):
            break
    if cursor != end or horizon != cursor-start:
        raise ValueError(f"Retreat duration or query interval mismatch in {trace} at {start}")


def decision_check(directory,rows):
    arms=sorted(set(row["arm"] for row in rows))
    counts={k:Counter() for k in arms}
    horizons={k:Counter() for k in arms}
    for r in rows:
        arm=r["arm"]
        c=counts[arm]
        c["runs"]+=1
        c["success_after_retry"]+=int(bool(r["retries"]) and r["success"])
        c["retries"]+=r["retries"]
        with np.load(directory/r["trace"]) as data:
            qsteps=data["query_steps"]; plans=data["plans"]; history=data["state"]
            flags=set(data["retry_steps"].tolist())
            commands=data["requested"]
            if len(commands)!=r["steps"] or len(history)!=len(commands)+1 or not len(qsteps) or qsteps[0]!=0:
                raise ValueError(f"Invalid query timeline in {r['trace']}")
            prior=None
            count=0
            deferred=False
            for i,(t,h,f) in enumerate(zip(qsteps,data["horizons"],data["forecasts"],strict=True)):
                opened=np.flatnonzero(commands[:t,6]<0)
                closed=t-1-opened[-1] if len(opened) else t
                n,retry=decide(arm,history[t],plans[i],f,int(closed),int(t),count,prior)
                if arm=="guarded" and not retry and decide("full",history[t],plans[i],f,int(closed),int(t),count,prior)[1]:
                    c["deferred"]+=1
                    deferred=True
                if retry!=(t in flags) or (not retry and n!=h):
                    raise ValueError(f"Unreproducible decision in {r['trace']} at {t}")
                end=int(qsteps[i+1]) if i+1<len(qsteps) else len(commands)
                check_segment(r["trace"],int(t),end,int(h),retry,plans[i],history,commands)
                if retry:
                    if prior is not None and not decide(arm,history[t],plans[i],f,int(closed),int(t),count,None)[1]:
                        c["prior_residual_only"]+=1
                    count+=1;prior=None
                else:
                    horizons[arm][str(int(h))]+=1
                    prior=float(f[H.index(n),3]) if arm in MODEL_ARMS+("guarded",) else None
                c["queries"]+=1
            if deferred:
                c["deferred_episodes"]+=1
                c["success_when_deferred"]+=int(r["success"])
            if count!=r["retries"]:raise ValueError(r["trace"])
    return {k:{**counts[k],"horizons":dict(horizons[k])} for k in arms}

def file(path,value,verify):
    if verify:
        if not path.exists() or path.read_text(encoding="utf-8")!=value: raise ValueError(f"Verification failed for {path}")
    else:path.write_bytes(value.encode("utf-8"))

def run(directory,verify=False):
    setup=read(directory/"setup.json")
    a=audit(directory)
    follow="guarded" in setup["arms"]
    ref,primary=("full","guarded") if follow else ("fixed10","full")
    s=analyze(directory,setup["tasks"],setup["starts"],setup["seeds"],setup["arms"],ref,primary)
    r=[json.loads(x) for x in (directory/"rollouts.jsonl").read_text().splitlines()]
    extra=decision_check(directory,r)
    contrasts={}
    for ref,new in ([("fixed10","guarded"),("fixed10","full"),("fixed10","adaptive"),("fixed10","heuristic")] if follow else [("fixed10","recovery"),("adaptive","full"),("recovery","full"),("heuristic","full"),("fixed30","full")]):
        contrasts[f"{new}_minus_{ref}"]=compare(ref,new,s["pairs"],s["arms"],s["by_task"])
    results={"audit.json":a,"report.json":s,"decisions.json":{"counts":extra,"exploratory_contrasts":contrasts}}
    for k,v in results.items():file(directory/k,json.dumps(v,allow_nan=False,indent=2)+"\n",verify)
    file(directory/"report.html",render(s),verify)
    print(directory.name,a["episodes"],a["ok"],{arm:(m["successes"],m["total_queries"],m["total_retries"]) for arm,m in s["arms"].items()},s["comparisons"][primary])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--split",choices=["final","stress","both"],default="both")
    parser.add_argument("--holdout",action="store_true")
    a=parser.parse_args()
    for name in (["final","stress"] if a.split=="both" else [a.split]):run((OUT/"holdout" if a.holdout else OUT)/name,a.verify)
