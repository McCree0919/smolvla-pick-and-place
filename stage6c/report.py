"""Compile a standalone Stage 6C dashboard after scoring, replay and audit."""
import argparse
from base64 import b64encode
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from stage6c import film, show
from stage6c.recheck import read, sha, check
from stage6c.statistics_c import analyze, csv_bytes


def earlier():
    """Reproduce each prior study in its own archived population."""
    from stage6 import recheck as a
    from stage6b import recheck as b

    history = []
    for mod, package in ((a, "stage6"), (b, "stage6b")):
        record = mod.reproduce(show.ROOT / package / "evidence")
        g = record["groups"]["equal"]
        history.append(dict(arms={name: g["arms"][name] for name in ("servo", "wam")},
                            comparison=g["comparisons"]["wam_minus_servo"],
                            passed=record["stability"]["passed"]))
    return history


def clips(rows, proof):
    import numpy as np
    from stage6b import film as media
    from stage6c.decision import trace

    folder = show.RUN / "clips"
    specs = read(folder / "comparisons.json")
    film.verify_specs(specs, rows, proof, folder, read, sha)
    result = []
    # The existing compositor's read_pair also checks the exact frame count,
    # recorded trace identity, camera layout and shared starting observation.
    with patch.object(media, "ROOT", show.RUN):
        for spec in specs:
            case = {k: spec[k] for k in ("task", "init", "seed", "split", "reason", "outcomes")}
            for video, r in media.read_pair(spec):
                key = tuple(case[k] for k in ("split", "task", "init", "seed")) + (r["arm"],)
                check(r == rows[key], "rollout changed during packaging")
                with np.load(trace(case["split"], r), allow_pickle=False) as raw:
                    state = raw["state"]
                check(state.shape == (r["steps"]+1,8), "invalid proprioception timeline")
                gap = (state[:,6].astype(float)-state[:,7]) * 500
                case[r["arm"]] = dict(success=r["success"], steps=r["steps"], queries=r["queries"],
                    option=r["option"], motion=r["motion"], gap=gap.round(1).tolist(), events=r["events"],
                    mp4=b64encode(video.read_bytes()).decode("ascii"))
            result.append(case)
    return result


def context():
    rows, proof = show.checked()
    result = analyze(show.FOLDER)
    check(json.loads(json.dumps(result)) == read(show.FOLDER / "results.json"), "statistics changed")
    check(csv_bytes(result) == (show.FOLDER / "summary.csv").read_bytes(), "summary changed")
    spec = show.ROOT / "stage6c/protocol.json"
    frozen = read(show.LOCK)["files"]
    for f in (spec, show.RUN/"fit.json", show.RUN/"independent/manifest.json", show.RUN/"initial.json"):
        check(frozen[f.relative_to(show.ROOT).as_posix()] == sha(f), "input changed " + f.name)
    initial = read(show.RUN / "initial.json")
    check(initial["bank_sha256"] == sha(show.RUN / "independent/manifest.json"), "bank mismatch")
    starts = {(r["task"],r["init"]):r["initial_hash"] for r in initial["samples"]}
    check(len(starts) == len(initial["samples"]) == 240 and
          all(starts[k[1:3]] == r["initial_hash"] for k,r in rows.items()), "initial observation mismatch")
    result.update(protocol=sha(spec), bank_sha256=initial["bank_sha256"],
                  candidate=proof["candidate_sha256"], history=earlier())
    fit = read(show.RUN / "fit.json")
    val = fit["validation"]
    result["fit"] = dict(parameters=fit["refit"]["parameters"], validation={
        k:val[k] for k in ("prefixes","outcomes","model","no_context","shuffled_options","action_average")
    })
    keys = "task init seed arm option success steps queries retries initial_hash trace_sha256".split()
    result["rollouts"] = [
        dict(condition=key[0], **{k:r[k] for k in keys}, shared_from=r.get("reuse") or "",
             transport_option="" if r["motion"] is None else r["motion"])
        for key,r in sorted(rows.items())
    ]
    check(len(rows)==4800, "incomplete rollout grid")
    reused = sum(r.get("reuse") is not None for r in rows.values())
    audit = read(show.FOLDER / "audit.json")
    for name, number in (("logical_trials",len(rows)),("distinct_simulations",len(rows)-reused),("reused",reused)):
        if name in audit:
            check(audit[name] == number, "trace counts disagree with audit")
    result["reused"] = reused
    for arm in result["design"]["arms"]:
        active = [r for r in rows.values() if r["arm"]==arm]
        check(set(Counter(r["option"] for r in active)) <= set(range(6)), "unexpected grasp action")
        check(set(Counter(r["motion"] for r in active)) <= {None,0,1,2,3,4}, "unexpected placement action")
    examples = clips(rows,proof)
    check(show.checked()[1] == proof, "scored data changed during packaging")
    return result, examples


def render(result, examples):
    html = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    for key, obj in (("__RESULTS__",result),("__CLIPS__",examples)):
        check(html.count(key)==1, "invalid dashboard template")
        data = json.dumps(obj, ensure_ascii=False, separators=(",",":"), allow_nan=False)
        html = html.replace(key,data.replace("<","\\u003c"))
    return html.encode("utf-8")


def generate(path):
    if path.exists():
        raise FileExistsError(path)
    page = render(*context())
    with path.open("xb") as output:
        output.write(page)
    print(path,len(page),sha(path))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    generate(parser.parse_args().out)
