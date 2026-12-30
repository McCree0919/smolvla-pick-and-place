"""Run a local LIBERO-Object comparison with trained SmolVLA weights and verified videos."""
import argparse
from contextlib import nullcontext
import gc
from pathlib import Path
from tempfile import mkdtemp
from unittest.mock import patch


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Example: python -m stage4.play --task 2 --init 49 --seed 42 --stress --arms fixed10 full guarded",
    )
    parser.add_argument("--task", type=int, choices=range(10), default=6, help="Object task ID (default 6, butter)")
    parser.add_argument("--init", type=int, default=0, metavar="0..49", help="Fixed scene ID (default 0)")
    parser.add_argument("--seed", type=int, choices=(42, 137), default=42, help="Trained checkpoint seed")
    parser.add_argument("--stress", action="store_true", help="Block the first gripper close for 14 steps")
    parser.add_argument("--arms", nargs="+", default=["fixed10", "adaptive"], metavar="NAME",
                        help="One or more of fixed10, fixed30, heuristic, adaptive, recovery, full, guarded. "
                             "Defaults to fixed10 and adaptive. Commas and spaces are accepted.")
    args = parser.parse_args(argv)
    if not 0 <= args.init < 50:
        parser.error("--init must be between 0 and 49")
    from stage4.control import ARMS
    args.arms = [a for v in args.arms for a in v.replace(",", " ").split()]
    if not args.arms or len(set(args.arms)) != len(args.arms):
        parser.error("--arms must contain distinct controller names")
    unknown = set(args.arms).difference((*ARMS, "guarded"))
    if unknown:
        parser.error(f"Unknown controller: {', '.join(sorted(unknown))}")
    return args


def run(args):
    # Keep CLI help and invalid-argument paths independent of the model and simulator.
    import torch
    from sim.multi_client import Libero, TASKS
    from stage4 import experiment, render, rollout
    from stage4.audit import audit, check
    from stage4.common import OUT, digest, read, save
    from stage4.guard import MODEL_ARMS, choose
    from stage4.verify import decision_check

    parent = OUT / "play"
    parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(dir=parent, prefix=f"t{args.task}_i{args.init}_s{args.seed}_"))
    print("Local simulation", TASKS[args.task], flush=True)
    print("Results", run_dir, flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("This SmolVLA checkpoint runner requires CUDA.")

    # setup() verifies the recorded model hashes before either model is opened.
    extras = ["stage4/play.py", "stage4/guard.py", "stage4/render.py", "stage4/verify.py", "stage4/audit.py"]
    with patch.object(experiment, "CODE", experiment.CODE + extras):
        setup = experiment.setup(run_dir, [args.task], [args.init], [args.seed], args.arms,
                                 args.stress, formal=False)
    torch.manual_seed(101)
    policy = experiment.FastPolicy(experiment.build(str(experiment.modelpath(args.seed).parent)))
    model_arms = MODEL_ARMS + ("guarded",)
    world = experiment.Forecast() if set(args.arms).intersection(model_arms) else None

    # One live child, one rollout worker. The worker joins before render reuses
    # its private pipe. Both phases explicitly reset at the start of each arm.
    with Libero(task=args.task, seed=rollout.ENV_SEED) as env:
        def borrow(*, task, seed):
            check((task, seed) == (args.task, rollout.ENV_SEED), "Unexpected simulator configuration")
            return nullcontext(env)

        # Capture and validate inference graphs on a real initial observation.
        # This discarded warm-up query issues no actions.
        policy.query(env.reset(args.init), seed=101)
        with patch.object(experiment, "Libero", borrow), \
             patch.object(rollout, "decide", choose), \
             patch.object(rollout, "MODEL_ARMS", model_arms):
            experiment.part(policy, world, run_dir, setup, args.seed, workers=1)

        del policy, world
        gc.collect()
        torch.cuda.empty_cache()

        evidence = audit(run_dir)
        check(evidence["ok"] and evidence["episodes"] == len(args.arms), "Incomplete simulation")
        rows = render.select_rows(run_dir, args.task, args.init, args.seed, args.arms)
        decisions = decision_check(run_dir, rows)
        save(run_dir / "audit.json", evidence)
        save(run_dir / "decisions.json", {"counts": decisions})

        clips = run_dir / "clips"
        with patch.object(render, "Libero", borrow):
            render.render(run_dir, args.task, args.init, args.seed, args.arms, clips)

    episodes = []
    for row in rows:
        trace = run_dir / row["trace"]
        video = clips / f"{run_dir.name}_{trace.stem}.mp4"
        sidecar = video.with_suffix(".json")
        report = read(sidecar)
        check(report["verified"] and report["setup_sha256"] == evidence["setup_sha256"]
              and report["trace_sha256"] == digest(trace) == row["trace_sha256"]
              and report["video_sha256"] == digest(video), f"Verification failed for {row['arm']}")
        episodes.append({
            **{k: row[k] for k in ("arm", "success", "steps", "queries", "retries", "trace", "trace_sha256")},
            "video": video.relative_to(run_dir).as_posix(), "video_sha256": report["video_sha256"],
            "verification": sidecar.relative_to(run_dir).as_posix(), "verification_sha256": digest(sidecar),
        })
        outcome = "success" if row["success"] else "timeout"
        print(f"{row['arm']}  {outcome}  {row['queries']} queries  {row['steps']} steps")
        print("  Trace", trace)
        print("  Video", video)
    save(run_dir / "summary.json", {
        "formal": False, "task": args.task, "instruction": TASKS[args.task], "init": args.init,
        "seed": args.seed, "environment_seed": rollout.ENV_SEED, "stress": args.stress,
        "episodes": episodes, "setup_sha256": evidence["setup_sha256"],
        "rollouts_sha256": evidence["rollouts_sha256"], "audit_sha256": digest(run_dir / "audit.json"),
        "decisions_sha256": digest(run_dir / "decisions.json"),
    })
    print("Verified results", run_dir / "summary.json")
    return run_dir


if __name__ == "__main__":
    run(parse_args())
