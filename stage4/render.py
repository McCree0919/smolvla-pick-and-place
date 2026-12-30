"""Verify and render recorded Stage 4 executions without invoking the policy.

    python -m stage4.render runs/stage4/dev --task 0 --init 8 --seed 42 \
        --arms fixed10,full --out runs/stage4/clips

The policy seed identifies a trace. Physics uses the environment seed from rollout.
Both camera views are compared before H.264 compression. All requested executions
must match before any new video is published.
"""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np

from sim.multi_client import Libero, TASKS
from stage4.audit import check, read, verify_trace
from stage4.common import digest
from stage4.rollout import ENV_SEED

FPS = 20
SIZE = (512, 256)
FIELDS = ("action", "state", "reward", "done", "initial1", "initial2", "query_steps", "query_rgb")


def select_rows(run, task, init, seed, arms):
    """Select complete logged traces, including runs still accumulating other episodes."""
    setup = read((run / "setup.json").read_text(encoding="utf-8-sig"))
    check(arms and len(set(arms)) == len(arms), "Expected one or more distinct arms")
    check(set(arms).issubset(setup["arms"]), "Requested arm is missing from setup.json")
    selected = {}
    with (run / "rollouts.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = read(line)
            arm = row["arm"]
            if (row["task"], row["init"], row["seed"]) != (task, init, seed) or arm not in arms:
                continue
            check(arm not in selected, f"Duplicate rollout for {arm}")
            check(row["stress"] == setup["stress"], f"Stress flag mismatch for {arm}")
            check(arm.isidentifier(), f"Invalid arm name {arm}")
            name = f"traces/t{task}_i{init}_s{seed}_{arm}.npz"
            check(row["trace"] == name, f"Unexpected trace path for {arm}")
            check(digest(run / name) == row["trace_sha256"], f"Changed trace {name}")
            selected[arm] = row
    check(set(selected) == set(arms), f"Missing rollouts: {sorted(set(arms) - set(selected))}")
    check(len({r["initial_hash"] for r in selected.values()}) == 1, "Arms have different starts")
    return [selected[arm] for arm in arms]


def load_trace(run, row):
    path = run / row["trace"]
    verify_trace(path, row, row["stress"], formal=True)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in FIELDS}
    check(digest(path) == row["trace_sha256"], f"Trace changed while reading {path}")
    return arrays


def encode_verified(env, row, trace, video):
    """Stream every frame through a temporary video while verifying simulator outputs."""
    task, init = row["task"], row["init"]
    initial = env.reset(init=init, task=task, seed=ENV_SEED)
    check(initial["task"] == TASKS[task], "Simulator returned a different instruction")
    for key, expected in (("image", "initial1"), ("image2", "initial2")):
        check(np.array_equal(initial[key], trace[expected]), f"Initial {key} mismatch")
    initial_hash = hashlib.sha256(
        b"".join(initial[key].tobytes() for key in ("image", "image2", "state"))
    ).hexdigest()
    check(initial_hash == row["initial_hash"], "Initial RGB/state hash mismatch")

    t = len(trace["action"])
    query_steps = trace["query_steps"].tolist()
    query_index = {step: i for i, step in enumerate(query_steps)}
    rgb_hash = hashlib.sha256()
    query_count = 0

    def emit(step, obs):
        nonlocal query_count
        check(np.array_equal(obs["state"], trace["state"][step]), f"state mismatch at step {step}")
        if step in query_index:
            expected = trace["query_rgb"][query_index[step]]
            for index, key in enumerate(("image", "image2")):
                check(np.array_equal(obs[key], expected[index]), f"{key} mismatch at query step {step}")
            query_count += 1
        raw = np.concatenate((obs["image"], obs["image2"]), axis=1).tobytes()
        rgb_hash.update(raw)
        writer.send(raw)

    writer = imageio_ffmpeg.write_frames(
        str(video), SIZE, fps=FPS, codec="libx264", quality=8,
        output_params=["-threads", "2", "-movflags", "+faststart"],
    )
    step = 0
    with closing(writer):
        writer.send(None)
        emit(0, initial)
        for offset in range(0, t, 16):
            # action already contains executed stress interventions and any recovery.
            commands = trace["action"][offset:offset + 16]
            rows = env.chunk(commands)
            check(len(rows) == len(commands), f"Early termination in chunk starting at {offset}")
            for obs, reward, done, info in rows:
                step += 1
                check(info["step"] == step, f"Simulator step mismatch at {step}")
                check(reward == float(trace["reward"][step - 1]), f"Reward mismatch at step {step}")
                check(done == bool(trace["done"][step - 1]), f"Done mismatch at step {step}")
                check(info["is_success"] == (step == t and row["success"]),
                      f"Success mismatch at step {step}")
                emit(step, obs)
    check(step == t and query_count == len(query_steps), "Incomplete replay")
    with closing(imageio_ffmpeg.read_frames(str(video))) as decoded:
        meta = next(decoded)
        check(tuple(meta["size"]) == SIZE and meta["fps"] == FPS, "Unexpected encoded video format")
        frames = sum(1 for _ in decoded)
    check(frames == t+1, f"Decoded {frames} frames, expected {t+1}")
    return {
        **{key: row[key] for key in ("task", "init", "seed", "arm", "stress", "success",
                                     "steps", "trace", "trace_sha256")},
        "verified": True, "environment_seed": ENV_SEED, "action_field": "action",
        "initial_hash": initial_hash, "query_steps": query_steps,
        "exact_matches": {"initial_cameras": 2, "states": t+1, "query_camera_pairs": query_count,
                          "reward": t, "done": t, "success_flags": t},
        "video": video.name, "video_sha256": digest(video),
        "raw_rgb_sha256_before_encoding": rgb_hash.hexdigest(),
        "frames": frames, "fps": FPS, "size": SIZE, "left": "agentview", "right": "robot0_eye_in_hand",
    }


def render(run, task, init, seed, arms, out):
    run, out = Path(run).resolve(), Path(out).resolve()
    rows = select_rows(run, task, init, seed, arms)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".render-") as staging:
        outputs = []
        with Libero(task=task, seed=ENV_SEED) as env:
            for row in rows:
                name = f"{run.name}_{Path(row['trace']).stem}"
                video = Path(staging) / f"{name}.mp4"
                print("Replaying", name, flush=True)
                report = encode_verified(env, row, load_trace(run, row), video)
                report["run"] = run.name
                report["setup_sha256"] = digest(run / "setup.json")
                sidecar = video.with_suffix(".json")
                sidecar.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                outputs.extend((video, sidecar))
        for path in outputs:
            final = path.replace(out / path.name)
            print("Verified", final, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--task", type=int, choices=range(len(TASKS)), required=True)
    parser.add_argument("--init", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    # PowerShell may pass a comma-separated list as separate tokens.
    arms = [name for token in args.arms for name in token.replace(",", " ").split()]
    render(args.run, args.task, args.init, args.seed, arms, args.out)
