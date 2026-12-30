"""Compose selected Stage 6B replay pairs at 20 Hz, preserving their recorded outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg

from stage4.common import OBJECTS
from stage4.film import AMBER, BASE, DIM, FPS, HOLD, TEAL, WHITE, bar, text

ROOT = Path(__file__).resolve().parents[1] / "runs/stage6b"
ARMS = ("servo", "wam")
LIMIT = 280


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read_pair(spec):
    """Require a verified video and matching recorded rollout on each side."""
    split = spec["split"]
    task, init, seed = (spec[key] for key in ("task", "init", "seed"))
    if split not in ("final", "stress") or not all(type(n) is int for n in (task, init, seed)):
        raise ValueError(f"Invalid comparison key {spec}")
    if not (0 <= task < len(OBJECTS) and 0 <= init < 50):
        raise ValueError(f"Invalid task or start {spec}")
    folder = ROOT / "challenge" / split
    rows = {}
    with (folder / "rollouts.jsonl").open(encoding="utf-8-sig") as log:
        for line in log:
            if not line.strip():
                continue
            row = json.loads(line)
            arm = row["arm"]
            if (row["task"], row["init"], row["seed"]) != (task, init, seed) or arm not in ARMS:
                continue
            if arm in rows:
                raise ValueError(f"Duplicate rollout {spec} {arm}")
            rows[arm] = row
    if set(rows) != set(ARMS):
        raise ValueError(f"Missing rollout for {spec}")
    pair = []
    for arm in ARMS:
        row = rows[arm]
        stem = f"t{task}_i{init}_s{seed}_{arm}"
        video = ROOT / "clips" / f"{split}_{stem}.mp4"
        report = json.loads(video.with_suffix(".json").read_text(encoding="utf-8-sig"))
        steps = row["steps"]
        if (type(row["success"]) is not bool or type(steps) is not int or not 0 < steps <= LIMIT
                or (not row["success"] and steps != LIMIT) or row["stress"] is not (split == "stress")
                or row["trace"] != f"traces/t{task}_i{init}_s{seed}_{row.get('reuse') or arm}.npz"):
            raise ValueError(f"Unexpected rollout metadata for {stem}")
        expected = {key: row[key] for key in (
            "task", "init", "seed", "arm", "steps", "success", "stress", "initial_hash", "trace", "trace_sha256"
        )}
        expected.update(run=split, verified=True, fps=FPS, video=video.name, video_sha256=sha(video),
                        frames=steps+1, size=[512, 256], left="agentview", action_field="action")
        for key, value in expected.items():
            if report.get(key) != value:
                raise ValueError(f"{video.name} differs from metadata in {key}")
        if report["exact_matches"]["states"] != steps+1 or len(report["query_steps"]) != row["queries"]:
            raise ValueError(f"Incomplete verification for {stem}")
        if row["first_delayed"] is not None and (
                split != "stress" or type(row["first_delayed"]) is not int or row["first_delayed"] < 0):
            raise ValueError(f"Invalid blocked-close timing for {stem}")
        pair.append((video, row))
    if rows["servo"]["initial_hash"] != rows["wam"]["initial_hash"]:
        raise ValueError(f"Different initial observations for {spec}")
    return pair


def annotations(row, x):
    """Use separate lines for controller events and actuator faults, which may overlap."""
    steps = row["steps"]
    layers = [bar(x, 794, 640, 5, "304756")]
    for start in range(0, steps, FPS):
        end = min(start + FPS, steps)
        left, right = (round(640 * v / LIMIT) for v in (start, end))
        layers.append(bar(x+left, 794, max(1, right-left-1), 5, TEAL, f"gte(n,{end})"))

    # Only align and close store absolute step numbers. A wait value is a duration.
    events = [(step, "Retreat") for step in row["retry_steps"]]
    if row["arm"] in ARMS:
        events.extend((step, kind.title()) for kind, step in row["events"] if kind in ("align", "close", "place"))
    if any(type(t) is not int or not 0 <= t < steps for t, _ in events):
        raise ValueError(f"Invalid intervention step in {row['trace']}")
    events.sort()
    if len(events) > 4:
        raise ValueError("Unexpected intervention count for the current controller")
    first = events[0][0] if events else steps
    layers.append(text("Following policy commands", x, 809, 21, DIM, when=f"lt(n,{first})"))
    history = []
    for i, (step, label) in enumerate(events):
        history.append(f"{label} {step}")
        history=history[-2:]
        if i+1 < len(events):
            when = f"between(n,{step},{events[i+1][0]-1})"
        else:
            when = f"gte(n,{step})"
        layers.append(text("  /  ".join(history), x, 809, 18 if len(history) == 3 else 21, TEAL, True, when))

    onset = row["first_delayed"]
    if onset is None or onset >= steps:
        layers.append(text("No blocked close", x, 842, 20, DIM))
    else:
        last = min(onset + 13, steps - 1)
        interval = f"steps {onset} to {last}"
        layers.extend([
            text("Gripper control active", x, 842, 20, DIM, when=f"lt(n,{onset})"),
            text(f"Close blocked    /    {interval}", x, 842, 20, AMBER, True, f"between(n,{onset},{last})"),
            text(f"Blocked close    /    {interval}", x, 842, 20, DIM, when=f"gte(n,{last+1})"),
        ])
    outcome = "Success" if row["success"] else "Timeout"
    color = TEAL if row["success"] else AMBER
    ended = f"gte(n,{steps})"
    layers.append(text(f"{outcome} at step {steps}", f"{x+640}-tw", 809, 22, color, True, ended))
    layers.append(text("Final frame held", f"{x+640}-tw", 842, 20, DIM, when=ended))
    return layers


def labels(index, spec, pair):
    task, init, seed = (spec[k] for k in ("task", "init", "seed"))
    stress = spec["split"] == "stress"
    condition = "STRESS TEST    /    14-step blocked close" if stress else "NOMINAL    /    No injected fault"
    obj = OBJECTS[task].replace("bbq", "BBQ")
    layers = [
        text("SmolVLA    /    Grasp and placement", 56, 16, 25, TEAL, True),
        text("LIBERO-OBJECT    /    SIMULATION    /    20 Hz    /    1x", "w-tw-56", 20, 18, DIM, True),
        text(f"{index+1:02d}    Place the {obj} in the basket", 56, 52, 36, WHITE, True),
        text(condition, "w-tw-56", 62, 22, AMBER if stress else DIM, True),
        bar(56, 100, 1328, 1, "334959"),
        text("Proportional servo", 56, 111, 26, WHITE, True),
        text("Original controller", "696-tw", 115, 20, DIM),
        text("World model", 744, 111, 26, WHITE, True),
        text(("Grasp " + str(pair[1][1]["option"]) + "   /   Transfer " + str(pair[1][1]["motion"] if pair[1][1]["motion"] is not None else "N/A")), "1384-tw", 115, 20, DIM),
        bar(56, 881, 1328, 1, "334959"),
        text(f"TASK {task:02d}     /     INIT {init}     /     SEED {seed}     /     SAME INITIAL STATE",
             56, 899, 18, DIM, True),
        text("Selected examples. Outcomes vary across trials.", "w-tw-56", 897, 20, DIM),
    ]
    for side, (_, record) in enumerate(pair):
        layers.extend(annotations(record, 56 + 688 * side))
    return layers


def scene(index, spec, pair):
    """Only pad shorter videos. One input observation remains one output frame."""
    frames = max(row["steps"] for _, row in pair) + 1 + HOLD
    graph = []
    for side, (_, row) in enumerate(pair):
        stream = 2*index + side
        extra = frames - row["steps"] - 1
        graph.append(
            f"[{stream}:v]crop=256:256:0:0,scale=640:640:flags=lanczos,setsar=1,"
            f"tpad=stop_mode=clone:stop={extra},setpts=PTS-STARTPTS"
            + (f",pad=688:640:0:0:color=0x{BASE}" if side == 0 else "")
            + f"[v{stream}]"
        )
    layout = (f"[v{2*index}][v{2*index+1}]hstack=inputs=2,"
              f"pad=1440:940:56:150:color=0x{BASE},")
    graph.append(layout + ",".join(labels(index, spec, pair)) + f"[pair{index}]")
    return graph, frames


def film(output):
    specs = json.loads((ROOT / "clips/comparisons.json").read_text(encoding="utf-8-sig"))
    if not isinstance(specs, list) or len(specs) not in (2, 3):
        raise ValueError("Expected two or three selected pairs")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    graph, expected = [], 0
    for index, spec in enumerate(specs):
        pair = read_pair(spec)
        for path, _ in pair:
            cmd.extend(["-threads", "1", "-i", str(path)])
        layers, frames = scene(index, spec, pair)
        graph.extend(layers)
        expected += frames
    graph.append("".join(f"[pair{i}]" for i in range(len(specs)))
                 + f"concat=n={len(specs)}:v=1:a=0[film]")
    output = output.resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".stage6-film-") as work:
        temp = Path(work) / "film.mp4"
        cmd.extend(["-filter_complex_threads", "1", "-filter_complex", ";".join(graph),
                    "-map", "[film]", "-an", "-c:v", "libx264", "-threads", "2",
                    "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-r", str(FPS),
                    "-movflags", "+faststart", str(temp)])
        subprocess.run(cmd, check=True)
        count, duration = imageio_ffmpeg.count_frames_and_secs(str(temp))
        if count != expected or abs(duration - expected / FPS) > 0.1:
            raise ValueError(f"Expected {expected} frames, got {count} in {duration}s")
        temp.replace(output)
    print(output, count, "frames", duration, "seconds", output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    film(parser.parse_args().out)
