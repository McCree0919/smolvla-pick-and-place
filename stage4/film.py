"""Create a synchronized two-example film using only verified replay clips."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg


ROOT = Path(__file__).resolve().parents[1] / "runs/stage4"
FPS = 20
HOLD = 35
BASE = "101D2A"
WHITE = "F5F9FC"
DIM = "AFC3D3"
TEAL = "78E1D0"
AMBER = "FFCB86"
ARMS = ("fixed10", "full")
# run, task, init, object, outcomes for the baseline and full controller
PAIRS = (
    ("stress", 2, 49, "salad dressing", ((280, False), (218, True))),
    ("final", 7, 48, "milk", ((208, True), (280, False))),
)


def validate(run, task, init, outcomes):
    directory = ROOT / "clips"
    reports = []
    rows = [json.loads(line) for line in (ROOT / run / "rollouts.jsonl").read_text("utf-8-sig").splitlines()
            if line.strip()]
    for arm, (steps, success) in zip(ARMS, outcomes):
        stem = f"{run}_t{task}_i{init}_s42_{arm}"
        video = directory / f"{stem}.mp4"
        report = json.loads(video.with_suffix(".json").read_text("utf-8-sig"))
        expected = dict(run=run, task=task, init=init, seed=42, arm=arm, verified=True,
                        steps=steps, success=success, frames=steps+1, fps=FPS, size=[512, 256],
                        stress=run == "stress", left="agentview", video=video.name)
        for key, value in expected.items():
            if report.get(key) != value:
                raise ValueError(f"{stem} unexpected {key}")
        with video.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != report["video_sha256"]:
                raise ValueError(f"{stem} video digest mismatch")
        matches = [r for r in rows if r["trace_sha256"] == report["trace_sha256"]]
        if len(matches) != 1:
            raise ValueError(f"{stem} must match one recorded rollout")
        row = matches[0]
        if (row["retry_steps"] != ([70] if arm == "full" else [])
                or row["first_delayed"] != (41 if run == "stress" else None)):
            raise ValueError(f"{stem} retry or intervention timing has changed")
        reports.append((video, report))
    if reports[0][1]["initial_hash"] != reports[1][1]["initial_hash"]:
        raise ValueError(f"{run} clips do not share the same initial state")
    return reports


def text(label, x, y, size, color=WHITE, bold=False, when=None):
    font = "segoeuib" if bold else "segoeui"
    # All labels here are fixed strings. The escaped drive letter is required by drawtext.
    spec = (f"drawtext=fontfile='C\\:/Windows/Fonts/{font}.ttf':text='{label}'"
            f":fontsize={size}:fontcolor=0x{color}:x={x}:y={y}")
    return spec + (f":enable='{when}'" if when else "")


def bar(x, y, width, height, color, when=None):
    spec = f"drawbox=x={x}:y={y}:w={width}:h={height}:color=0x{color}:t=fill"
    return spec + (f":enable='{when}'" if when else "")


def labels(index, task, init, obj, reports):
    stress = index == 0
    heading = "STRESS TEST    /    14-step blocked close" if stress else "COUNTEREXAMPLE    /    No injected fault"
    layers = [
        text("SmolVLA    /    LIBERO-Object", 56, 17, 23, TEAL, True),
        text("SIMULATION     /     SAME INITIAL STATE     /     20 Hz     /     1x", "w-tw-56", 19, 18, DIM, True),
        text(f"0{index+1}    Place the {obj} in the basket", 56, 52, 37, WHITE, True),
        text(heading, "w-tw-56", 62, 23, AMBER if stress else DIM, True),
        bar(56, 100, 1328, 1, "334959"),
        text(f"TASK {task:02d}     /     INIT {init}     /     SEED 42", 56, 859, 18, DIM, True),
        text("Two selected examples. Outcomes vary across trials.", "w-tw-56", 857, 20, DIM),
    ]
    for side, (_, record) in enumerate(reports):
        x = 56 + 688 * side
        steps = record["steps"]
        success = record["success"]
        title, subtitle = (("Fixed replanning", "Every 10 steps") if side == 0
                           else ("Adaptive replanning", "World model + retry"))
        layers += [
            text(title, x, 111, 26, WHITE, True),
            text(subtitle, f"{x+640}-tw", 115, 20, DIM),
            bar(x, 794, 640, 5, "304756"),
        ]
        # Each tick marks ten real controller steps. A held view never advances.
        for start in range(0, steps, 10):
            end = min(steps, start+10)
            left = round(640 * start / 280)
            right = round(640 * end / 280)
            layers.append(bar(x+left, 794, right-left-1, 5, TEAL, f"gte(n,{end})"))
        if stress:
            layers += [
                text("Approaching the object", x, 811, 23, DIM, when="lt(n,41)"),
                text("Gripper held open    /    steps 41 to 54", x, 811, 23, AMBER, True, "between(n,41,54)"),
                text("Close commands enabled", x, 811, 23, DIM, when=f"between(n,55,{69 if side else steps-1})"),
            ]
        else:
            layers.append(text("Normal gripper control", x, 811, 23, DIM,
                               when=f"lt(n,{70 if side else steps})"))
        if side:
            layers.append(text("Retry started at step 70", x, 811, 23, TEAL, True, f"between(n,70,{steps-1})"))
        outcome = "Success" if success else "Timeout"
        layers += [
            text(f"{outcome} at step {steps}", x, 811, 24, TEAL if success else AMBER, True, f"gte(n,{steps})"),
            text("Final frame held", f"{x+640}-tw", 814, 19, DIM, when=f"gte(n,{steps})"),
        ]
    return layers


def film(out):
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    graph = []
    expected_frames = 0
    for index, (run, task, init, obj, outcomes) in enumerate(PAIRS):
        reports = validate(run, task, init, outcomes)
        frames = max(report["frames"] for _, report in reports) + HOLD
        expected_frames += frames
        for side, (path, report) in enumerate(reports):
            stream = 2*index + side
            cmd.extend(["-threads", "1", "-i", str(path)])
            # Keep the external view from each verified 512x256 camera pair.
            # No frame interpolation or retiming. Both streams start at observation zero.
            graph.append(
                f"[{stream}:v]crop=256:256:0:0,scale=640:640:flags=lanczos,setsar=1,"
                f"tpad=stop_mode=clone:stop={frames-report['frames']},setpts=PTS-STARTPTS"
                + (f",pad=688:640:0:0:color=0x{BASE}" if side == 0 else "")
                + f"[v{stream}]"
            )
        layout = (f"[v{2*index}][v{2*index+1}]hstack=inputs=2,"
                  f"pad=1440:900:56:150:color=0x{BASE},")
        graph.append(layout + ",".join(labels(index, task, init, obj, reports)) + f"[pair{index}]")
    graph.append("[pair0][pair1]concat=n=2:v=1:a=0[film]")
    with TemporaryDirectory(dir=out.parent, prefix=".smolvla-film-") as work:
        filters = ";".join(graph)
        temp = Path(work) / "film.mp4"
        cmd.extend(["-filter_complex_threads", "1", "-filter_complex", filters,
                    "-map", "[film]", "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast",
                    "-crf", "17", "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", str(temp)])
        subprocess.run(cmd, check=True)
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(temp))
        if frames != expected_frames or abs(seconds - frames/FPS) > 0.1:
            raise RuntimeError(f"Expected {expected_frames} frames at {FPS} Hz, got {frames} in {seconds}s")
        temp.replace(out)
    print(out, frames, "frames", seconds, "seconds", out.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    film(parser.parse_args().out)
