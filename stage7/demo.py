"""Create a synchronized, audited simulation replay after the entire study.

Run .\\run.ps1 -m stage7.demo from the repository root. No policy is queried.
The encoder consumes only raw RGB over stdin and produces a silent local MP4.
"""
import json
from functools import lru_cache
from itertools import product
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from stage4.common import digest, read
from stage6.offline import guard
from stage6c.draw import sha, encoded
from stage7.archive import _install, paths, unpack
from stage7.env import Env, command
from stage7.execute import ARMS, SPEC, scene, scope
from stage7.freeze import verify_lock
from stage7.scenes import BASE, PANELS, language
from stage7.score import analyze
from stage7.trial import stamp, verify

FOLDER = BASE / "confirm"
FPS, HOLD = 20, 32
SIZE = (1440, 960)
SIDES = ("fixed", "full")
NAMES = {"clean": "Nominal closure", "delay": "Delayed closure",
         "random": "Random shift and delay", "object": "Held-out meshes",
         "platform": "New platform task"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def audited():
    """Authenticate the complete grid before consulting individual outcomes."""
    files = ("audit.json", "results.json", "rows.json", "setup.json")
    for name in files:
        require((FOLDER/name).is_file(), "Missing final audit or results")
    locked = verify_lock()
    proof = read(FOLDER/"audit.json")
    require(proof["ok"] is True and proof["lock"] == locked and
            read(FOLDER/"setup.json") == dict(arms=list(ARMS), lock=locked), "Unverified study")
    design = read(SPEC)
    grid = scope(False)
    keys = [(p, t, i, s) for p in PANELS for t, i, s in
            product(design["paired"]["tasks"], grid[p], design["paired"]["seeds"])]
    manifest = proof["case_sha256"]
    require(proof["cases"] == len(keys) == 3520 and proof["scored"] == len(keys)*len(ARMS)
            and set(manifest) == {"/".join(map(str, key)) for key in keys}, "Incomplete case proof")
    for p in PANELS:
        wanted = [paths(FOLDER/p, t, i, s) for q, t, i, s in keys if q == p]
        for j, pattern in enumerate(("cases/*.json", "traces/*.npz")):
            require(set(FOLDER.joinpath(p).glob(pattern)) == {w[j] for w in wanted}, "Case grid mismatch")
    rows = read(FOLDER/"rows.json")
    result = analyze(rows, ARMS, design)
    require(encoded(result) == (FOLDER/"results.json").read_bytes(), "Scores changed after audit")
    index = {key: {} for key in keys}
    for row in rows:
        key = tuple(row[k] for k in ("panel", "task", "init", "seed"))
        index[key][row["arm"]] = row["success"]
    # Bind each scored boolean to its audited marker, not just the summary count.
    for key in keys:
        panel, task, init, seed = key
        marker, trace = paths(FOLDER/panel, task, init, seed)
        raw = marker.read_bytes()
        require(sha(raw) == manifest["/".join(map(str, key))], "Changed case marker")
        case = json.loads(raw)
        require(case["lock"] == locked and set(case["arms"]) == set(ARMS)
                and all(case["arms"][a]["success"] is index[key][a] for a in ARMS)
                and case["trace_sha256"] == digest(trace), "Case or trace differs from audit")
    hashes = {name: digest(FOLDER/name) for name in files}
    return index, result, manifest, dict(lock=locked, files=hashes)


def choose(index):
    """Show both sides of the comparison, then fill in any uncovered panels."""
    ordered = sorted(index, key=lambda k: (PANELS.index(k[0]), *k[1:]))
    require({k[0] for k in ordered} == set(PANELS), "Expected every panel")
    # Prefer a native discordance, then one that also distinguishes scripted transfer.
    def rank(k):
        r = index[k]
        return (k[0] not in PANELS[:2], r["script"] == r["full"], PANELS.index(k[0]), *k[1:])
    picks = []
    for success, fixed in ((True, False), (False, True)):
        group = [k for k in ordered if index[k]["full"] == success and index[k]["fixed"] == fixed]
        if group:
            picks.append(min(group, key=rank))
    if not any(not index[k]["full"] for k in picks):
        failures = [k for k in ordered if not index[k]["full"]]
        if failures:
            picks.append(min(failures, key=rank))
    # One representative of each remaining condition. Prefer a displayed
    # disagreement with the script, then the first matched start in grid order.
    for p in PANELS:
        if not any(k[0] == p for k in picks):
            group = [k for k in ordered if k[0] == p]
            picks.append(min(group, key=rank))
    return sorted(picks, key=lambda k: PANELS.index(k[0]))


def replay(env, key, data, row, initial_hash):
    """Replay applied actions once, comparing every observable and both query views."""
    p, t, i, _, _ = key
    verify(data, key)
    require(row["steps"] == len(data["action"]) and row["queries"] == len(data["queries"]),
            "Clock mismatch")
    first = env.reset(init=i, task=t)
    require(initial_hash == row["initial_hash"] == stamp(first), "Reset digest mismatch")
    queries = {int(tick): j for j, tick in enumerate(data["queries"])}
    frames = np.empty((row["steps"] + 1, 256, 256, 3), dtype=np.uint8)

    def check(tick, obs):
        require(obs["task"] == language(p, t) and np.array_equal(obs["state"], data["state"][tick]),
                f"State or task mismatch at step {tick}")
        for v, name in enumerate(("image", "image2")):
            im = obs[name]
            require(im.shape == (256, 256, 3) and im.dtype == np.uint8, "Bad RGB")
            if tick in queries:
                require(np.array_equal(im, data["rgb"][queries[tick], v]), f"{name} drift at {tick}")
        frames[tick] = obs["image"]

    check(0, first)
    for j, action in enumerate(data["action"]):
        # These actions already contain the recorded gripper delay.
        (obs, reward, done, detail), = env.chunk(action[None], images=True)
        check(j+1, obs)
        require(detail["step"] == j+1 and done == data["done"][j] and reward == data["reward"][j]
                and bool(detail["is_success"]) == bool(data["reward"][j] > 0),
                f"Outcome mismatch at step {j+1}")
    require(done and bool(detail["is_success"]) == row["success"], "Terminal status mismatch")
    return frames


def matched(key, case_digest, initial):
    p, task, i, s = key
    marker, trace = paths(FOLDER/p, task, i, s)
    require(digest(marker) == case_digest, "Selected marker changed")
    case = read(marker)
    require(digest(trace) == case["trace_sha256"] and initial == case["initial_hash"],
            "Selected trace or reset changed")
    context = scene(p, task, i, s, False)
    require(context == tuple(case[k] for k in ("panel", "task", "init", "seed", "delay")),
            "Selected identity mismatch")
    data = unpack(trace)
    frames = []
    with Env("rep1", p) as env:
        for arm in SIDES:
            row = case["arms"][arm]
            donor = row["owner"]
            require(case["arms"][donor]["owner"] == donor, "Unaudited indirect reuse")
            frames.append(replay(env, context, data[donor], row, initial))
    return case, frames

# Display both trials on the same 20 Hz clock. The shorter one freezes only
# after its actual terminal observation. The bounds checks catch text overflow.
BG, WHITE, DIM = "#0E1C29", "#F7FAFF", "#B9CDDE"
TEAL, GOLD, LINE = "#76E5CE", "#FFCF85", "#344D61"


@lru_cache(maxsize=48)
def _font(size, bold):
    filename = "segoeuib.ttf" if bold else "segoeui.ttf"
    return ImageFont.truetype("C:/Windows/Fonts/" + filename, size)


def _text(draw, x, y, text, width, size, color=WHITE, bold=False, right=False):
    font = _font(size, bold)
    while font.getlength(text) > width and size > 15:
        size -= 1
        font = _font(size, bold)
    require(font.getlength(text) <= width, "Text does not fit: " + text)
    draw.text((x, y), text, fill=color, font=font, anchor="rt" if right else "lt")


def _banner(draw, badge):
    _text(draw, 56, 24, "SmolVLA    /    Stage 7    /    Robot manipulation", 750, 23, TEAL, True)
    _text(draw, 1384, 26, badge, 565, 18, DIM, True, True)


def scoreboard(result):
    frame = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(frame)
    _banner(d, "LIBERO-OBJECT    /    SIMULATION ONLY    /    2 CHECKPOINTS")
    _text(d, 56, 100, "Success on matched starts", 1100, 54, WHITE, True)
    _text(d, 56, 191, "Primary comparison uses the same 640 starts in two gripper conditions, with two policies.",
          1328, 26, DIM)
    columns = (("fixed", "Fixed 42 mm"), ("direct", "Visual only"), ("script", "Scripted carry"), ("full", "Full model"))
    for col, (arm, name) in enumerate(columns):
        _text(d, 640+248*col, 280, name, 235, 24, TEAL if arm == "full" else DIM, True, True)
    for n, p in enumerate(("primary", *PANELS)):
        y = 330+72*n
        if n == 0:
            d.rounded_rectangle((40, y-12, 1400, y+45), radius=10, fill="#203C50")
        if n == 3:
            d.line((56, y-22, 1384, y-22), fill=LINE, width=2)
        table = result["primary" if n == 0 else "panels"]
        scores = (table if n == 0 else table[p])["arms"]
        _text(d, 56, y, "Primary" if n == 0 else NAMES[p], 342, 26, WHITE, True)
        for col, (arm, _) in enumerate(columns):
            rec = scores[arm]
            value = f"{rec['success']} / {rec['n']}"
            _text(d, 640+248*col, y, value, 235, 27, TEAL if arm == "full" else WHITE, True, True)
    passed = result["passed"]
    verdict = ("All registered criteria passed" if passed else "Registered criteria not met")
    _text(d, 56, 785, verdict, 1328, 31, TEAL if passed else GOLD, True)
    _text(d, 56, 850, "The last three panels are exploratory. Selected replays illustrate behavior after scoring.",
          1328, 24, DIM)
    _text(d, 56, 893, "Success is the simulator trigger. The platform task does not require a sustained release.",
          1328, 24, DIM)
    return frame.tobytes()


def _base(index, total, case, panel_scores):
    p = case["panel"]
    frame = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(frame)
    _banner(d, "SIMULATION REPLAY    /    20 Hz    /    MATCHED START")
    text = language(p, case["task"]).replace("pick up the ", "Place the ").replace(" and place it ", " ")
    title = f"{index:02d} / {total:02d}    {text.replace('bbq', 'BBQ')}"
    _text(d, 56, 64, title, 891, 36, WHITE, True)
    _text(d, 1384, 73, NAMES[p], 400, 23, GOLD if p in PANELS[2:] else DIM, True, True)
    d.line((56, 113, 1384, 113), fill=LINE, width=2)
    for j, arm in enumerate(SIDES):
        x = 56 + 688*j
        name = "Fixed 42 mm grasp" if arm == "fixed" else "Full world model"
        rec = panel_scores[arm]
        _text(d, x, 129, name, 335, 25, WHITE, True)
        _text(d, x+640, 133, f"Panel successes    {rec['success']} / {rec['n']}",
              300, 20, DIM, False, True)
    d.line((56, 893, 1384, 893), fill=LINE, width=2)
    meta = f"SCENE {case['task']:02d}    /    ROW {case['init']:03d}    /    SEED {case['seed']}"
    meta += f"    /    DELAY {case['delay']}"
    _text(d, 56, 918, meta, 495, 19, DIM, True)

    def verdict(arm):
        return "success" if case["arms"][arm]["success"] else "timeout"

    others = f"Off screen     Visual only  ·  {verdict('direct')}      /      Scripted carry  ·  {verdict('script')}"
    _text(d, 1384, 916, others, 820, 21, DIM, False, True)
    return frame


def _phase(row, step, delay):
    start = row["first_delayed"]
    if start is not None and start <= step < start + delay:
        return "Gripper closure blocked", GOLD
    labels = {"align": "Align command", "close": "Close command", "settle": "Settle command",
              "carry": "Transfer command"}
    events = [(time, labels[tag]) for tag, time in row["events"] if tag in labels and time <= step]
    events += [(time, "Retry") for time in row["retries"] if time <= step]
    if events:
        tick, event = max(events, key=lambda x: x[0])
        return f"{event} at {tick}", TEAL
    return "Policy approach", DIM


def frames(index, total, case, pair, scores):
    base = _base(index, total, case, scores)
    length = max(len(f) for f in pair)
    previous = [None, None]
    for tick in range(length + HOLD):
        out = base.copy()
        d = ImageDraw.Draw(out)
        for j, arm in enumerate(SIDES):
            rec = case["arms"][arm]
            n = rec["steps"]
            x = 56+688*j
            step = min(tick, n)
            if tick <= n:
                previous[j] = Image.fromarray(cv2.resize(pair[j][step], (640, 640), interpolation=cv2.INTER_CUBIC))
            out.paste(previous[j], (x, 168))
            d.rectangle((x, 810, x+639, 815), fill=LINE)
            if step:
                d.rectangle((x, 810, x+round(640*step/280)-1, 815), fill=TEAL)
            if step == n:
                label, color = ("Success", TEAL) if rec["success"] else ("Timeout", GOLD)
                status = f"{label} at step {step}"
                timer = "Final frame held" if tick > n else "Terminal observation"
            else:
                status, color = _phase(rec, step, case["delay"])
                timer = f"Step {step:03d} / 280"
            _text(d, x, 837, status, 392, 23, color, True)
            _text(d, x+640, 839, timer, 233, 20, DIM, False, True)
        yield out.tobytes()

def _commands(path):
    # Resolve the wheel's bundled executable directly, without probing PATH
    # or accepting an executable override from the process environment.
    import imageio_ffmpeg
    from imageio_ffmpeg._definitions import get_platform, FNAME_PER_PLATFORM
    binary = Path(imageio_ffmpeg.__file__).resolve().parent/"binaries"/FNAME_PER_PLATFORM[get_platform()]
    require(binary.is_file(), "Missing local FFmpeg binary")
    base = [str(binary), "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror"]
    encode = base + ["-n", "-protocol_whitelist", "pipe", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "pipe:0",
                     "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "17",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    decode = base + ["-progress", "pipe:1", "-nostats", "-protocol_whitelist", "file",
                     "-threads", "2", "-i", str(path), "-an", "-f", "null", "-"]
    return encode, decode


def _offline(commands):
    # The ordinary simulator-only hook rejects FFmpeg. Permit exactly two
    # fixed local codec invocations plus the unprivileged evaluation workers.
    allowed = list(commands) + [command("rep1", p, False) for p in PANELS]
    def audit(event, args):
        if event == "subprocess.Popen":
            exe, argv = args[:2]
            if any(exe in (None, item[0]) and argv in (item, subprocess.list2cmdline(item))
                   for item in allowed):
                return
            raise PermissionError("Replay process not allowed")
        guard(event, args)
    sys.addaudithook(audit)


def _encode(commands, stream):
    encode, decode = commands
    n = 0
    with subprocess.Popen(encode, stdin=subprocess.PIPE) as proc:
        for rgb in stream:
            require(len(rgb) == SIZE[0]*SIZE[1]*3, "Wrong video frame dimensions")
            proc.stdin.write(rgb)
            n += 1
        proc.stdin.close()
        require(proc.wait() == 0, "Video encoder failed")
    progress = subprocess.run(decode, check=True, stdout=subprocess.PIPE, text=True).stdout
    meta = dict(line.split("=", 1) for line in progress.splitlines() if "=" in line)
    require(n and meta["progress"] == "end" and int(meta["frame"]) == n
            and abs(int(meta["out_time_us"])/1e6 - n/FPS) < .1, "Decoded movie length mismatch")
    return n


def _stream(keys, result, manifest, clips):
    initial = {(row["panel"], row["task"], row["init"]): row["initial_hash"]
               for row in read(BASE/"initial.json")["samples"]}
    for j, key in enumerate(keys, 1):
        name = "/".join(map(str, key))
        case, pair = matched(key, manifest[name], initial[key[:3]])
        count = max(map(len, pair)) + HOLD
        rec = dict(key=name, marker_sha256=manifest[name], trace_sha256=case["trace_sha256"],
                   initial_hash=case["initial_hash"], frames=count, delay=case["delay"],
                   arms={arm: dict(owner=r["owner"], success=r["success"], steps=r["steps"])
                         for arm, r in case["arms"].items()})
        clips.append(rec)
        print("Verified both sides", name, "frames", count, flush=True)
        yield from frames(j, len(keys), case, pair, result["panels"][key[0]]["arms"])
    summary = scoreboard(result)
    for _ in range(8*FPS):
        yield summary


def main():
    cv2.setNumThreads(1)
    require(FOLDER.is_dir(), "No confirmation archive")
    out = FOLDER/"demo.mp4"
    sidecar = FOLDER/"demo.json"
    with TemporaryDirectory(dir=FOLDER, prefix=".replay-") as work:
        tmp = Path(work)/"demo.mp4"
        commands = _commands(tmp)
        _offline(commands)
        index, result, manifest, evidence = audited()
        keys = choose(index)
        clips = []
        count = _encode(commands, _stream(keys, result, manifest, clips))
        require(count == sum(c["frames"] for c in clips) + 8*FPS, "Composition length mismatch")
        require(all(digest(FOLDER/name) == h for name, h in evidence["files"].items()),
                "Audit changed during rendering")
        report = dict(**evidence, clips=clips, fps=FPS, size=list(SIZE), frames=count,
                      hold=HOLD, summary_frames=8*FPS, video_sha256=digest(tmp),
                      script_sha256=digest(Path(__file__)), encoder_sha256=digest(commands[0][0]))
        if sidecar.exists():
            require(sidecar.read_bytes() == encoded(report), "Existing demo provenance differs")
        _install(out, tmp.read_bytes())
        _install(sidecar, encoded(report))
        print(out, count, "frames", count/FPS, "seconds", flush=True)


if __name__ == "__main__":
    main()
