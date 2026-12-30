"""Paired simulation film from the archived third replication. No new policy calls."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
from PIL import Image, ImageDraw
from stage4.common import ROOT, digest, read
from stage6.offline import guard
from stage6c.draw import encoded
from stage7 import demo as d
from stage7.archive import _install, paths, unpack
from stage7c.env import Env, command
from stage7c.execute import OUT, scene, checked
from stage7c.recheck import check
from stage7c.score import PANELS

EVIDENCE = ROOT / "stage7c/evidence"
STUDIES = ("stage7", "stage7b", "stage7c")
HEAD = 5*d.FPS
END = 11*d.FPS


def offline(commands):
    allowed = list(commands) + [command(p) for p in PANELS]
    def audit(event, args):
        if event == "subprocess.Popen":
            exe, argv = args[:2]
            if any(exe in (None, cmd[0]) and argv in (cmd, subprocess.list2cmdline(cmd))
                   for cmd in allowed):
                return
            raise PermissionError("Unexpected replay command")
        guard(event, args)
    sys.addaudithook(audit)


def intro():
    im = Image.new("RGB", d.SIZE, d.BG)
    draw = ImageDraw.Draw(im)
    d._banner(draw, "SIMULATION ONLY    /    LIBERO-OBJECT    /    RTX 5080")
    d._text(draw, 56, 144, "Can a learned model improve grasping?", 1328, 61, d.WHITE, True)
    d._text(draw, 56, 254, "One robot, one initial state, two controllers. Replays run at 20 Hz.", 1328, 32, d.DIM)
    for j, (title, a, b) in enumerate([
        ("Fixed 42 mm grasp", "Approach with a lift guard.", "Use the original SmolVLA placement."),
        ("Calibrated world model", "Forecast contact and object motion.", "Choose a grasp and adjust placement.")]):
        left = 56+688*j
        draw.rounded_rectangle((left,370,left+640,650), radius=16, fill="#203c50")
        for y, text in enumerate((title, a, b)):
            d._text(draw,left+26,415+74*y,text,588,32 if y==0 else 27,
                    d.TEAL if not y else d.WHITE, not y)
    d._text(draw, 56, 769, "Study 3    /    Selected examples include both successes and failures.", 1328,31,d.GOLD,True)
    d._text(draw, 56, 835, "The shorter replay holds its last frame. Aggregate results follow the examples.", 1328,27,d.DIM)
    return im.tobytes()


def card(studies, final):
    im = Image.new("RGB", d.SIZE, d.BG)
    draw = ImageDraw.Draw(im)
    d._banner(draw, "LIBERO    /    SIMULATION ONLY    /    SINGLE RTX 5080")
    first, second, third = studies
    title = "Three independent layout samples" if final else "Study 3    /    Success on matched starts"
    d._text(draw,56,98,title,1328,51,d.WHITE,True)
    subtitle = ("Each study has its own denominator. Only Study 3 uses calibrated predictions." if final else
                "960 primary layouts, two policies and two gripper conditions. Three separate transfer tests.")
    d._text(draw,56,190,subtitle,1328,26,d.DIM)
    if final:
        data = [("Study "+str(j+1), r["primary"]) for j,r in enumerate(studies)]
    else:
        data = [("Primary",third["primary"])] + [(d.NAMES[p],third["panels"][p]) for p in PANELS]
    cols = [("fixed","Fixed 42 mm"),("script","Scripted carry"),("prior","Training means"),("full","Full model")]
    for j,(key,name) in enumerate(cols):
        d._text(draw,628+252*j,262,name,236,25,d.TEAL if key=="full" else d.DIM,True,True)
    for j,(label, group) in enumerate(data):
        y = 320+64*j
        if j == (2 if final else 0):
            draw.rounded_rectangle((40,y-10,1400,y+44),radius=10,fill="#203c50")
        if j == 3:
            draw.line((56,y-14,1384,y-14),fill=d.LINE,width=2)
        d._text(draw,56,y,label,340,25,d.WHITE,True)
        for k,(key,_) in enumerate(cols):
            row = group["arms"][key]
            d._text(draw,628+252*k,y,f"{row['success']} / {row['n']}",240,27,
                    d.TEAL if key=="full" else d.WHITE,True,True)
    if final:
        statuses = "      ".join(f"Study {j+1}    {'PASS' if r['passed'] else 'INCOMPLETE CRITERIA'}"
                                for j,r in enumerate(studies))
        d._text(draw,56,555,statuses,1328,29,d.GOLD,True)
        lines = ["Study 1 beat fixed and direct vision. Study 2 missed the task interval for scripted carry.",
                 "Study 3 requires gains over all three controls. Training means are a descriptive comparison.",
                 "The same ten tasks and two checkpoints limit generalization. No physical robot was tested."]
    else:
        lines = []
        for name,title in (("fixed","fixed grasp"),("script","scripted carry")):
            c=third["primary"]["comparisons"]["full_minus_"+name]
            lo,hi=c["ci95_pp"]
            lines.append(f"Full vs {title}     {c['pp']:+.2f} pp     95% task interval [{lo:+.2f}, {hi:+.2f}]     paired p = {c['p_greater']:.4g}")
        lines.append("Transfer results are descriptive. Platform success counts first qualifying contact.")
    for j,line in enumerate(lines):
        d._text(draw,56,737+62*j,line,1328,25,d.TEAL if not j else d.DIM,not j)
    return im.tobytes()


def stream(index, studies, manifest, initial, clips):
    keys = d.choose(index)
    start = intro()
    for _ in range(HEAD):
        yield start
    for j,key in enumerate(keys,1):
        p,t,i,s = key
        label="/".join(map(str,key))
        marker, trace = paths(OUT/p,t,i,s)
        case=read(marker)
        d.require(digest(marker)==manifest[label] and digest(trace)==case["trace_sha256"],"Replay provenance")
        d.require(all(row["success"] is index[key][a] for a,row in case["arms"].items()),"Score mismatch")
        context = scene(p,t,i,s)
        d.require(context == tuple(case[k] for k in ("panel","task","init","seed","delay")), "Wrong case")
        raw = unpack(trace)
        pair = []
        with Env(p) as env:
            for a in d.SIDES:
                arm=case["arms"][a]
                pair.append(d.replay(env,context,raw[arm["owner"]],arm,initial[key[:3]]))
        frames=max(map(len,pair))+d.HOLD
        clips.append(dict(key=label,frames=frames,success=index[key],marker_sha256=manifest[label],
                          initial_hash=initial[key[:3]],trace_sha256=digest(trace)))
        print("Verified matched replay", label, frames, flush=True)
        yield from d.frames(j,len(keys),case,pair,studies[-1]["panels"][p]["arms"])
    for final in (False,True):
        page=card(studies,final)
        for _ in range(END):
            yield page


def main():
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=OUT, prefix=".movie-") as work:
        target=Path(work)/"demo.mp4"
        commands=d._commands(target)
        offline(commands)
        current=check()
        locked, initial=checked()
        audit=read(EVIDENCE/"audit.json")
        d.require(audit["ok"] and locked==audit["lock"], "Incomplete third audit")
        studies=[read(ROOT/s/"evidence/results.json") for s in STUDIES]
        d.require(studies[-1]==current,"Archive differs")
        index={}
        for row in json.loads(gzip.decompress((EVIDENCE/"rows.json.gz").read_bytes())):
            tag=tuple(row[k] for k in ("panel","task","init","seed"))
            index.setdefault(tag,{})[row["arm"]]=row["success"]
        clips=[]
        count=d._encode(commands,stream(index,studies,audit["case_sha256"],initial,clips))
        d.require(count==HEAD+sum(c["frames"] for c in clips)+2*END,"Frame accounting")
        receipt=dict(lock=locked,manifests={k:digest(ROOT/k/"evidence/manifest.json") for k in STUDIES},
                     clips=clips,size=d.SIZE,fps=d.FPS,frames=count,intro=HEAD,card=END,
                     script_sha256=digest(Path(__file__)),renderer_sha256=digest(Path(d.__file__)),
                     encoder_sha256=digest(commands[0][0]),video_sha256=digest(target))
        _install(OUT/"demo.mp4",target.read_bytes())
        _install(OUT/"demo.json",encoded(receipt))
        print("Replay, counts and decode verified", count, "frames", count/d.FPS, "seconds")


if __name__=="__main__":
    main()
