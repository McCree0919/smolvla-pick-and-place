"""Make a labeled, synchronized public-facing clip from the first protocol pair."""
import json, subprocess, argparse
from pathlib import Path
import imageio_ffmpeg

def label(text,x,y,size,color="F0F6FA",when=None,strong=False):
    font="segoeuib" if strong else "segoeui"
    file=f"C\\:/Windows/Fonts/{font}.ttf"
    filt=f"drawtext=fontfile='{file}':text='{text}':x={x}:y={y}:fontsize={size}:fontcolor=0x{color}"
    return filt+(f":enable='{when}'" if when else "")

def demo(run,output):
    report=json.loads((run/"report.json").read_text())
    pair=report["pairs"][0]
    n=report["n_pairs"]
    total=max(pair[k]["steps"] for k in ("base","change"))+1
    filters=[]
    tracks=[]
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y"]
    for i,k in enumerate(("base","change")):
        spec=pair[k]
        cmd.extend(["-i",str(run/spec["video"])])
        track=f"[{i}:v]crop=256:256:0:0,scale=512:512:flags=lanczos"
        more=total-(spec["steps"]+1)+30
        track+=f",tpad=stop_mode=clone:stop={more}[v{i}]"
        tracks.append(track)
    tracks.append("[v0]pad=528:512:0:0:color=0x0D2130[padded]")
    filters.append("[padded][v1]hstack=inputs=2,pad=1088:782:32:148:color=0x0D2130")
    filters.extend([
        label("SmolVLA    /    LIBERO-Object",32,22,23,"8AC8C6",strong=True),
        label(f"SIMULATION    /    INIT {pair['init']:02d}    /    20 Hz","w-tw-32",24,18,"A7BDCE",strong=True),
        label("Pick up the butter and place it in the basket",32,59,33,strong=True)
    ])
    for i,k in enumerate(("base","change")):
        x=32+i*528
        r=pair[k]
        count=report[k]["successes"]
        accent="FFBC83" if i==0 else "70E0CB"
        horizon=50 if i==0 else 10
        filters.append(label(f"Replan every {horizon} steps",x,111,22,accent,strong=True))
        filters.append(label(f"{count}/{n} successful trials",x,718,22,accent,strong=True))
        filters.append(label(f"Runs until step {r['steps']}",x,675,22,"BBCFDD",f"lt(n,{r['steps']})"))
        flag="Success" if r["success"] else "Timeout"
        filters.append(label(f"{flag} at step {r['steps']}   /   final frame held",x,675,21,
                             "70E0CB" if r["success"] else "FFBC83",f"gte(n,{r['steps']})",True))
    filters.append(label("Same checkpoint and starting pose   /   fixed camera   /   simulated time",32,754,16,"A7BDCE"))
    cmd.extend(["-filter_complex",";".join(tracks+[",".join(filters)]),"-threads","2","-c:v","libx264",
                "-preset","fast","-crf","18","-pix_fmt","yuv420p","-an","-movflags","+faststart",str(output)])
    subprocess.run(cmd,check=True)
    frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(output))
    assert frames==total+30
    print(output,frames,seconds,output.stat().st_size)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    demo(a.run,a.output)
