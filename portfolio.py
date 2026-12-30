"""Produce a portable single-file case study from an audited local run."""
import argparse, base64, json, hashlib
from pathlib import Path
import subprocess, tempfile
import imageio_ffmpeg
from audit import audit
from report import summarize, report_html

ROOT=Path(__file__).resolve().parent

def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def add_latency(doc,ckpt):
    path=ckpt/"latency.json"
    if not path.exists(): return doc
    metrics=load(path)
    if metrics["sha256"]!=load(ckpt/"training.json")["sha256"]: raise ValueError("Timing model mismatch")
    e,g=metrics["eager"],metrics["graph"]
    note=f"""<h2>同样的动作，推理需要多久</h2>
<section class="panel"><p>另取 5 个开发场景的 {metrics["queries"]} 组输入，交替测试两种推理方式。普通执行的中位耗时为 <b>{e["p50_ms"]:.1f} ms</b>，缓存 CUDA 执行图后为 <b>{g["p50_ms"]:.1f} ms</b>，按中位数折算加速 <b>{metrics["ratio_p50"]:.2f} 倍</b>。</p>
<p class="note">每次处理一组双相机和本体状态输入，输出完整的 50 步动作。计时包含数据传输，排除预热、图捕获、仿真和视频编码。共比较 {metrics["commands"]:,} 条七维动作，实际最大绝对差为 {metrics["max_abs"]:.6g}。正式评估两组都使用加速推理。</p></section>"""
    return doc.replace("<h2>推理开销</h2>",note+"<h2>推理开销</h2>")

def case_study(folder,output):
    valid=audit(folder)
    ckpt=ROOT/valid["checkpoint"]
    t=load(ckpt/"training.json")
    off=load(ckpt/"offline.json")
    assert valid["sha256"]==off["local_sha256"]==t["sha256"]
    assert hashlib.sha256((ROOT/"data/val.npz").read_bytes()).hexdigest()==off["val_sha256"]
    s=summarize(folder/"chunk50.jsonl",folder/"replan10.jsonl",valid["pairs"],folder)
    doc=report_html(s)
    media={}
    for pair in s["pairs"]:
        for key in ("base","change"):
            path=pair[key]["video"]
            assert path and not pair[key]["video_missing"]
            video=(folder/path).resolve()
            if not video.is_relative_to(folder.resolve()): raise ValueError(path)
            # Reduce the portable review copy only. Keep all frames, resolution and timing.
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                compact=Path(tmp)/"review.mp4"
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(video),
                                "-an","-c:v","libx264","-preset","fast","-threads","2","-crf","27",
                                "-movflags","+faststart",str(compact)],check=True)
                source_count=imageio_ffmpeg.count_frames_and_secs(str(video))[0]
                if source_count!=pair[key]["steps"]+1 or source_count!=imageio_ffmpeg.count_frames_and_secs(str(compact))[0]:
                    raise RuntimeError(f"Frame count mismatch for {video}")
                media[path]=base64.b64encode(compact.read_bytes()).decode("ascii")
    assert len(media)==2*valid["pairs"]
    rows=[json.loads(x) for x in (ckpt.parent/"metrics.jsonl").read_text().splitlines() if x.strip()]
    rows=[r for r in rows if 25<=r["step"]<=t["step"]]
    vmax=max(r["mean_loss"] for r in rows)
    pts=" ".join(f'{34+535*(r["step"]-25)/(t["step"]-25):.1f},{121-96*r["mean_loss"]/vmax:.1f}' for r in rows)
    a,b=off["base"],off["local"]
    ma,mb=a["motion_mae"],b["motion_mae"]
    acc_a,acc_b=a["gripper_accuracy"],b["gripper_accuracy"]
    c,d=valid["arms"]["chunk50"],valid["arms"]["replan10"]
    heading="""<h1>把黄油放入篮子</h1>
<p>机械臂通过固定相机、腕部相机和 8 维状态控制夹爪。两组使用同一份本地微调权重，每次都预测 50 步。基线连续执行 50 步，实验组执行 10 步就重新观察和规划。</p>"""
    detail=f"""<h2>单卡微调与独立示范检查</h2>
<section class="panel"><div class="videos"><div>
<b>训练损失 · 流匹配</b>
<svg viewBox="0 0 600 155" role="img" aria-label="训练损失曲线" style="width:100%;font:14px sans-serif">
<path d="M34 20V121H570" fill="none" stroke="#abc1c2"/>
<polyline points="{pts}" fill="none" stroke="#008277" stroke-width="3" stroke-linejoin="round"/>
<g fill="#395868"><text x="35" y="16">{vmax:.2f}</text><text x="569" y="98" text-anchor="end">{t["mean_loss"]:.3f}</text>
<text x="34" y="144">25 步</text><text x="569" y="144" text-anchor="end">{t["step"]:,} 步</text></g></svg>
<small>各点为训练日志所记区间的平均损失。曲线不代表任务成功率。</small></div>
<div><b>从示范中学到了什么</b><p>在额外 {len(b["by_episode"])} 条轨迹的 {off["frames"]} 帧上，每隔 10 帧重新预测。前六维动作平均绝对误差从 <b>{ma:.3f}</b> 变为 <b>{mb:.3f}</b>。夹爪开合方向准确率从 <b>{acc_a:.1%}</b> 变为 <b>{acc_b:.1%}</b>。</p>
<p class="note">此处比较原始基座与微调权重。闭环实验比较同一微调权重的两种执行方式。</p></div></div>
<p>RTX 5080 · 10 条训练轨迹 · {t["frames"]:,} 帧 · {t["trainable"]:,} 个可训练参数 · PyTorch 训练峰值 {t["gpu_mib"]/1024:.2f} GiB</p>
<details><summary>训练来源与适用范围</summary><p>从 lerobot/smolvla_base 出发，冻结视觉语言部分，更新状态投影和动作专家。使用 lerobot/libero 的全局归一化统计量。固定初态已排除与示范起点画面最接近的候选，但无法保证从未见过。这里的结果只覆盖单任务 MuJoCo 仿真，不代表实机或多任务表现。</p>
<code>model SHA-256 · {valid["sha256"]}</code>
<code>protocol SHA-256 · {valid["protocol_sha256"]}</code></details></section>"""
    cost=f"""<p class="note">基线共调用 {c["queries"]} 次模型，实验组调用 {d["queries"]} 次。共保存 {c["steps"]+d["steps"]:,} 步真实仿真转移，可取 {valid["windows"]:,} 个 8 步动作条件窗口。窗口相互重叠。尚未训练世界模型。</p>"""
    doc=doc.replace("<h1>机械臂操作的闭环评估</h1>",heading)
    doc=doc.replace("<h2>推理开销</h2>",detail+"<h2>推理开销</h2>"+cost)
    doc=doc.replace('<section class="viewer" hidden>', '<p class="note">每段视频左侧为固定相机，右侧为腕部相机。按仿真时间 20 Hz 播放。下表可切换全部配对场景。</p><section class="viewer" hidden>')
    doc=doc.replace("const viewer=",f"const recordings={json.dumps(media)};\nconst viewer=")
    doc=doc.replace("if(src) v.src=src;",'if(src) v.src="data:video/mp4;base64,"+recordings[src];')
    if not all(x in doc for x in ["<svg","const recordings=","+recordings[src]","把黄油放入篮子"]):
        raise RuntimeError("Report template changed")
    output.write_text(add_latency(doc,ckpt),encoding="utf-8")
    print(output,len(media),output.stat().st_size)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    case_study(args.run,args.output)
