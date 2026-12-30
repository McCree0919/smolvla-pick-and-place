"""Paired SmolVLA rollout report. No third-party dependencies or network calls."""
import argparse
import hashlib
import html
import json
import math
import os
import random
from pathlib import Path
from urllib.parse import quote


RESAMPLES = 20_000
BOOT_SEED = 2026
OUTCOMES = {"gain": "新增成功", "loss": "由成功转为失败", "both": "均成功", "neither": "均失败"}


def positive_number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def load_run(path):
    data = path.read_bytes()
    rows = {}
    arm = None
    for index, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{index}"
        try:
            r = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{where}: corrupt JSON") from exc
        if not isinstance(r, dict) or not isinstance(r.get("arm"), str) or not r["arm"].strip():
            raise ValueError(f"{where}: missing arm")
        if arm is not None and r["arm"] != arm:
            raise ValueError(f"{where}: mixed arms")
        arm = r["arm"]
        key = tuple(r.get(k) for k in ("task", "init", "seed"))
        if not all(type(x) is int and x >= 0 for x in key):
            raise ValueError(f"{where}: expected non-negative integer task, init, seed")
        if key in rows:
            raise ValueError(f"{where}: duplicate pair key {key}")
        if type(r.get("success")) is not bool or type(r.get("steps")) is not int or r["steps"] < 0:
            raise ValueError(f"{where}: invalid success or steps")
        lat = r.get("latencies_ms")
        if not isinstance(lat, list) or not all(map(positive_number, lat)):
            raise ValueError(f"{where}: invalid latencies_ms")
        if r.get("gpu_mib") is not None and not positive_number(r["gpu_mib"]):
            raise ValueError(f"{where}: invalid gpu_mib")
        video = r.get("video")
        if video is not None:
            if not isinstance(video, str) or Path(video).anchor or Path(video).suffix.lower() != ".mp4":
                raise ValueError(f"{where}: need a relative MP4 path")
        rows[key] = r
    if not rows:
        raise ValueError(f"{path}: no trials")
    return rows, hashlib.sha256(data).hexdigest()


def quantile(values, p):
    if not values:
        return None
    a = sorted(values)
    pos = (len(a) - 1) * p
    i = math.floor(pos)
    return a[i] + (pos - i) * (a[math.ceil(pos)] - a[i])


def exact_mcnemar(gain, loss):
    """Two-sided exact conditional binomial test, using discordant pairs."""
    n = gain + loss
    tail = sum(math.comb(n, k) for k in range(min(gain, loss) + 1))
    return min(1.0, 2 * tail / (1 << n))


def paired_interval(differences):
    """Percentile bootstrap on matched binary outcome differences, in points."""
    if len(set(differences)) == 1:
        return [100 * differences[0]] * 2
    rng = random.Random(BOOT_SEED)
    n = len(differences)
    draws = [100 * sum(rng.choices(differences, k=n)) / n for _ in range(RESAMPLES)]
    return [quantile(draws, p) for p in (0.025, 0.975)]


def metrics(items):
    lat = [x for r in items for x in r["latencies_ms"]]
    gpu = [r["gpu_mib"] for r in items if r.get("gpu_mib") is not None]
    hits = sum(r["success"] for r in items)
    return {
        "successes": hits, "n": len(items), "success_rate": hits / len(items),
        "mean_steps": sum(r["steps"] for r in items) / len(items),
        "latency_count": len(lat), "p50_ms": quantile(lat, .50),
        "p95_ms": quantile(lat, .95), "peak_gpu_mib": max(gpu, default=None),
    }


def summarize(base, change, expected, output_dir):
    (a, ah), (b, bh) = load_run(base), load_run(change)
    if a.keys() != b.keys():
        raise ValueError(f"unpaired trials: only base {sorted(a.keys()-b.keys())[:4]}, "
                         f"only change {sorted(b.keys()-a.keys())[:4]}")
    if expected <= 0 or len(a) != expected:
        raise ValueError(f"expected {expected} pairs, received {len(a)}")
    if next(iter(a.values()))["arm"] == next(iter(b.values()))["arm"]:
        raise ValueError("inputs must use distinct arm names")

    def describe(rows, file, digest):
        return dict(arm=next(iter(rows.values()))["arm"], file=file.name, sha256=digest,
                    **metrics(rows.values()))

    def detail(row, file):
        vid = row.get("video")
        relpath = None
        if vid:
            src = (file.parent / vid).resolve()
            if src.is_file():
                relpath = Path(os.path.relpath(src, output_dir)).as_posix()
        return dict(success=row["success"], steps=row["steps"], video=relpath,
                    video_missing=bool(vid and relpath is None),
                    p95_ms=quantile(row["latencies_ms"], .95))

    counts = dict.fromkeys(OUTCOMES, 0)
    pairs, differences = [], []
    for key in sorted(a):
        ok_a, ok_b = a[key]["success"], b[key]["success"]
        name = ("both" if ok_b else "loss") if ok_a else ("gain" if ok_b else "neither")
        counts[name] += 1
        differences.append(int(ok_b) - int(ok_a))
        pairs.append(dict(task=key[0], init=key[1], seed=key[2], outcome=name,
                          base=detail(a[key], base), change=detail(b[key], change)))
    return {
        "n_pairs": len(pairs), "base": describe(a, base, ah), "change": describe(b, change, bh),
        "counts": counts, "delta_pp": 100 * sum(differences) / len(pairs),
        "ci95_pp": paired_interval(differences),
        "bootstrap": dict(method="paired_percentile", resamples=RESAMPLES, seed=BOOT_SEED),
        "mcnemar_exact_p": exact_mcnemar(counts["gain"], counts["loss"]),
        "pairs": pairs,
    }


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f6f7f8;color:#152a39;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1080px,94%);margin:34px auto 60px}header{display:flex;align-items:center;justify-content:space-between;color:#15645f;letter-spacing:.12em;text-transform:uppercase;font:700 12px/1.4 monospace}
h1{font-size:clamp(25px,4vw,38px);margin:17px 0 2px;letter-spacing:-.025em}h2{font-size:19px;margin:30px 0 11px}p{margin:5px 0 10px}small,.note{font-size:13px;color:#53687a}
.hero{background:#122e41;color:white;border-radius:15px;padding:24px 30px;margin-top:20px;display:grid;gap:22px;grid-template-columns:1.2fr 1fr 1fr;align-items:center}
.hero span{font-size:14px;color:#bfd5db}.hero strong{display:block;line-height:1.35;font-size:clamp(26px,4vw,42px)}.hero small{color:#d0e5eb}.hero .delta{color:#91efe0}.hero .negative{color:#ffb497}
.panel{background:white;border:1px solid #dce3e8;border-radius:12px;padding:19px;overflow:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}th,td{padding:11px;border-bottom:1px solid #e5ebee}
th{font-weight:600;color:#445c6d}tr:last-child td{border:0}td:first-child,th:first-child{text-align:left}tr.selected{background:#eef9f7}
.bar{display:flex;width:100%;border-radius:6px;overflow:hidden;height:15px;margin-bottom:14px}.gain{--c:#00887c}.loss{--c:#c6522d}.both{--c:#4469a8}.neither{--c:#9aa7b1}
.bar i,.legend i{background:var(--c)}.legend{display:flex;flex-wrap:wrap;gap:12px 26px}.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:6px}.legend span{font-size:14px}
.key{font-size:13px;color:#354d5a}.ok{color:#007165}.fail{color:#ae421f}button{color:#006b65;font:inherit;font-size:13px;border:1px solid #aed4cf;border-radius:6px;background:#f1fbfa;padding:4px 10px;cursor:pointer}
button:hover,button:focus{background:#d7f5ef}video{display:block;width:100%;max-height:345px;background:#102330;border-radius:7px}
.videos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.caption{font-weight:600;margin-bottom:9px}.row{display:flex;gap:12px;align-items:center;justify-content:space-between;margin-bottom:12px}
code{display:block;font-size:12px;overflow-wrap:anywhere}footer{margin-top:26px;padding-top:15px;border-top:1px solid #cbd6da}summary{cursor:pointer}
@media(max-width:680px){.hero,.videos{grid-template-columns:1fr}.hero{padding:20px;gap:12px}.panel{padding:12px}.row{flex-wrap:wrap}}
@media print{body{background:white}.hero,.bar,.legend{print-color-adjust:exact}.panel{overflow:visible}.viewer,button{display:none}table{font-size:11px}td,th{padding:5px}}
"""


def report_html(summary):
    s = summary
    esc = html.escape
    a, b, n = s["base"], s["change"], s["n_pairs"]
    delta = s["delta_pp"]
    low, high = s["ci95_pp"]
    pval = s["mcnemar_exact_p"]
    counts = s["counts"]
    sign_class = "negative" if delta < 0 else "delta"

    def fmt(value):
        return "—" if value is None else f"{value:,.1f}"

    def rate(r, label):
        return (f'<div><span>{label}</span><strong>{r["success_rate"]:.1%}</strong>'
                f'<small>{r["successes"]} / {n} 次成功</small></div>')

    def metric_row(r):
        return (f'<tr><td>{esc(r["arm"])}</td><td>{fmt(r["mean_steps"])}</td>'
                f'<td>{r["latency_count"]}</td><td>{fmt(r["p50_ms"])}</td>'
                f'<td>{fmt(r["p95_ms"])}</td><td>{fmt(r["peak_gpu_mib"])}</td></tr>')

    def trial(r):
        state = '<b class="ok">成功</b>' if r["success"] else '<b class="fail">失败</b>'
        return f'<td>{state} · {r["steps"]} 步</td><td>{fmt(r["p95_ms"])}</td>'

    bar, legend, rows = [], [], []
    for tag, text in OUTCOMES.items():
        bar.append(f'<i class="{tag}" style="width:{counts[tag] / n:.6%}"></i>')
        legend.append(f'<span class="{tag}"><i></i>{text} <b>{counts[tag]}</b></span>')
    missing = 0
    for r in s["pairs"]:
        title = f'任务 {r["task"]} / 初态 {r["init"]} / 种子 {r["seed"]}'
        missing += sum(r[k]["video_missing"] for k in ("base", "change"))
        paths = [esc(quote(r[k]["video"] or "", safe="/")) for k in ("base", "change")]
        btn = "—"
        if any(paths):
            btn = (f'<button data-a="{paths[0]}" data-b="{paths[1]}" '
                   f'data-title="{title}">回放</button>')
        rows.append(f'<tr><td class="key">{title}</td>{trial(r["base"])}{trial(r["change"])}'
                    f'<td>{OUTCOMES[r["outcome"]]}</td><td>{btn}</td></tr>')
    warning = ""
    if low == high:
        warning = "所有配对的成功差值相同，重采样区间退化，无法据此判断总体误差为零。"
    note = f"有 {missing} 条录像路径指向缺失文件。" if missing else ""
    ptext = f"{pval:.4f}" if pval >= .0001 else "&lt; 0.0001"
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SmolVLA | 配对评估</title><style>{STYLE}</style></head>
<body><main><header><span>SmolVLA / LIBERO</span><span>{n} 组配对</span></header>
<h1>机械臂操作的闭环评估</h1>
<p class="note">基线 <b>{esc(a["arm"])}</b> 与实验组 <b>{esc(b["arm"])}</b> 使用相同的任务、初态编号和种子。</p>
<section class="hero">{rate(a,"基线成功率")}{rate(b,"实验组成功率")}
<div><span>成功率变化（百分点）</span><strong class="{sign_class}">{delta:+.1f}</strong>
<small>95% 区间 [{low:+.1f}, {high:+.1f}]</small></div></section>
<h2>同一初态下的结果</h2><section class="panel">
<div class="bar">{''.join(bar)}</div><div class="legend">{''.join(legend)}</div>
<p class="note">双侧精确 McNemar 检验 p = {ptext}。两组结果不一致的配对有 {counts["gain"] + counts["loss"]} 组。</p>
<p class="note">{warning}</p></section>
<h2>推理开销</h2><section class="panel"><table><thead><tr><th>策略</th><th>平均步数</th>
<th>延迟样本数</th><th>P50 (ms)</th><th>P95 (ms)</th><th>峰值显存 (MiB)</th></tr></thead>
<tbody>{metric_row(a)}{metric_row(b)}</tbody></table>
<p class="note">延迟按全部已记录的推理调用统计。平均步数含失败回合，提前失败可能缩短回合。</p></section>
<section class="viewer" hidden><h2>并排回放</h2><div class="panel">
<div class="row"><b id="title"></b><button id="play">从头播放</button></div>
<div class="videos"><div><div class="caption">基线</div><video id="a" controls muted playsinline preload="metadata"></video><small>无录像</small></div>
<div><div class="caption">实验组</div><video id="b" controls muted playsinline preload="metadata"></video><small>无录像</small></div></div></div></section>
<h2>各回合结果</h2><section class="panel"><table><thead><tr><th>任务 / 初态 / 种子</th>
<th>基线</th><th>P95 (ms)</th><th>实验组</th><th>P95 (ms)</th><th>变化</th><th>录像</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table><p class="note">{note}</p></section>
<footer class="note"><p>成功率变化等于实验组减去基线。按任务、初态与种子组成的配对进行 {RESAMPLES:,} 次有放回抽样，取 2.5% 和 97.5% 分位数，种子 {BOOT_SEED}。区间仅描述这些回合的抽样波动，未覆盖重新训练或新任务带来的不确定性。重复初态可能使区间偏窄。</p>
<details><summary>原始记录与 SHA-256 校验值</summary>
<code>{esc(a["file"])} · {a["sha256"]}</code><code>{esc(b["file"])} · {b["sha256"]}</code></details></footer>
</main><script>
const viewer=document.querySelector('.viewer'),buttons=document.querySelectorAll('button[data-title]');
function show(btn,scroll){{
  viewer.hidden=false;document.querySelector('#title').textContent=btn.dataset.title;
  document.querySelectorAll('.selected').forEach(row=>row.classList.remove('selected'));
  btn.closest('tr').classList.add('selected');
  for(const key of ['a','b']){{
    const v=document.getElementById(key),src=btn.dataset[key];
    v.pause();v.removeAttribute('src');if(src) v.src=src;
    v.hidden=!src;v.style.display=src?'block':'none';v.nextElementSibling.hidden=!!src;v.load();
  }}
  if(scroll)viewer.scrollIntoView({{behavior:'smooth'}});
}}
buttons.forEach(btn=>btn.onclick=()=>show(btn,true));
if(buttons.length)show(Array.from(buttons).find(b=>b.dataset.a&&b.dataset.b)||buttons[0],false);
document.querySelector('#play').onclick=()=>document.querySelectorAll('video[src]').forEach(v=>{{
  v.currentTime=0; v.play().catch(()=>v.controls=true);
}});
</script></body></html>"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("change", type=Path)
    parser.add_argument("--expected", type=int, required=True, help="number of matched pairs")
    parser.add_argument("--output", type=Path, required=True, help="output file stem")
    args = parser.parse_args(argv)
    try:
        summary = summarize(args.base, args.change, args.expected, args.output.parent)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                              allow_nan=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".html").write_text(report_html(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
