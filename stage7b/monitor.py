"""Metadata-only status for the locked, independent intervention."""
from time import sleep, monotonic, time
from pathlib import Path
from stage7.monitor import _count, _date, _row, _files, publish

BASE = Path(__file__).resolve().parents[1] / "runs/stage7b"


def board(base):
    conf = base / "confirm"
    panels = [_count(title, _files(conf / name / "cases"), 1920, "个配对案例")
              for name, title in (("clean", "正常闭合"), ("delay", "首次闭合延迟 14 步"))]
    review = [_count(title, [conf / name], 1) for name, title in
              (("audit.json", "逐回合审计"), ("results.json", "统计复算"))]
    checks = [_count("起点双次重置核对", _files(base / "parts"), 20, "组")]
    total = sum(x.count for x in panels)
    done = all(not r.error and r.count == r.target for r in checks + panels + review)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30"><title>SmolVLA · 第七阶段归因验证</title>
<style>body{{background:#102c39;color:#effaff;font:16px/1.65 'Segoe UI',sans-serif;max-width:840px;
margin:auto;padding:4%}}h1,strong{{font-size:clamp(24px,4vw,36px)}}strong,.ready,header{{color:#85edd5}}
li{{list-style:none;padding:14px 0;border-bottom:1px solid #355363}}ul{{padding:0}}
small,footer,p{{color:#bdd2df}}small{{margin-left:12px}}progress{{width:100%;height:10px;accent-color:#5ccca8}}
.amount{{text-align:right}}.warn{{color:#ffa873}}</style>
<header>SMOLVLA　/　第七阶段　·　本地 RTX 5080</header><h1>同一套搬运程序，开关学习模块</h1>
<p>首轮八组方法的 3,520 个配对案例已全部审计。下方显示独立补验进度。</p>
<strong>{total:,} / 3,840</strong>　个配对案例
<ul>{''.join(_row(row) for row in checks+panels+review)}</ul>
<p>本轮另取 960 个物理起点，每个起点使用两种微调权重和两种工况。四组方法在每个案例内配对。只统计文件，未读取成绩。记录齐全后仍需核对统计判据。</p>
<footer>上次扫描　{_date(time())}　·　每 30 秒刷新。页面保留最后一次快照。</footer></html>""", done


if __name__ == "__main__":
    end = monotonic() + 12 * 3600
    while monotonic() < end:
        html, done = board(BASE)
        try:
            publish(BASE / "progress.html", html)
            if done:
                break
        except PermissionError:
            pass
        sleep(25)
