"""Read file metadata only. No decoding of training, confirmation or audit results."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from stat import S_ISREG
from tempfile import NamedTemporaryFile
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/stage7/progress.html"
WATCH_SECONDS = 12 * 3600
PANELS = (("clean", "正常闭合", 1280), ("delay", "延迟闭合", 1280),
          ("random", "随机扰动", 320), ("object", "未见物体", 320),
          ("platform", "跨任务迁移到平台", 320))
BRANCH = re.compile(r"t[0-9]_i(?:[0-9]|[1-3][0-9])\.json")


@dataclass(frozen=True)
class Row:
    title: str
    count: int
    target: int
    unit: str
    latest: float | None
    error: bool = False


def _count(title, files, target, unit="份文件"):
    count, latest, error = 0, None, False
    try:
        for file in files:
            try:
                info = file.lstat()
            except FileNotFoundError:
                continue
            if S_ISREG(info.st_mode) and info.st_size > 0:
                count += 1
                latest = max(info.st_mtime, latest) if latest is not None else info.st_mtime
    except FileNotFoundError:
        pass
    except OSError:
        error = True
    return Row(title, count, target, unit, latest, error)


def _files(folder, pattern=None):
    # Keep directory enumeration inside _count's error handling on Python 3.13+.
    for p in folder.iterdir():
        if p.name.startswith(".") or p.suffix != ".json":
            continue
        if pattern is None or pattern.fullmatch(p.name):
            yield p


def _cases(title, folder, target):
    return _count(title, _files(folder), target, "个配对案例")


def snapshot(root=ROOT):
    run = root / "runs/stage7"
    confirm = run / "confirm"
    development = (
        _count("开发起点清单（目标 560 个起点）", [run / "dev/manifest.json"], 1),
        _count("抓取分叉", _files(run / "branches", BRANCH), 400, "个起点"),
        _count("训练产物（权重与拟合记录）", [run / "model.npz", run / "fit.json"], 2),
        _cases("开发集试跑", run / "pilot/cases", 160),
        _count("确认起点清单", [run / "rep1/manifest.json"], 1),
        _count("候选冻结清单", [root / "stage7/candidate.json"], 1),
    )
    panels = tuple(_cases(title, confirm / name / "cases", target)
                   for name, title, target in PANELS)
    review = (_count("轨迹审计文件", [confirm / "audit.json"], 1),
              _count("统计结果文件", [confirm / "results.json"], 1))
    return development, panels, review


def _date(ts):
    moment = datetime.fromtimestamp(ts, tz=timezone.utc)
    try:
        moment = moment.astimezone()
    except (ValueError, OSError, OverflowError):
        pass  # Some Windows timezones cannot represent timestamps near 1970 locally.
    return moment.isoformat(sep=" ", timespec="seconds")


def _row(item):
    n, target = item.count, item.target
    if item.error:
        status, tone = "读取受限", "warn"
    elif not n:
        status, tone = "未见记录", "empty"
    elif n > target:
        status, tone = "数量超出目标", "warn"
    elif n == target:
        status, tone = "数量已齐", "ready"
    else:
        status, tone = "部分记录", ""
    return f"""<li class="{tone}"><div>{item.title}<small>{status}</small></div>
    <div class="amount"><b>{n:,}</b> / {target:,} {item.unit}</div>
    <progress aria-label="{item.title}" value="{min(n, target)}" max="{target}"></progress></li>"""


def board(root=ROOT):
    dev, panels, review = snapshot(root)
    run = root / "runs/stage7"
    scheduled = ()
    if (run/"plans/schedule.json").exists():
        scheduled += (_count("缓存的动作序列（含 5 个复核起点）", _files(run/"plans", BRANCH), 200, "个起点"),
                      _count("逐字节核验", [run/"plans/parity.json"], 1))
    if (run/"initial-parts").is_dir():
        scheduled += (_count("独立起点双次重置核验", _files(run/"initial-parts"), 50, "组"),)
    if scheduled:
        dev=dev[:1]+scheduled[:2]+dev[1:2]+scheduled[2:]+dev[2:]
    rows = dev + panels + review
    latest = max((r.latest for r in rows if r.latest is not None), default=None)
    stamp = _date(latest) if latest is not None else "暂无记录"
    done = all(not r.error and r.count == r.target for r in rows)
    n, target = sum(r.count for r in panels), sum(r.target for r in panels)
    status = "发现文件访问异常，计数可能不完整。" if any(r.error for r in rows) else (
        "文件数量已齐。达标与否请查看正式报告。" if done else "仍有文件待核对。")
    sections = "".join(f"<section><h2>{title}</h2><ul>{''.join(map(_row, group))}</ul></section>"
                       for title, group in (("01　开发与冻结", dev), ("02　独立确认", panels),
                                            ("03　审计与统计", review)))
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SmolVLA · 第七阶段进度</title>
<style>
*{{box-sizing:border-box}}body{{margin:0 auto;padding:40px 5% 60px;max-width:920px;background:#0c1927;color:#edf6fc;
font:16px/1.55 'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}}
header,.ready small,b{{color:#71e3cd}}header{{letter-spacing:.08em;font-weight:650;font-size:14px}}
h1{{font-size:clamp(24px,4vw,34px);line-height:1.3;margin:8px 0 18px}}h2{{font-size:18px;margin:26px 0 2px}}
p,footer,small,.amount{{font-size:14px;color:#b3c7d9}}p{{margin:8px 0}}small{{margin-left:12px}}
strong{{font-size:30px;color:#71e3cd}}aside{{padding:10px 18px;border:1px solid #385269;background:#122638;border-radius:10px}}
ul{{list-style:none;padding:0;margin:0}}li{{display:grid;grid-template-columns:1fr auto;align-items:center;
gap:8px;padding:13px 0;border-bottom:1px solid #223d52}}b{{font-size:16px}}.empty b,.empty small{{color:#98b0c7}}
.warn b,.warn small{{color:#ffcb8a}}progress{{grid-column:1/-1;width:100%;height:8px;accent-color:#53d5bd}}
footer{{margin-top:24px}}@media(max-width:570px){{li{{grid-template-columns:1fr;gap:5px}}
body{{padding-top:25px}}small{{display:block;margin-left:0}}}}
</style></head><body>
<header>SMOLVLA　/　07　·　本地 RTX 5080</header>
<h1>世界模型与固定抓取的配对实验</h1>
<aside><p>确认实验已记录 / 目标</p><strong>{n:,}</strong> / {target:,} 个配对案例
<p>最近一条记录　{stamp}</p></aside>
<p>{status} 每个配对案例包含同一起点的全部对照方法，只计一次。</p>
<p>斜线右侧是计划数量。这里只统计非空文件，不读取胜负或得分。文件数量无法判断模型是否达标，也无法确认进程是否仍在运行。</p>
{sections}
<footer>本机扫描时间　{_date(time.time())}<br>浏览器每 30 秒刷新。若扫描时间停止变化，页面将保留最后一次快照。</footer>
</body></html>
""", done


def publish(path, page):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(page.encode("utf-8"))
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run(root=ROOT, out=OUTPUT, watch=False):
    deadline = time.monotonic() + WATCH_SECONDS
    while True:
        page, done = board(root)
        try:
            publish(out, page)
        except PermissionError:
            if not watch:
                raise
        else:
            if done or not watch:
                return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(25, remaining))
        if time.monotonic() >= deadline:
            return


def main():
    parser = argparse.ArgumentParser(description="第七阶段本机进度快照，仅统计文件数量。")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="输出 HTML 文件位置")
    parser.add_argument("--watch", action="store_true", help="每 25 秒扫描，最多 12 小时，文件齐备后停止")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".html":
        parser.error("输出文件需使用 .html 扩展名")
    run(out=args.out, watch=args.watch)


if __name__ == "__main__":
    main()
