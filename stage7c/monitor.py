"""Progress page for the third study. No outcomes are opened by this process."""
from time import sleep, monotonic, time
from pathlib import Path
from stage7.monitor import _count, _date, _row, _files, publish

BASE = Path(__file__).resolve().parents[1] / "runs/stage7c"
PANELS = (("clean", "正常闭合", 1920), ("delay", "首次闭合延迟 14 步", 1920),
          ("random", "随机偏移与延迟", 320), ("object", "训练未见物体", 320),
          ("platform", "跨任务放置", 320))


def board(base):
    conf = base / "confirm"
    panels = [_count(title, _files(conf / name / "cases"), n, "个配对案例")
              for name, title, n in PANELS]
    review = [_count(title, [conf / name], 1) for name, title in
              (("audit.json", "轨迹审计"), ("results.json", "正式统计"))]
    checks = [_count("起点双次重置核对", _files(base / "parts"), 50, "组"),
              _count("开发集复演", _files(base / "pilot/cases"), 160, "个配对案例"),
              _count("候选与协议冻结", [BASE.parents[1]/"stage7c/lock.json"], 1)]
    total = sum(x.count for x in panels)
    done = all(not r.error and r.count == r.target for r in checks + panels + review)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30"><title>SmolVLA · 第七阶段第三轮</title>
<style>body{{background:#102c39;color:#effaff;font:16px/1.65 'Segoe UI',sans-serif;max-width:840px;
margin:auto;padding:4%}}h1,strong{{font-size:clamp(24px,4vw,36px)}}strong,.ready,header{{color:#85edd5}}
li{{list-style:none;padding:9px 0;border-bottom:1px solid #355363}}ul{{padding:0}}
small,footer,p{{color:#bdd2df}}small{{margin-left:12px}}progress{{width:100%;height:10px;accent-color:#5ccca8}}
.amount{{text-align:right}}.warn{{color:#ffa873}}</style>
<header>SMOLVLA　/　第七阶段　·　本地 RTX 5080　·　LIBERO 仿真</header>
<h1>第三轮　校准后的预测能否稳定改进控制？</h1>
<p>前两轮相对原固定规则均通过。第二轮相对搬运脚本的区间跨零，因此保留结果并重新验证。</p>
<strong>{total:,} / 4,800</strong>　个配对案例
<ul>{''.join(_row(row) for row in checks+panels+review)}</ul>
<p>本轮 1,440 个新物理起点。每例包含相同起点的八组方法。只统计文件，未读取成绩。仍须完整审计和预登记统计判断是否通过。</p>
<footer>上次扫描　{_date(time())}　·　每 30 秒刷新。页面保留最后一次快照。</footer></html>""", done


if __name__ == "__main__":
    end = monotonic() + 36 * 3600
    while monotonic() < end:
        html, done = board(BASE)
        try:
            publish(BASE / "progress.html", html)
            if done:
                break
        except PermissionError:
            pass
        sleep(25)
