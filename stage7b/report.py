"""Combine the audited Stage 7 page with a separately scored Stage 7B study.

The original MP4, embedded data and JavaScript remain byte-for-byte unchanged.
Study 2 is rendered server-side as static markup with its own data-URI CSV.
"""
from __future__ import annotations

import argparse
from base64 import b64encode
from hashlib import sha256
from html import escape
import gzip
import json
from pathlib import Path

from stage7 import report as first_report
from stage7b import score

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
FIRST = HERE.parent / "stage7"
NAMES = {"full": "完整系统", "fixed": "固定规则", "direct": "直接视觉校正",
         "script": "居中搬运脚本", "prior": "训练集均值先验"}
MILESTONES = ("no_applied_close", "no_sustained_lift_signal", "lift_without_approach",
              "approach_without_open_near_center", "opened_near_center")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _table(title, headings, rows):
    head = "".join(f"<th>{escape(k)}</th>" for k in headings)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in rows)
    return (f'<div class="scroll"><table aria-label="{escape(title)}"><thead><tr>{head}</tr>'
            f'</thead><tbody>{body}</tbody></table></div>')


def _prob(value):
    return f"{value:.5g}"


def _compare(study, other):
    return study["primary"]["comparisons"]["full_minus_" + other]


def _rate(panel, key):
    a = panel["arms"][key]
    return f'{a["success"]:,}（{a["pct"]:.2f}%）'


def _change(count):
    if count == 0:
        return "成功次数相同"
    return ("多成功" if count > 0 else "少成功") + f" {abs(count):,} 次"


def _status(study):
    return "通过" if study["passed"] else "未通过"


def _primary_row(title, study):
    p = study["primary"]
    return [title, f'{p["n"]:,}', *[_rate(p, k) for k in ("full", "fixed", "script", "prior")],
            _status(study)]


def _intro(first, second):
    a, b = _compare(first, "fixed"), _compare(second, "fixed")
    u, v = _compare(first, "prior"), _compare(second, "prior")
    scorecard = _table("两轮独立主实验", ["轮次", "每组案例", "完整系统", "固定规则", "居中搬运脚本",
                      "训练集均值先验", "主判据"],
                      [_primary_row("第一轮", first), _primary_row("第二轮", second)])
    bars = "".join(
        f'<div><span>{label} · 对固定规则</span><strong>{comparison["pp"]:+.2f} 个百分点</strong>'
        f'<span>完整系统 {comparison["success"]:,} / {comparison["n"]:,}　·　主判据{_status(study)}</span></div>'
        for label, study, comparison in (("第一轮", first, a), ("第二轮", second, b)))
    joint = ("补验支持加入学习选点与预测搬运偏移的组合收益。"
             if second["passed"] else "补验未满足全部判据，学习选点与搬运偏移的组合收益仍待确认。")
    return f"""<header id="overview"><div class="wrap">
<div class="tag"><span>SmolVLA　/　第七阶段　·　两轮报告</span><span>本地 RTX 5080　/　LIBERO 仿真</span></div>
<h1>世界模型能为抓取与搬运带来多少收益？</h1>
<p class="lead"><b>第一轮{_status(first)}，第二轮{_status(second)}。</b>{joint}</p>
<div class="summary rounds">{bars}</div>
<p>与训练集均值先验相比，完整系统在第一轮{_change(u['net'])}，第二轮{_change(v['net'])}。两轮均将先验列为描述性对照。</p>
</div></header>
<div class="wrap">
<nav aria-label="两轮导航"><a href="#replication">第二轮补验</a><a href="#roundone">第一轮完整实验</a>
<a href="#timeouts">首轮超时分析</a><a href="#cases">首轮逐例记录</a></nav>
<section><h2>同一套模型，两批新起点</h2>
<p>第一轮预先指定固定规则和直接视觉校正为对照，单侧显著性水平为 {first['alpha']}。第一轮计分与审计结束后，第二轮才登记固定规则和居中搬运脚本两项比较，单侧水平降至 {second['alpha']}。</p>
{scorecard}
<p class="small">表中为各方法的成功次数和成功率。两轮复用同一控制器、两套微调权重和噪声编号规则，各自使用新布局。正常与延迟闭合等权，分母分开，不合并计算。第一轮另外三项补充测试不计入此表。</p>
</section>"""


def _comparison_rows(study):
    rows = []
    for key in ("fixed", "script", "prior"):
        c = _compare(study, key)
        low, high = c["ci95_pp"]
        rows.append([NAMES[key], f'{c["wins"]} / {c["losses"]}', f'{c["net"]:+d}',
                     f'{c["pp"]:+.2f}', f'[{low:+.2f}, {high:+.2f}]', _prob(c["p_greater"]),
                     _prob(c["p_task"]), "主判据" if c["confirmatory"] else "描述"])
    return rows


def _checks(study):
    checks = study["gates"]
    names = {"complete_grid": "四组记录齐备", "above_historical": "成功率严格高于历史 945 / 960"}
    for key in ("fixed", "script"):
        for suffix, criterion in (("p", "起点检验达到阈值"), ("interval", "区间下限大于零"),
                                  ("both_seeds", "两套权重分别净胜"), ("both_blocks", "奇偶编号分别净胜"),
                                  ("both_conditions", "两种闭合工况均不退步")):
            names[f"{key}_{suffix}"] = "对" + NAMES[key] + "，" + criterion
    _require(set(checks) == set(names), "Unrecognized preregistered gates")
    failed = [name for k, name in names.items() if not checks[k]]
    return ("未通过的判据包括" + "、".join(failed) + "。") if failed else "全部预登记判据通过。"


def _csv(rows):
    # analyze() validates every category, index and boolean before this export.
    text = "panel,task,init,seed,arm,success\r\n" + "".join(
        f'{r["panel"]},{r["task"]},{r["init"]},{r["seed"]},{r["arm"]},{int(r["success"])}\r\n'
        for r in rows)
    return b64encode(text.encode("ascii")).decode("ascii")


def _second(study, audit, rows):
    f, s, prior = (_compare(study, k) for k in ("fixed", "script", "prior"))
    task_ps = "、".join(_prob(c["p_task"]) for c in (f, s))
    high = [NAMES[k] for k, c in (("fixed", f), ("script", s)) if c["p_task"] > study["alpha"]]
    sensitivity = ("其中" + "与".join(high) + "的任务检验高于本轮阈值。"
                   if high else "两项任务检验均未超过本轮阈值。")
    pairs = _table("第二轮配对差值", ["完整系统对比", "胜 / 负", "净胜", "差值", "95% 区间",
                    "起点 p 值", "任务 p 值", "用途"], _comparison_rows(study))
    def changes(series):
        return " / ".join(f"{v:+d}" for v in series)
    strata = _table("第二轮稳定性", ["完整系统对比", "种子 42 / 137", "偶数 / 奇数起点", "正常 / 延迟闭合"],
                    [[NAMES[k], *[changes(_compare(study, k)[col])
                      for col in ("seed_net", "block_net", "condition_net")]] for k in ("fixed", "script")])
    conditions = _table("第二轮各工况的成功次数与成功率", ["工况", "每组案例", "完整系统", "固定规则",
                        "居中搬运脚本", "训练集均值先验"],
                        [[label, f'{study["panels"][key]["n"]:,}', *[_rate(study["panels"][key], a)
                          for a in ("full","fixed","script","prior")]]
                         for key, label in (("clean", "正常闭合"), ("delay", "延迟闭合"))])
    return f"""<section id="replication">
<div class="meta"><h2>第二轮 · 将学习决策与居中搬运脚本分开比较</h2>
<a class="export" download="SmolVLA_Stage7B.csv" href="data:text/csv;charset=utf-8;base64,{_csv(rows)}">导出第二轮 {len(rows):,} 条记录（CSV）</a></div>
<p>每项任务重新抽取 96 个起点。完整系统和脚本组共用视觉定位、42 毫米接近保护、居中搬运程序与步数上限。完整系统同时加入学习选点和基于预测的搬运偏移。此比较无法单独归因到其中任一模块。</p>
<p class="note">相对居中搬运脚本，完整系统{_change(s['net'])}，差值 {s['pp']:+.2f} 个百分点。相对训练集均值先验{_change(prior['net'])}，差值 {prior['pp']:+.2f} 个百分点。{_checks(study)}</p>
{pairs}
<p class="small">差值和区间以百分点为单位。主检验将同一起点的两套权重与两种闭合工况一起交换标签，共 960 个起点。两项单侧 p 值均须不超过 {study['alpha']}，按任务整组重抽的 95% 区间下限均须高于零。</p>
<p>作为敏感性分析，按整项任务交换标签时，对固定规则和脚本的单侧 p 值分别为 {task_ps}。{sensitivity}这项分析不改变起点检验的判定。</p>
<details><summary>展开工况、稳定性与审计记录</summary>
{conditions}<p>下表为净增成功次数。两套权重及奇偶起点分组均需分别净胜两个主对照，各工况均不得退步。</p>
{strata}
<p>共 {audit['cases']:,} 个配对案例，{audit['scored']:,} 条计分记录。实际执行 {audit['physical']:,} 次闭环仿真、{audit['steps']:,} 个控制步，复用 {audit['reuse']:,} 条一致轨迹记录。四组方法均通过轨迹审计。</p>
</details>
<p class="small">本轮仅复核原十项任务。未见物体、随机扰动和平台放置的证据均来自下方第一轮。两轮均未验证实机表现。</p></section>
</div>"""


def _timeouts(first, diagnostics):
    _require(diagnostics["study"]["lock"] == first["lock"], "Diagnostics / candidate mismatch")
    rows = []
    for key, title in (("primary", "主实验"), ("random", "随机扰动"),
                       ("object", "未见物体"), ("platform", "平台放置")):
        group = first["results"]["primary"] if key == "primary" else first["results"]["panels"][key]
        data = diagnostics["comparisons"][key]
        counts = data["timeout_counts"]["full"]
        n = group["arms"]["full"]["failures"]
        _require(data["n"] == group["n"] and set(counts) <= set(MILESTONES)
                 and all(type(v) is int and v >= 0 for v in counts.values())
                 and sum(counts.values()) == n, "Inconsistent timeout totals")
        rows.append([title, n, *[counts.get(k, 0) for k in MILESTONES]])
    table = _table("首轮完整系统的超时表现", ["完整系统", "总超时", "未闭合", "无持续抬升信号",
                   "抬升未接近", "接近未张开", "附近张开"], rows)
    return f"""<section id="timeouts"><h2>第一轮 · 超时前进行到哪一步？</h2>
<p>主实验中完整系统有 {rows[0][1]} 次超时，其中 {rows[0][3]} 次没有持续抬升信号，{rows[0][4]} 次出现抬升但未在同一次尝试中接近目标。</p>
{table}
<p class="small">每次超时按夹爪指令、开度和手部轨迹所达到的最远阶段归类一次。接近指手部与标称目标中心的水平距离不超过 60 毫米。传感器信号不能证明已抓住物体或说明物体何时掉落。这项事后分析不参与判据。</p></section>"""


def render(first_page: str, results: dict, audit: dict, rows: list, diagnostics: dict) -> str:
    """Use the original self-contained study 1 page as the unmodified data source."""
    _require(audit.get("ok") is True, "Second audit missing")
    actual = score.analyze(rows)
    _require(first_report._json(actual) == first_report._json(results), "Second study rescore mismatch")
    _require(all(type(audit[k]) is int and audit[k] >= 0
                 for k in ("cases", "scored", "physical", "reuse", "steps"))
             and audit["cases"] == score.N_CASES and audit["scored"] == len(rows)
             and audit["scored"] == audit["physical"] + audit["reuse"]
             and audit["cases"] <= audit["physical"] <= audit["steps"] <= 280 * audit["physical"],
             "Second study audit count mismatch")
    _require(first_page.count("const D=") == 1, "Expected single Stage 7 payload")
    first = json.JSONDecoder().raw_decode(first_page.split("const D=", 1)[1])[0]
    overview = _intro(first["results"], actual) + _second(actual, audit, rows)
    extra = _timeouts(first, diagnostics)
    style = """
.rounds{grid-template-columns:1fr 1fr}.export{padding:8px 13px;border:1px solid #a2b6b4;border-radius:6px;background:white;font-size:14px}
#roundone h2{font-size:clamp(22px,3vw,32px);margin-top:16px}#roundone{margin-top:36px}
@media(max-width:720px){.rounds{grid-template-columns:1fr}}
@media print{.export{display:none}}
"""
    for old, new in (
        ("<title>机械臂抓取与搬运 · SmolVLA 第七阶段第一轮</title>",
         "<title>机械臂抓取与搬运 · SmolVLA 第七阶段两轮报告</title>"),
        ("</style>", style + "</style>"),
        ("<header>", overview + '<header id="roundone">'),
        ("<h1>完整系统能否稳定超过 42 毫米固定抓取？</h1>", "<h2>第一轮 · 八组消融与三项补充测试</h2>"),
        ('<section id="model">', extra + '<section id="model">'),
        ("<footer>SmolVLA 机械臂操作研究　·　仅含第一轮独立验证　·　离线交互报告</footer>",
         '<footer>第一轮详情结束　·　<a href="#overview">返回两轮综述</a></footer>'),
    ):
        _require(first_page.count(old) == 1, "Unexpected first study template")
        first_page = first_page.replace(old, new, 1)
    return first_page


def build():
    from stage7b import recheck
    results = recheck.check()
    rows = json.loads(gzip.decompress((EVIDENCE / "rows.json.gz").read_bytes()))
    audit = json.loads((EVIDENCE / "audit.json").read_bytes())
    page = first_report.build()
    _require("data:video/mp4;base64," in page, "First study demo missing")
    diagnostics = json.loads((FIRST / "diagnostic_evidence/diagnostics.json").read_bytes())
    original = (FIRST / "evidence/results.json").read_bytes()
    _require(sha256(original).hexdigest() == diagnostics["study"]["files"]["results.json"],
             "First study diagnostics source mismatch")
    _require(json.loads(original) == json.JSONDecoder().raw_decode(page.split("const D=", 1)[1])[0]["results"],
             "First study archived scores mismatch")
    return render(page, results, audit, rows, diagnostics)


def main():
    p = argparse.ArgumentParser(description="两轮独立验证的离线报告")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.suffix.lower() != ".html":
        p.error("输出文件需以 .html 结尾")
    result = build()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(result)
    print(args.out)


if __name__ == "__main__":
    main()
