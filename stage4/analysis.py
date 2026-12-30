"""Validate and summarize a balanced LIBERO controller experiment, using only stdlib."""
import argparse
import hashlib
import html
import itertools
import json
import math
import random
from pathlib import Path, PureWindowsPath
from statistics import fmean
from urllib.parse import quote


RESAMPLES = 20_000
BOOT_SEED = 2026
KEY = ("task", "init", "seed", "arm")
COUNTS = ("steps", "queries", "risk_checks", "retries")


def nonnegative_int(value):
    return type(value) is int and value >= 0


def duration(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def valid_arm(value):
    return isinstance(value, str) and value and value.strip() == value


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON field {key}")
        obj[key] = value
    return obj


def check_video(directory, video):
    if video is None:
        return
    if not isinstance(video, str):
        raise ValueError("video must be null or a relative MP4 path")
    path = PureWindowsPath(video)
    if path.anchor or ":" in video or ".." in path.parts or path.suffix.lower() != ".mp4":
        raise ValueError(f"invalid relative video path {video!r}")
    source = directory.joinpath(*path.parts).resolve()
    if not source.is_relative_to(directory.resolve()) or not source.is_file() or not source.stat().st_size:
        raise ValueError(f"missing, empty or external video {video!r}")
    return path.as_posix()


def validate_row(row, directory):
    if not isinstance(row, dict) or not valid_arm(row.get("arm")):
        raise ValueError("invalid arm or row")
    for field in KEY[:3] + COUNTS:
        if not nonnegative_int(row.get(field)):
            raise ValueError(f"expected nonnegative integer {field}")
    if type(row.get("success")) is not bool:
        raise ValueError("success must be true or false")
    if not duration(row.get("seconds")):
        raise ValueError("invalid seconds")
    latencies = row.get("latencies_ms")
    if not isinstance(latencies, list) or len(latencies) != row["queries"] or not all(map(duration, latencies)):
        raise ValueError("expected one finite nonnegative latency in latencies_ms per query")
    digest = row.get("initial_hash")
    if not isinstance(digest, str) or not digest.strip():
        raise ValueError("missing initial_hash")
    row["video"] = check_video(directory, row.get("video"))
    return tuple(row[name] for name in KEY)


def load_rows(path, plan):
    """Read the file once. Its exact bytes, including line order, enter report provenance."""
    expected = set(itertools.product(*(plan[key] for key in ("tasks", "starts", "seeds", "arms"))))
    rows, hashes = {}, {}
    raw = path.read_bytes()
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=unique_object)
            key = validate_row(row, path.parent)
            if key in rows:
                raise ValueError(f"duplicate rollout {key}")
            if key not in expected:
                raise ValueError(f"unexpected rollout {key}")
            # A policy noise seed changes the controller, never the initial scene.
            if hashes.setdefault(key[:2], row["initial_hash"]) != row["initial_hash"]:
                raise ValueError(f"initial_hash mismatch at task/init {key[:2]}")
            rows[key] = row
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    missing = expected.difference(rows)
    if missing:
        raise ValueError(f"missing {len(missing)} of {len(expected)} rollouts, e.g. {sorted(missing)[:5]}")
    return rows, hashlib.sha256(raw).hexdigest()


def percentile(ordered, p):
    if not ordered:
        return None
    index = p * (len(ordered) - 1)
    i = int(index)
    return ordered[i] + (index - i) * (ordered[math.ceil(index)] - ordered[i])


def metrics(rows):
    hits = sum(row["success"] for row in rows)
    latency = sorted(t for row in rows for t in row["latencies_ms"])
    return dict(n=len(rows), successes=hits, failures=len(rows)-hits, success_rate=hits / len(rows),
                mean_queries=fmean(row["queries"] for row in rows), total_queries=len(latency),
                mean_steps=fmean(row["steps"] for row in rows),
                total_seconds=math.fsum(row["seconds"] for row in rows),
                total_risk_checks=sum(row["risk_checks"] for row in rows),
                total_retries=sum(row["retries"] for row in rows),
                p50_ms=percentile(latency, .5), p95_ms=percentile(latency, .95))


def exact_mcnemar(gain, loss):
    n = gain + loss
    tail = sum(math.comb(n, k) for k in range(min(gain, loss) + 1))
    return min(1.0, 2 * tail / (1 << n))


def task_interval(task_deltas):
    """Resample entire tasks with all their matched starts, seeds and arms intact."""
    n = len(task_deltas)
    if n < 2:
        return None
    rng = random.Random(BOOT_SEED)
    draws = sorted(math.fsum(rng.choices(task_deltas, k=n)) / n for _ in range(RESAMPLES))
    return [percentile(draws, p) for p in (.025, .975)]


def compare(reference, arm, pairs, totals, by_task):
    counts = dict(both=0, neither=0, gain=0, loss=0)
    for pair in pairs:
        a, b = (pair["arms"][name]["success"] for name in (reference, arm))
        result = ("both" if b else "loss") if a else ("gain" if b else "neither")
        counts[result] += 1
    task_deltas = [100 * (group[arm]["successes"] - group[reference]["successes"]) / group[arm]["n"]
                   for group in by_task.values()]
    cost = {f"delta_{k}": totals[arm][k] - totals[reference][k]
            for k in ("mean_queries", "mean_steps", "total_queries", "total_seconds")}
    return dict(n_pairs=len(pairs), **counts, **cost,
                delta_pp=100 * (counts["gain"] - counts["loss"]) / len(pairs),
                ci95_pp=task_interval(task_deltas),
                mcnemar_exact_p=exact_mcnemar(counts["gain"], counts["loss"]))


def analyze(directory, tasks, starts, seeds, arms, reference="fixed10", primary=None):
    """Return the deterministic, JSON-serializable report without writing any files."""
    plan = dict(tasks=list(tasks), starts=list(starts), seeds=list(seeds), arms=list(arms))
    for name, values in plan.items():
        predicate = valid_arm if name == "arms" else nonnegative_int
        if not values or not all(map(predicate, values)) or len(set(values)) != len(values):
            raise ValueError(f"expected unique valid values for {name}")
    tasks, starts, seeds, arms = plan.values()
    if len(arms) < 2 or reference not in arms:
        raise ValueError("need at least two arms including reference")
    if primary is None:
        primary = "full" if "full" in arms and reference != "full" else next(a for a in arms if a != reference)
    if primary not in arms or primary == reference:
        raise ValueError("primary arm must exist and differ from reference")
    path = Path(directory) / "rollouts.jsonl"
    rows, digest = load_rows(path, plan)
    keys = list(itertools.product(tasks, starts, seeds))

    def aggregate(group):
        return {a: metrics([rows[k + (a,)] for k in group]) for a in arms}

    totals = aggregate(keys)
    by_task = {str(t): aggregate([k for k in keys if k[0] == t]) for t in tasks}
    by_seed = {str(s): aggregate([k for k in keys if k[2] == s]) for s in seeds}
    by_task_seed = {str(t): {str(s): aggregate([(t, i, s) for i in starts]) for s in seeds} for t in tasks}
    pairs = []
    for k in keys:
        details = {a: {field: rows[k + (a,)][field] for field in COUNTS + ("success", "seconds", "video")}
                   for a in arms}
        pairs.append(dict(task=k[0], init=k[1], seed=k[2],
                          initial_hash=rows[k + (reference,)]["initial_hash"], arms=details))
    comparisons = {a: compare(reference, a, pairs, totals, by_task) for a in arms if a != reference}
    return dict(source=path.name, sha256=digest, plan=plan, reference=reference, primary=primary,
                n_rows=len(rows), n_pairs=len(keys), n_starts=len(tasks)*len(starts),
                arms=totals, by_task=by_task, by_seed=by_seed, by_task_seed=by_task_seed,
                comparisons=comparisons, pairs=pairs,
                bootstrap=dict(method="paired_task_cluster_percentile", resamples=RESAMPLES,
                               seed=BOOT_SEED, clusters=len(tasks)),
                caveat="重复起点的策略种子并不独立。双侧精确 McNemar p 值未经多重比较校正，仅供描述。")


OBJECTS = ("字母汤", "奶油奶酪", "沙拉酱", "烧烤酱", "番茄调味酱",
           "番茄酱汁", "黄油", "牛奶", "巧克力布丁", "橙汁")
STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#172f43;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1180px,94%);margin:36px auto 64px}header{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;color:#146960}
header b{font:700 13px/1.6 monospace;letter-spacing:.12em}h1{font-size:clamp(25px,3vw,36px);margin:11px 0 4px}h2{font-size:19px;margin:26px 0 10px}
p{margin:6px 0 12px}small,.note{font-size:13px;color:#52687a}code{overflow-wrap:anywhere;font-size:12px}
.hero{display:grid;grid-template-columns:1.25fr 1fr 1fr;gap:18px;padding:24px 28px;margin:20px 0 8px;background:#102f46;color:#fff;border-radius:15px}
.hero b{font-size:clamp(24px,3vw,36px);display:block;line-height:1.45}.hero small{color:#c0dbe6}.hero div:first-child b{color:#91f0d7}.hero div.negative:first-child b{color:#ffb49c}
.panel{background:white;border:1px solid #dbe4ea;border-radius:12px;overflow:auto;padding:6px 14px}
table{white-space:nowrap;border-spacing:0;width:100%;text-align:right;font-size:14px}th,td{border-bottom:1px solid #e8edf0;padding:10px}
th{color:#456075;font-weight:600}th:first-child{text-align:left}tbody tr:last-child>*{border:none}tbody tr:hover>*{background-color:#f2f7fa}
tr.selected,td.selected{background:#e9f7f4;font-weight:600}.rate{background:linear-gradient(to right,#a5e3d8 var(--p),#e7eff2 var(--p)) bottom/100% 4px no-repeat}
.split{display:grid;grid-template-columns:1.1fr 1fr;gap:18px}.good{color:#007160}.bad{color:#b0472a}.changed{background:#fff6e9}
details{margin-top:13px}summary{cursor:pointer;color:#15645f;margin:8px 0;font-weight:600}a{color:#006863;text-underline-offset:4px}
.pairs{max-height:66vh}.pairs thead th{position:sticky;top:0;background:white}footer{border-top:1px solid #d3dfe5;margin-top:22px;padding-top:14px}
@media(max-width:980px){.split{grid-template-columns:1fr;gap:0}}@media(max-width:700px){.hero{grid-template-columns:1fr;padding:18px;gap:12px}.panel{padding:4px}th,td{padding:8px}}
@media print{body{background:white}.hero,.rate{print-color-adjust:exact}.split{display:block}.panel{overflow:visible}.pairs{max-height:none}table{font-size:10px}th,td{padding:4px}details{display:none}h2{break-after:avoid}}
"""


def render(report):
    esc = html.escape
    plan = report["plan"]
    reference, primary = report["reference"], report["primary"]
    ref, chosen = esc(reference), esc(primary)
    stats, diffs = report["arms"], report["comparisons"]
    delta = diffs[primary]

    def interval(d):
        bounds = d["ci95_pp"]
        return f'[{bounds[0]:+.1f}, {bounds[1]:+.1f}]' if bounds else "仅一项任务"

    def latency(t):
        return f"{t:.1f}" if t is not None else "—"

    def table(labels, rows, style=""):
        headings = "".join(f'<th scope="col">{esc(name)}</th>' for name in labels)
        return (f'<div class="panel {style}"><table><thead><tr>{headings}</tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></div>')

    def row(key, cells, style=""):
        return f'<tr class="{style}"><th scope="row">{esc(key)}</th>{"".join(cells)}</tr>'

    costs, changes = [], []
    for arm, m in stats.items():
        selected = "selected" if arm == primary else ""
        rate = f'{m["success_rate"]:.1%}'
        costs.append(row(arm, [
            f'<td class="rate" style="--p:{rate}">{rate}</td>',
            f'<td>{m["successes"]} / {m["failures"]}</td>',
            f'<td>{m["mean_queries"]:.2f}</td><td>{m["mean_steps"]:.1f}</td>',
            f'<td>{m["total_seconds"]:,.1f}</td>',
            f'<td>{latency(m["p50_ms"])} / {latency(m["p95_ms"])}</td>',
            f'<td>{m["total_risk_checks"]} / {m["total_retries"]}</td>'], selected))
        if arm != reference:
            d = diffs[arm]
            changes.append(row(arm, [
                f'<td>{d["delta_pp"]:+.1f}</td><td>{interval(d)}</td>',
                f'<td>{d["gain"]} / {d["loss"]}</td><td>{d["both"]} / {d["neither"]}</td>',
                f'<td>{d["mcnemar_exact_p"]:.4g}</td><td>{d["delta_mean_queries"]:+.2f}</td>',
                f'<td>{d["delta_mean_steps"]:+.1f}</td><td>{d["delta_total_seconds"]:+.1f}</td>'], selected))
    cost_table = table(["控制器", "成功率", "成功 / 失败", "调用 / 回合", "步数 / 回合", "累计秒",
                        "调用 P50 / P95 · ms", "检查 / 重试"], costs)
    change_table = table(["控制器", "差值 · 百分点", "95% 区间", "转成 / 转败", "同成 / 同败",
                          "双侧 p", "Δ 调用 / 回合", "Δ 步 / 回合", "Δ 累计秒"], changes)

    def matrix(title, groups):
        rows = []
        for label, group in groups:
            cells = []
            for arm, m in group.items():
                style = "selected" if arm == primary else ""
                desc = (f'成功率 {m["success_rate"]:.1%}，平均 {m["mean_steps"]:.1f} 步，'
                        f'累计 {m["total_seconds"]:.1f} 秒')
                cells.append(f'<td class="{style}" title="{desc}">{m["successes"]}/{m["n"]}'
                             f' <small>· {m["mean_queries"]:.1f}</small></td>')
            rows.append(row(label, cells))
        return table([title, *stats], rows)

    def task(key):
        return f"{key} · {OBJECTS[int(key)]}" if int(key) < len(OBJECTS) else str(key)

    task_table = matrix("任务", ((task(t), m) for t, m in report["by_task"].items()))
    seed_table = matrix("策略种子", report["by_seed"].items())
    cross_table = matrix("任务 / 种子", ((f"{task(t)} / {s}", m)
                         for t, seeds in report["by_task_seed"].items() for s, m in seeds.items()))
    episodes = []
    for pair in report["pairs"]:
        controls = pair["arms"]
        changed = controls[reference]["success"] != controls[primary]["success"]
        cells = []
        for arm, m in controls.items():
            result = '<b class="good">成功</b>' if m["success"] else '<b class="bad">失败</b>'
            if m["video"]:
                result = f'<a href="{quote(m["video"], safe="/")}" target="_blank" rel="noopener">{result} ↗</a>'
            tooltip = (f'{m["seconds"]:.2f} 秒，检测 {m["risk_checks"]} 次，重试 {m["retries"]} 次')
            cells.append(f'<td title="{tooltip}">{result} <small>{m["steps"]} / {m["queries"]}</small></td>')
        episodes.append(row(f'{pair["task"]} / {pair["init"]} / {pair["seed"]}', cells,
                            "changed" if changed else ""))
    episode_table = table(["任务 / 起点 / 种子", *stats], episodes, "pairs")
    boot = report["bootstrap"]
    title = f"SmolVLA 多任务配对评估 · {chosen} 与 {ref}"
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{STYLE}</style></head><body><main>
<header><b>SMOLVLA · LIBERO OBJECT</b><span>STAGE 04　/　配对核验通过</span></header>
<h1>{chosen} 与 {ref} 的多任务表现</h1>
<p>{len(plan["tasks"])} 项任务 × 每项 {len(plan["starts"])} 个起点 × {len(plan["seeds"])} 个策略种子，
每组包含 {len(stats)} 个控制器。共 {report["n_pairs"]} 组，{report["n_rows"]} 个回合。</p>
<div class="hero">
<div class="{'negative' if delta['delta_pp'] < 0 else ''}">成功率变化 · 百分点
<b>{delta['delta_pp']:+.1f}</b><small>按任务聚类的 95% 区间　{interval(delta)}</small></div>
<div>成功回合 / 全部回合<b>{stats[primary]['successes']} / {report['n_pairs']}</b>
<small>{ref} 成功 {stats[reference]['successes']} 回合</small></div>
<div>平均每回合调用变化<b>{delta['delta_mean_queries']:+.2f}</b>
<small>累计耗时变化 {delta['delta_total_seconds']:+,.1f} 秒</small></div></div>
<p class="note">以 {ref} 为参考。换用 {chosen} 后，{delta['gain']} 组从失败转为成功，{delta['loss']} 组从成功转为失败。</p>
<h2>成功率与执行成本</h2>{cost_table}
<p class="note">平均值计入失败回合。累计秒数为逐回合 seconds 之和，并行执行时可能超过实际等待时长。
延迟分位数按全部调用计算，检查和重试为总次数。</p>
<h2>相对 {ref} 的配对差值</h2>{change_table}
<p class="note">各项差值均为当前控制器减去参考值。每次有放回抽取 {boot['clusters']} 个任务，
保留其全部起点与策略种子。重复 {boot['resamples']:,} 次，取 2.5% 与 97.5% 分位数。
任务数较少时区间可能偏窄。{report['caveat']}</p>
<h2>分组表现</h2><p class="note">每格依次为成功数 / 回合数和平均调用次数。悬停可查看成功率、平均步数和累计秒数。</p>
<div class="split">{task_table}<div>{seed_table}
<p class="note">起点编号　{', '.join(map(str, plan['starts']))}。同一任务和起点的初始状态哈希在各控制器、各策略种子间一致。</p></div></div>
<details><summary>展开任务与种子的交叉结果</summary>{cross_table}</details>
<h2>逐回合对照</h2><p class="note">每格显示结果、步数 / 调用次数。浅橙色标记主对比中成败不同的回合。带箭头的结果可打开本地视频。</p>
{episode_table}<footer class="note">原始记录　<a href="rollouts.jsonl">rollouts.jsonl</a>　·　
<a href="report.json">完整统计 report.json</a>　·　重采样种子 {boot['seed']}<br>
<code>SHA-256　{report['sha256']}</code></footer></main></body></html>
"""


def csv_values(parts, convert=str):
    """Accept comma-separated CLI strings and arrays expanded by Windows PowerShell."""
    return [convert(value.strip()) for part in parts for value in part.split(",")]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    for flag in ("tasks", "starts", "seeds", "arms"):
        parser.add_argument("--" + flag, nargs="+", required=True)
    parser.add_argument("--reference", default="fixed10")
    parser.add_argument("--primary", help="default: full, or first non-reference controller")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="check inputs, write nothing")
    mode.add_argument("--verify", action="store_true", help="recompute and check both reports, write nothing")
    args = parser.parse_args(argv)
    try:
        result = analyze(args.directory, csv_values(args.tasks, int), csv_values(args.starts, int),
                         csv_values(args.seeds, int), csv_values(args.arms), args.reference, args.primary)
        if not args.check_only:
            outputs = {"report.json": json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                       "report.html": render(result)}
            for filename, content in outputs.items():
                path = args.directory / filename
                if args.verify:
                    if path.read_text(encoding="utf-8") != content:
                        raise ValueError(f"report does not match recomputation: {filename}")
                else:
                    tmp = path.with_suffix(path.suffix + ".tmp")
                    tmp.write_bytes(content.encode("utf-8"))
                    tmp.replace(path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(n_rows=result["n_rows"], n_pairs=result["n_pairs"],
                          reference=result["reference"], primary=result["primary"],
                          comparisons=result["comparisons"]), indent=2))


if __name__ == "__main__":
    main()
