"""Render a local-only progress page from completed files. Never inspect interim scores."""
from datetime import datetime
from pathlib import Path
import sys,time,json,html

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/stage6'

def count(name):
    def records(p):
        if not p.exists():return 0
        with p.open('rb') as f:return sum(l.endswith(b'\n') for l in f)
    return sum(records(RUN/name/s/'rollouts.jsonl') for s in ('final','stress'))

def render():
    now=datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')
    a=len(list((RUN/'training').glob('t*_i*_s*.json')))
    b=int((RUN/'fit.json').is_file() and (RUN/'model.npz').is_file())
    c=count('reference');d=count('challenge')
    outcome=RUN/'challenge/audit.json'
    final=outcome.exists() and json.loads(outcome.read_text()).get('ok')
    rows=[('同一起点分叉采集',a,280,'每组包含 6 个动作 × 2 种工况'),
          ('本机 RTX 5080 训练',b,1,'留出验证后，使用全部训练数据重新拟合'),
          ('原比例校正基线',c,400,'10 个任务 × 10 个起点 × 2 个种子 × 2 种工况'),
          ('四组配对评测',d,1600,'包含基线。动作完全一致时共用同一条轨迹'),
          ('轨迹与统计复核',int(bool(final)),1,'逐步核对命令、观测、模型决策和计分')]
    second=ROOT/'runs/stage6b'
    rows.extend([('投放动作采集',len(list((second/'transit').glob('?_t*.json'))),301,'来自 240 条第五阶段轨迹和 61 条首轮轨迹。仅进入投放范围的 276 个前缀有动作标签'),
                 ('投放模型拟合',int((second/'fit.json').exists()),1,'用物体位移和接触预测对候选投放动作排序'),
                 ('独立复测基线',count('../stage6b/reference'),720,'18 个多任务策略此前未评测的起点，黄油单任务另做敏感性分析'),
                 ('独立复测与消融',count('../stage6b/challenge'),3600,'同一批起点测试五组方法，单独报告'),
                 ('独立复测核验',int(bool((second/'challenge/audit.json').exists() and json.loads((second/'challenge/audit.json').read_text()).get('ok'))),1,'核验观测、动作和计分结果')])
    cards=''.join(f'<article><div><b>{s}</b><strong>{n:,} / {m:,}</strong></div><progress value="{n}" max="{m}"></progress><small>{desc}</small></article>' for s,n,m,desc in rows)
    message='本页只读取已保存的记录。正式评测结束前不展示中途胜负。'
    if final:
        scores=json.loads((RUN/'challenge/results.json').read_text())
        data=scores['groups']['equal']['arms']
        message='第一轮抓取试验中，原比例校正 {:.2%}　完整模型 {:.2%}　预设稳定性判据{}'.format(data['servo']['success_rate'],data['wam']['success_rate'],'通过' if scores['stability']['passed'] else '未全部通过')
    resultB=second/"challenge/audit.json"
    final=resultB.exists() and json.loads(resultB.read_text()).get("ok")
    if final:
        report=json.loads((second/"challenge/results.json").read_text())
        data=report["groups"]["equal"]["arms"]
        message+="。投放扩展复测中，原比例校正 {:.2%}，完整模型 {:.2%}，预设稳定性判据{}。".format(data["servo"]["success_rate"],data["wam"]["success_rate"],"通过" if report["stability"]["passed"] else "未全部通过")
    page=f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta http-equiv=refresh content=30>
<meta name=viewport content="width=device-width,initial-scale=1"><title>SmolVLA · 实验进度</title>
<style>*{{box-sizing:border-box}}body{{margin:auto;padding:4vh 5%;max-width:820px;background:#101f2e;color:#f3f9fc;font:16px/1.55 'Segoe UI','Microsoft YaHei',sans-serif}}header,strong{{color:#6de3cd;font-weight:650}}h1{{font-size:30px;margin:6px 0}}article{{padding:15px 0;border-bottom:1px solid #34475b}}div{{display:flex;justify-content:space-between;gap:15px}}small,footer{{color:#acc1d2;font-size:13px}}progress{{display:block;width:100%;height:8px;margin:10px 0;accent-color:#50cfba}}footer{{margin-top:20px}}p{{font-size:15px}}</style>
<header>SMOLVLA　/　06　·　LIBERO-OBJECT</header><h1>世界模型抓取与投放实验</h1>
<p>目标是在独立起点上超过 97.5%，并在配对比较中稳定领先原比例校正。</p>
{cards}<p>{message}</p>
<footer>本机记录更新于 {html.escape(now)}。页面每 30 秒刷新。若时间戳长时间不变，页面可能是旧副本或监测程序已暂停。这里显示项目进度，不代表平台服务状态。</footer></html>"""
    out=RUN/'progress.html'
    tmp=out.with_suffix('.tmp')
    tmp.write_text(page,encoding='utf-8')
    tmp.replace(out)
    return final

if __name__=='__main__':
    until=time.monotonic()+(12*3600 if '--watch' in sys.argv else 0)
    while True:
        if render() or time.monotonic()>=until:break
        time.sleep(20)
