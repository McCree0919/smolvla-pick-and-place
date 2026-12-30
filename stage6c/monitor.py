"""Local view of the ongoing stage, without examining partial scores."""
from pathlib import Path
from datetime import datetime
import json,sys,time
from html import escape

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs'
FILE=RUN/'stage6/progress.html'
def totals(folder):
    n=0
    for condition in ('final','stress'):
        log=folder/condition/'rollouts.jsonl'
        if log.is_file():
            with log.open('rb') as stream:
                n+=sum(line.endswith(b'\n') for line in stream)
    return n

def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}

def board(runs=RUN):
    current=runs/'stage6c'
    b=read(runs/'stage6b/challenge/audit.json')
    if not b.get('ok'):return None,False
    when=datetime.now().astimezone().isoformat(timespec='seconds')
    summaries=[]
    done=False
    for study,label in (('stage6','A　抓取'),('stage6b','B　抓取与投放'),('stage6c','C　独立采样验证')):
        folder=runs/study/'challenge'
        if not read(folder/'audit.json').get('ok'):break
        scores=read(folder/'results.json')
        arms=scores['groups']['equal']['arms']
        done=scores['stability']['passed']
        data=[label]+[format(arms[a]['success_rate'],'.2%') for a in ('servo','fixed','wam')]
        data.append('通过' if done else '未通过')
        summaries.append('<tr>'+''.join(f'<td>{escape(x)}</td>' for x in data)+'</tr>')
    finished=bool(read(current/'challenge/audit.json').get('ok'))
    complete=done or finished
    rows=[]
    if len(summaries)>2 or not done:
        rows=[
          ('旧数据上的长程搬运分叉',len(list((current/'probe').glob('t*_i*_s*.json'))),280),
          ('新场景预热与双相机核对',len(read(current/'initial.json').get('samples',[])),240),
          ('世界模型训练',int((current/'fit.json').is_file()),1),
          ('候选与协议冻结',int((ROOT/'stage6c/candidate.json').is_file()),1),
          ('原比例校正',totals(current/'reference'),960),
          ('五组计分记录（含基线）',totals(current/'challenge'),4800),
          ('逐步审计',int(finished),1),
          ('独立统计复算',int((ROOT/'stage6c/evidence/manifest.json').is_file()),1),
          ('案例重放与演示',int((current/'film.mp4').is_file()),1)]
    cards=''.join(f'<article><div>{name}<strong>{n:,} / {maximum:,}</strong></div><progress value="{n}" max="{maximum}"></progress></article>' for name,n,maximum in rows)
    note='最近一次评测通过了主判据，各个模块的独立贡献需查看消融对照。' if done else (
         '本轮未通过全部判据，结果保留。' if finished else '正在按条件开展独立复验。以下计数来自已写入磁盘的记录，正式审计前不展示中途胜负。')
    settled=complete and (current if finished else runs/'stage6b').joinpath('film.mp4').is_file()
    page=f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta http-equiv=refresh content=30>
<meta name=viewport content="width=device-width,initial-scale=1"><title>SmolVLA · 实验进度</title>
<style>*{{box-sizing:border-box}}body{{margin:auto;padding:5vh 5%;max-width:890px;background:#102030;color:#f3f9fc;font:16px/1.56 'Segoe UI','Microsoft YaHei',sans-serif}}header,strong{{color:#6de3cd;font-weight:650}}h1{{font-size:30px;margin:7px 0}}article{{padding:12px 0;border-bottom:1px solid #34475b}}div{{display:flex;justify-content:space-between;gap:15px}}small,footer{{color:#acc1d2;font-size:13px}}progress{{display:block;width:100%;height:8px;margin:8px 0;accent-color:#50cfba}}footer{{margin-top:20px}}p{{font-size:15px}}table{{width:100%;border-collapse:collapse}}td,th{{text-align:right;border-bottom:1px solid #34475b;padding:9px 4px}}td:first-child,th:first-child{{text-align:left}}th{{font-size:13px;color:#acc1d2}}@media(max-width:600px){{td,th{{font-size:12px}}}}</style>
<header>SMOLVLA　/　06　·　LIBERO-OBJECT</header><h1>世界模型抓取与投放</h1>
<p>独立起点上的等权成功率严格超过 97.5%，并在配对比较中稳定领先原比例校正。</p>
<table><thead><tr><th>实验</th><th>比例校正</th><th>固定动作</th><th>完整模型</th><th>主判据</th></tr></thead>
<tbody>{''.join(summaries)}</tbody></table>
<small>每轮使用不同起点，单独比较。B 的固定动作组也指定了投放路径。控制命令完全一致的组可共享轨迹。</small>
<p>{note}</p>{cards}
<footer>本机记录更新于 {when}。页面每 30 秒刷新，时间不再变化时请留意任务是否结束或本机是否暂停。此页仅显示本机实验状态。</footer></html>"""
    return page,settled

def main():
    limit=time.monotonic()+(12*3600 if '--watch' in sys.argv else 0)
    while True:
        page,done=board()
        if page:
            temp=FILE.with_suffix('.next')
            temp.write_text(page,encoding='utf-8')
            try:temp.replace(FILE)
            except PermissionError:
                if '--watch' not in sys.argv:raise
        if done or time.monotonic()>=limit:return
        time.sleep(25)
if __name__=='__main__':main()
