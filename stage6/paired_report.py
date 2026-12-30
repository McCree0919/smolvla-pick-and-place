"""Write reproducible result tables for a fully audited follow-up."""
import argparse
from collections import Counter

NAMES={'servo':'原比例校正','fixed':'固定动作','prior':'无观测先验','grasp':'仅抓取模型','wam':'完整模型'}
CODES=('alphabet soup','cream cheese','salad dressing','bbq sauce','ketchup','tomato sauce','butter','milk','chocolate pudding','orange juice')
def table(head,rows):
    def line(row):return '| '+' | '.join(map(str,row))+' |'
    return '\n'.join([line(head),line(['---']+['---:']*(len(head)-1))]+[line(row) for row in rows])

def interval(pair):
    return '[{:.2f}, {:.2f}]'.format(*pair)

def text(record,proof,data,code):
    g=record['groups']
    z=g['equal']; arms=z['arms']
    f=z['comparisons']['wam_minus_servo']
    n=f['n_pairs']
    assert n==proof['cases'] and len(data)==proof['logical_trials']==n*len(arms)
    stable=record['stability']
    title='抓取与投放' if code=='stage6b' else '重新采样后的长程搬运预测'
    status="**通过全部主判据。**" if stable['passed'] else "**未达到全部主判据。**"
    lead=(f"{status} 完整模型成功 {arms['wam']['successes']} / {n}（{arms['wam']['success_rate']:.2%}），"
          f"同批起点的原比例校正成功 {arms['servo']['successes']} / {n}（{arms['servo']['success_rate']:.2%}）。"
          f"配对差值为 {f['delta_pp']:+.2f} 个百分点，按任务整组抽样的 95% 区间为 {interval(f['ci95_pp'])} 个百分点。")
    tabs=[f'# 第六阶段 {code[-1].upper()} · {title}',lead,
          '[冻结方案](protocol.json) · [模型与评测清单](candidate.json) · [完整统计表](evidence/summary.csv) · [复核记录](evidence/audit.json) · [首轮结果](../stage6/RESULTS.md)',
          '## 评测范围']
    if code=='stage6b':
        tabs.append('每任务 18 个多任务评测新起点。早期单任务黄油实验曾使用这些编号，下文另列移除黄油的结果。固定组使用 42 毫米预留高度和固定第 2 号投放动作。仅抓取组保留首轮的选择器。完整方法在此基础上加一次投放预测。')
    else:
        tabs.append('每任务重新采样 24 个起点。240 个布局经原生重抽和双次预热核对，独立于官方初态库。场景来自原有任务定义，不能推断新物体或实机表现。固定组采用第一轮的 42 毫米预留高度与原策略投放。仅抓取组使用新的长程搬运预测，完整方法另加第二轮冻结的投放预测。')
    tabs+=['复用两套微调的 SmolVLA 策略权重。每种方法最多 280 步，正常与首次闭合时强制张开 14 步两种条件等权。按模拟器入篮成功标志计分，不要求松爪后长时间静置。第五阶段的 234 / 240（97.50%）是绝对门槛，本轮所有相对提升都以本轮同起点对照计算。各轮单独报告。']
    def counts(a):
        return [NAMES[a],*[g[t]['arms'][a]['successes'] for t in ('final','stress','equal')],f"{arms[a]['success_rate']:.2%}",
            interval(arms[a]['ci95_pct']),f"{arms[a]['total_queries']:,}",f"{arms[a]['total_steps']:,}"]
    tabs.append(table(['方法',f'正常 / {n//2}',f'延迟 / {n//2}',f'合计 / {n}','成功率','95% 区间（%）','查询次数','控制步'],[counts(a) for a in arms]))
    tabs+=['## 配对比较','第一种方法减去第二种。胜与负分别代表只有第一种和只有第二种方法成功，平局包括共同成功和共同失败。保留一个任务内所有种子、起点和工况的关联。主比较是完整模型与原比例校正，其余均为消融或辅助对照，各区间未校正多重比较。']
    def compare(r):
        return [NAMES[r['candidate']]+' 对 '+NAMES[r['reference']],r['win'],r['loss'],r['tie'],f"{r['delta_pp']:+.2f}",interval(r['ci95_pp'])]
    tabs.append(table(['方法','胜','负','平','差值（百分点）','95% 区间（百分点）'],[compare(r) for r in z['comparisons'].values()]))
    labels={'above_historical_97_5':'等权成功率严格高于 97.50%','strict_gain_each_seed':'两个权重种子分别净胜','strict_gain_each_block':'两组起点分别净胜','nonnegative_each_condition':'正常和延迟均未退步','positive_equal_ci95_lower':'配对差值的 95% 区间下限大于零'}
    tabs.append('## 稳定性与归因')
    tabs.append(table(['冻结判据','判断'],[[labels[k],'通过' if ok else '未通过'] for k,ok in stable['checks'].items()]))
    grouped=[('正常',g['final']),('延迟',g['stress'])]+[('种子 '+i,x) for i,x in z['by_seed'].items()]+[('起点组 '+i,x) for i,x in z['by_block'].items()]
    tabs.append(table(['配对子集','配对数','只模型成功','只原规则成功','净增','95% 区间（百分点）'],
                      [[s,p['n_pairs'],p['win'],p['loss'],p['win']-p['loss'],interval(p['ci95_pp'])] for s,r in grouped for p in [r['comparisons']['wam_minus_servo']]]))
    motion=Counter(r['motion'] for r in data.values() if r['arm']=='wam')
    valid=n-motion[None]
    intervened=valid-motion[0]
    gained=z['comparisons']['wam_minus_grasp']
    if gained['win']+gained['loss']>intervened:raise ValueError('discordance outside intervention count')
    evidence='区间支持投放模块带来独立的正向收益。' if gained['ci95_pp'][0]>0 else '未能证明投放模块有独立的正向收益。'
    tabs.append(f"完整模型有 {valid} 个回合到达投放决策点，其中 {motion[0]} 次保留原动作，{intervened} 次主动干预。相对仅抓取组，新增 {gained['win']} 次成功、{gained['loss']} 次失败。{evidence}")
    if 'without_butter' in record:
        q=record['without_butter']['equal']
        x=q['comparisons']['wam_minus_servo']
        tabs.append(f"去掉黄油后，仅作描述性复核。完整模型成功 {q['arms']['wam']['successes']} / {x['n_pairs']}，原比例校正成功 {q['arms']['servo']['successes']} / {x['n_pairs']}，差值 {x['delta_pp']:+.2f} 个百分点，区间 {interval(x['ci95_pp'])}。该分析不决定是否通过。")
    tabs.append(f'## 每项任务的成功次数（每组 {n//10} 次）')
    tabs.append(table(['目标物体',*[NAMES[a] for a in arms],'相对比例校正净增'],
           [[CODES[i],*[arms[a]['task_successes'][i] for a in arms],f['task_net'][i]] for i in range(10)]))
    tabs.append('## 轨迹复核')
    tabs.append(f"共 {len(data):,} 条计分记录，{proof['distinct_simulations']:,} 次实际闭环仿真，执行了 {proof['unique_steps']:,} 个控制步。只有逐步命令、查询计划、反馈边界与重试全部匹配才可共用轨迹，共用记录 {proof['reused']:,} 条。已核对 {proof['matched_prefixes']:,} 个接管前的共同前缀和 {proof['forecasts']:,} 次抓取预测。计数包含相同查询的缓存命中，不能据此推断整机加速。")
    tabs.append(f"在仓库根目录运行 `python -S -m {code}.recheck` 可以使用标准库核对权重、计分日志和统计结果。全轨迹复核和案例重放另需本机原始文件。")
    return '\n\n'.join(tabs)+'\n'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('code',choices=['stage6b','stage6c'])
    args=p.parse_args()
    if args.code=='stage6b':
        from stage6b import recheck,statistics_b as stats
    else:
        from stage6c import recheck,statistics_c as stats
    folder=recheck.ARCHIVE
    record=recheck.reproduce(folder)
    data,_=stats.read_logs(folder)
    proof=recheck.read(folder/'audit.json')
    md=text(record,proof,data,args.code)
    path=folder.parent/'RESULTS.md'
    with path.open('x',encoding='utf-8',newline='\n') as f:f.write(md)
    print(path,md.splitlines()[2])
if __name__=='__main__':main()
