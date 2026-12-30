"""Independent arm and decision counts, plus a descriptive leave-one-task-out check."""
from collections import Counter
from stage6c.recheck import ARCHIVE, reproduce, check
from stage6c.statistics_c import read_logs

def main():
    result=reproduce(ARCHIVE)
    rows,_=read_logs(ARCHIVE)
    counts=Counter()
    net=Counter()
    for k,w in rows.items():
        if k[-1]!='wam':continue
        s,f,p,g=[rows[(*k[:-1],a)] for a in ('servo','fixed','prior','grasp')]
        check(f['trace_sha256']==p['trace_sha256'], 'fixed and prior not identical')
        check(w['option']==g['option'],'different grasp in placement ablation')
        changed=w['option']!=f['option']
        placement=bool(w['motion'])
        counts['cases']+=1
        counts['different_grasp']+=int(changed)
        counts['placement_override']+=int(placement)
        counts['changed_both']+=int(placement and changed)
        counts['changed_either']+=int(placement or changed)
        if not changed:check(f['trace_sha256']==g['trace_sha256'],'non-grasp divergence')
        if not placement:check(g['trace_sha256']==w['trace_sha256'],'non-placement divergence')
        for name,l,r in (('full_vs_servo',w,s),('full_vs_fixed',w,f),('grasp_vs_fixed',g,f),('full_vs_grasp',w,g)):
            delta=int(l['success'])-int(r['success'])
            counts[name+'_wins']+=int(delta==1)
            counts[name+'_losses']+=int(delta==-1)
            if name=='full_vs_servo':net[k[1]]+=delta
    n=counts['cases']
    check(n==960 and len(net)==10,'incomplete cases')
    base=result['groups']['equal']['comparisons']['wam_minus_servo']
    check([net[i] for i in range(10)]==base['task_net'],'paired net discrepancy')
    keep=[100*(sum(net.values())-v)/(n-n//10) for v in net.values()]
    print(dict(counts))
    print('Descriptive leave-one-task-out range, percentage points',min(keep),max(keep))
if __name__=='__main__':main()
