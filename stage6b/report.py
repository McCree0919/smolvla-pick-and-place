"""Package a portable interactive local experiment report after trace verification."""
import argparse,base64,json
from pathlib import Path
import numpy as np
from stage6b.show import checked,choose,ARMS
from stage6b.decision import FOLDER,trace,load,ROOT,read,LOCK,SPEC,digest,check,RUN
from stage6b.statistics_b import analyze,csv_bytes
from stage6b.film import read_pair

def context():
    rows,proof=checked()
    out=analyze(FOLDER)
    check(json.loads(json.dumps(out))==read(FOLDER/'results.json'),'unverified statistics')
    check(csv_bytes(out)==(FOLDER/'summary.csv').read_bytes(),'unverified summary')
    out['protocol']=digest(SPEC)
    out['audit']=read(FOLDER/'audit.json')
    out['fit']=read(RUN/'fit.json')
    out['fit'].pop('files')
    from stage6.recheck import reproduce, ARCHIVE
    original=reproduce(ARCHIVE)
    out['original']=dict(groups=original['groups'],stability=original['stability'],attribution=original['attribution'])
    out['grasp_fit']=read(ROOT/'stage6/evidence/fit.json')
    out['grasp_fit'].pop('source_files')
    keys='task init seed arm option success steps queries retries initial_hash trace_sha256'.split()
    out['rollouts']=[]
    for k,r in sorted(rows.items()):
        out['rollouts'].append(dict(condition=k[0],**{n:r[n] for n in keys},shared_from=r.get('reuse') or '',transport_option='' if r['motion'] is None else r['motion']))
    specs=read(RUN/'clips/comparisons.json')
    check(choose(rows)==specs,'case selection drift')
    examples=[]
    for spec in specs:
        case={k:spec[k] for k in ('task','init','seed','split')}
        for video,r in read_pair(spec):
            arm=r['arm']
            media=read(video.with_suffix('.json'))
            check(all(media[k]==v for k,v in proof.items()),'replay provenance mismatch')
            d=load(trace(case['split'],r))
            gap=(d['state'][:,6]-d['state'][:,7])*500
            case[arm]=dict(success=r['success'],steps=r['steps'],queries=r['queries'],option=r['option'],
                           motion=r['motion'],gap=np.round(gap,1).tolist(),events=r['events'],mp4=base64.b64encode(video.read_bytes()).decode())
        examples.append(case)
    return out,examples

def generate(path):
    if path.exists():raise FileExistsError(path)
    out,clips=context()
    html=(ROOT/'stage6b/dashboard.html').read_text(encoding='utf8')
    for key,obj in (('__RESULTS__',out),('__CLIPS__',clips)):
        check(html.count(key)==1,'template mismatch')
        html=html.replace(key,json.dumps(obj,allow_nan=False,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
    path.write_bytes(html.encode('utf8'))
    print(path,path.stat().st_size,digest(path))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    generate(p.parse_args().out)
