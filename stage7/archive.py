"""Per-case lossless camera deduplication. Publish traces before the case marker."""
import io,hashlib
from pathlib import Path
import cv2
import numpy as np
from stage4.common import read,digest
from stage6c.draw import encoded
from stage7.platform_task import _install

def paths(folder,task,i,seed):
    name=f't{task}_i{i}_s{seed}'
    return folder/'cases'/(name+'.json'),folder/'traces'/(name+'.npz')

def pack(physical):
    table={};frames=[];items={}
    for arm,trace in physical.items():
        ids=[]
        for name,a in trace.items():
            if name!='rgb':items[arm+'_'+name]=a
        for pair in trace['rgb']:
            key=hashlib.sha256(pair.tobytes()).digest()
            if key not in table:
                ok,compressed=cv2.imencode('.png',pair.reshape(512,256,3),[cv2.IMWRITE_PNG_COMPRESSION,1])
                if not ok:raise ValueError('PNG encode failed')
                table[key]=len(frames)
                frames.append(compressed.ravel())
            ids.append(table[key])
        items[arm+'_ids']=np.asarray(ids,np.int32)
    items['frames']=np.concatenate(frames)
    items['offsets']=np.array([0]+list(np.cumsum([len(f) for f in frames])),np.int64)
    buf=io.BytesIO()
    np.savez(buf,**items)
    return buf.getvalue()

def unpack(path):
    with np.load(path,allow_pickle=False) as f:
        items=dict(f)
    buf=items.pop('frames')
    offsets=items.pop('offsets')
    if offsets[0] or offsets[-1]!=len(buf) or np.any(np.diff(offsets)<=0):raise ValueError('bad RGB chunks')
    all_rgb=[]
    for pos,end in zip(offsets,offsets[1:]):
        rgb=cv2.imdecode(buf[pos:end],cv2.IMREAD_UNCHANGED)
        if rgb is None or rgb.shape!=(512,256,3) or rgb.dtype!=np.uint8:raise ValueError('invalid pair')
        all_rgb.append(rgb.reshape(2,256,256,3))
    output={}
    for key,data in items.items():
        arm,name=key.split('_',1)
        trace=output.setdefault(arm,{})
        if name=='ids':
            if data.dtype!=np.int32 or data.min()<0 or data.max()>=len(all_rgb):raise ValueError('bad frame index')
            trace['rgb']=np.stack([all_rgb[i] for i in data])
        else:trace[name]=data
    return output

def store(folder,record,physical):
    marker,trace=paths(folder,record['task'],record['init'],record['seed'])
    content=pack(physical)
    _install(trace,content)
    record=dict(record,trace_sha256=hashlib.sha256(content).hexdigest())
    _install(marker,encoded(record))
    return record
