"""Use the existing simulator protocol with independent physical starting states."""
from pathlib import Path
import os,subprocess,sys
from sim.multi_client import Libero as Official, ROOT as SIM, _task_id
from stage6.offline import guard

def command(bank):
    if bank not in ('check-01','independent'):raise ValueError('unregistered bank')
    return [str(SIM/'.venv/Scripts/python.exe'),'-B','-u',str(Path(__file__).resolve().with_name('bank_worker.py')),bank]

def offline(event,args):
    if event=='subprocess.Popen':
        exe,argv=args[:2]
        for bank in ('independent','check-01'):
            cmd=command(bank)
            if exe in (None,cmd[0]) and argv in (cmd,subprocess.list2cmdline(cmd)):
                return
    guard(event,args)

class Libero(Official):
    def __init__(self,task=6,seed=1000,*,bank='independent'):
        self.task,self.seed=_task_id(task),int(seed)
        env=dict(os.environ)
        for key in ('PYTHONPATH','PYTHONHOME','PYTHONPYCACHEPREFIX','VIRTUAL_ENV'):
            env.pop(key,None)
        env['PYTHONFAULTHANDLER']='1'
        self.process=subprocess.Popen(command(bank),stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                       cwd=SIM,env=env)

if __name__=='__main__':
    import hashlib,json
    import numpy as np
    sys.addaudithook(offline)
    root=Path(__file__).resolve().parents[1]/'runs/stage6c'
    proof=json.loads((root/'initial-check.json').read_bytes())
    count=0
    with Libero(bank='check-01') as env:
        for row in proof['samples']:
            obs=env.reset(init=row['init'],task=row['task'])
            key=hashlib.sha256(b''.join(obs[k].tobytes() for k in ('image','image2','state'))).hexdigest()
            if key!=row['initial_hash']:raise ValueError('Different initial observation')
            action=np.zeros((4,7),np.float32)
            action[:,6]=-1.
            _,_,terminal,info=env.chunk(action,sparse=True)[0]
            if info['step']!=4 or terminal:raise ValueError('Unexpected sim step')
            count+=1
    print('Verified',count,'observation hashes and zero-motion chunks')
