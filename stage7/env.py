"""Only permit the local simulator subprocess and the 5080. No web or cloud I/O."""
import sys,os,subprocess
from stage6.fast_sim import Libero as Parent, ROOT as SIM
from stage6.offline import guard
from stage7.scenes import BASE,PANELS,language

def command(bank,panel,training):
    if bank not in ('dev','rep1') or panel not in (*PANELS,'dev'):raise ValueError('unknown bank or panel')
    if training and bank!='dev':raise ValueError('labels forbidden')
    return [str(SIM/'.venv/Scripts/python.exe'),'-B','-u',str(SIM.parent/'stage7/worker7.py'),bank,panel]+(['--training'] if training else [])

def offline():
    def audit(event,args):
        if event=='subprocess.Popen':
            import subprocess
            exe,argv=args[:2]
            for bank in ('dev','rep1'):
                for panel in (*PANELS,'dev'):
                    for training in ((False,True) if bank=='dev' else (False,)):
                        cmd=command(bank,panel,training)
                        if exe in (None,cmd[0]) and argv in (cmd,subprocess.list2cmdline(cmd)):return
        guard(event,args)
    for k in ('HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY','DISABLE_TELEMETRY','DO_NOT_TRACK','TORCH_COMPILE_DISABLE','DISTUTILS_USE_SDK','VSCMD_SKIP_SENDTELEMETRY'):
        os.environ[k]='1'
    os.environ['USE_HUB_KERNELS']='NO'
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    sys.addaudithook(audit)

def gpu():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or 'RTX 5080' not in torch.cuda.get_device_name():
        raise EnvironmentError('Requires one local RTX 5080')
    return torch.cuda.get_device_name()

class Env(Parent):
    def __init__(self,bank,panel,training=False):
        self.task=0
        self.seed=1000
        self.training=training
        self.headless=False
        self.panel=panel
        e=dict(os.environ)
        for k in ('PYTHONPATH','PYTHONHOME','PYTHONPYCACHEPREFIX','VIRTUAL_ENV'):e.pop(k,None)
        e['PYTHONFAULTHANDLER']='1'
        self.process=subprocess.Popen(command(bank,panel,training),stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=SIM,env=e)

    def reset(self,init,task,**kwargs):
        self.task=int(task)
        obs=self._call('reset',init=int(init),hard=False,images=True)[0]
        if obs['task']!=language(self.panel,self.task):raise ValueError('language mismatch')
        return obs
