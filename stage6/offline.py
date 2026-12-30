"""Offline entrypoint. Reject outgoing Python sockets and unintended toolchain launches.
Usage: python -m stage6.offline reference  (or collect, fit, evaluate)
"""
import os
from pathlib import Path
import runpy
import sys

def guard(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.gethostbyname','socket.sendto','os.system'):
        raise PermissionError('Local experiments disable network and shell commands: '+event)
    if event=='subprocess.Popen':
        exe,argv=args[:2]
        allowed=Path(__file__).resolve().parents[1]/'sim'
        import subprocess
        python=str(allowed/'.venv/Scripts/python.exe')
        prefix=[python,'-B','-u']
        cmds=[prefix+[str(allowed/'multi_worker.py')]]
        for flags in ([],['--training'],['--training','--headless']):
            cmds.append(prefix+[str(Path(__file__).resolve().with_name('fast_sim_worker.py'))]+flags)
        if (exe not in (None,python)) or (argv not in cmds and argv not in [subprocess.list2cmdline(c) for c in cmds]):
            raise PermissionError('The offline runner only starts local LIBERO workers, denied: '+str(exe))

def main():
    module=sys.argv.pop(1)
    if module not in ('reference','collect','fit','evaluate','audit','pilot'):
        raise ValueError(module)
    for key in ('HF_HUB_OFFLINE','HF_HUB_DISABLE_TELEMETRY','DISABLE_TELEMETRY','DO_NOT_TRACK','TORCH_COMPILE_DISABLE','DISTUTILS_USE_SDK','VSCMD_SKIP_SENDTELEMETRY'):
        os.environ[key]='1'
    os.environ['USE_HUB_KERNELS']='NO'
    sys.addaudithook(guard)
    runpy.run_module('stage6.'+module,run_name='__main__')

if __name__=='__main__': main()

