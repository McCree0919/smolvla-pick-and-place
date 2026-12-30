"""Use the same network-free entrypoint as Stage 6A."""
import os,sys,runpy
from stage6.offline import guard

def main():
    module=sys.argv.pop(1)
    if module not in ('reference','sample','fit','evaluate','audit','pilot','collect','extra'):
        raise ValueError(module)
    for key in ('HF_HUB_OFFLINE','HF_HUB_DISABLE_TELEMETRY','DISABLE_TELEMETRY','DO_NOT_TRACK','TORCH_COMPILE_DISABLE','DISTUTILS_USE_SDK','VSCMD_SKIP_SENDTELEMETRY'):
        os.environ[key]='1'
    os.environ['USE_HUB_KERNELS']='NO'
    sys.addaudithook(guard)
    runpy.run_module('stage6b.'+module,run_name='__main__')
if __name__=='__main__':main()
