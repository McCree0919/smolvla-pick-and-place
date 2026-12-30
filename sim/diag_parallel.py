from concurrent.futures import ThreadPoolExecutor
import os,traceback,time,threading
import ctypes
os.environ["PYTHONFAULTHANDLER"]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
from client import Libero

class Mem(ctypes.Structure):
    _fields_=[("length",ctypes.c_ulong), ("load",ctypes.c_ulong)] + [(name,ctypes.c_ulonglong) for name in ["total","avail","commit","remaining","vtotal","vavail","ex"]]
def available():
    m=Mem()
    m.length=ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return f'free RAM {m.avail/2**30:.2f} GiB, remaining commit {m.remaining/2**30:.2f} GiB'
start=time.monotonic()
def log(*v):
    print(f'{time.monotonic()-start:.2f}',*v,available(),flush=True)
barrier=threading.Barrier(2,timeout=80)
def run(idx):
    with Libero() as e:
        log("worker", idx,e.process.pid)
        try:
            barrier.wait()
            o=e.reset(idx)
            log(idx,"OK",o['state'].tolist(),o['image'].mean())
            barrier.wait()
            step=e.step([0,0,0,0,0,0,-1])
            log(idx,step[-1])
        except Exception as exc:
            log(idx,"error",repr(exc))
            if not isinstance(exc,threading.BrokenBarrierError):
                traceback.print_exc()
            barrier.abort()
            time.sleep(.6)
            ret=e.process.poll()
            log(idx,"exit",ret,hex(ret & 0xffffffff) if ret is not None else None)
            return
    log(idx,"closed",e.process.returncode)
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(run,[0,1]))
