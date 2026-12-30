"""Run once before the multi-task fine-tune. Cache only frozen SigLIP features."""
import time,torch
from stage4.common import *
from policy import build
from train import encode

def main():
    net=build("base")
    base=digest(ROOT/"models/base/model.safetensors")
    waiting=set(range(10))
    deadline=time.monotonic()+1200
    started=time.monotonic()
    while waiting:
        if time.monotonic()>deadline:raise TimeoutError(waiting)
        for k in sorted(waiting):
            path=source(k)
            if not path.is_file():continue
            try:
                with np.load(path,allow_pickle=False) as d:
                    count=len(d["action"])
                    instruction=str(d["instruction"])
            except Exception: continue
            if instruction!=TASKS[k]: raise ValueError((k,instruction))
            h=digest(path)
            dest=cache(k)
            metadata=dest.with_suffix(".json")
            if dest.exists() and metadata.exists() and read(metadata)["source"]==h and read(metadata)["base"]==base:
                waiting.remove(k)
                continue
            if dest.exists(): raise RuntimeError(f"Stale features {dest}")
            print("cache begin",k,count,flush=True)
            with np.load(path,allow_pickle=False) as d:
                if k==6 and (ROOT/"data/train.npz").is_file():
                    previous=ROOT/"data"/f"features512-v1-{base[:12]}-{digest(ROOT/'data/train.npz')[:12]}.pt"
                    with np.load(ROOT/"data/train.npz") as prior:
                        same=previous.is_file() and all(np.array_equal(d[c],prior[c]) for c in ["episode_index","camera1","camera2"])
                    if same:
                        import shutil
                        shutil.copyfile(previous,dest)
                z=encode(net,d,dest,16)
                assert len(z)==2 and z[0].shape==(count,64,960)
                del z
            save(metadata,dict(source=h,base=base,features=digest(dest),frames=count,instruction=instruction))
            print("ready",k,round(time.monotonic()-started,1),flush=True)
            waiting.remove(k)
        if waiting:time.sleep(2)
    print("all encoded",flush=True)
if __name__=="__main__":main()
