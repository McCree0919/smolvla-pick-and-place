"""Compare non-overlapping ten-step predictions against all validation actions."""
import argparse, json
import numpy as np
import torch
from safetensors.torch import load_model
from policy import ROOT, IO, build, sha

@torch.inference_mode()
def validate(net,io,data,bs):
    results=[]
    for ep in np.unique(data["episode_index"]):
        idx=np.flatnonzero(data["episode_index"]==ep)
        assert np.array_equal(data["frame_index"][idx],np.arange(len(idx)))
        predictions=[]
        for start in range(0,len(idx),10*bs):
            anchors=idx[start:start+10*bs:10]
            batch=io.inputs(*(torch.as_tensor(data[k][anchors],device="cuda") for k in ["camera1","camera2","state"]))
            g=torch.Generator(device="cuda").manual_seed(int(ep)*1000+start)
            z=torch.randn((len(anchors),50,32),device="cuda",generator=g)
            with torch.autocast("cuda",torch.bfloat16):
                y=net.predict_action_chunk(batch,noise=z)
            predictions.append((y[:,:10].float()*io.astd+io.amean).reshape(-1,7).cpu().numpy())
        pred=np.concatenate(predictions)[:len(idx)]
        target=data["action"][idx]
        if not np.isfinite(pred).all(): raise RuntimeError("non-finite output")
        results.append(dict(episode=int(ep),n=len(idx),
            motion_mae=float(np.abs(target[:,:6]-pred[:,:6]).mean()),
            gripper_accuracy=float(np.mean((pred[:,6]>=0)==(target[:,6]>=0)))))
    return {k:sum(r[k]*r["n"] for r in results)/len(data["action"]) for k in ["motion_mae","gripper_accuracy"]}|{"by_episode":results}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--batch",type=int,default=8)
    a=p.parse_args()
    folder=ROOT/a.checkpoint
    source=ROOT/"data/val.npz"
    with np.load(source,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    meta=json.loads((folder/"training.json").read_text())
    assert not set(meta["episodes"]).intersection(data["episode_index"])
    assert sha(folder/"model.safetensors")==meta["sha256"]
    assert meta["start"]=="base"
    torch.manual_seed(42)
    net=build()
    io=IO(net)
    result=dict(val_sha256=sha(source),frames=len(data["action"]),batch=a.batch,local_sha256=meta["sha256"])
    result["base"]=validate(net,io,data,a.batch)
    print("base",result["base"])
    # Reload all tensors; trainable tensors are FP32 and the frozen VLM remains BF16.
    load_model(net,str(folder/"model.safetensors"),strict=True)
    result["local"]=validate(net,io,data,a.batch)
    print("local",result["local"])
    (folder/"offline.json").write_text(json.dumps(result,indent=2,allow_nan=False))
