"""Run the upstream LeRobot SmolVLA with explicit LIBERO camera/state/action conventions."""
import json, os, time, hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model
from lerobot.configs.types import PolicyFeature, FeatureType
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, SmolVLAConfig
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

TASK = "pick up the butter and place it in the basket"
ROOT = Path(__file__).resolve().parent
CAM = ["observation.images.camera1", "observation.images.camera2"]

def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def build(start="base", steps=10):
    src=ROOT/"models"/start
    cfg = SmolVLAConfig(
        input_features={"observation.state":PolicyFeature(FeatureType.STATE,(8,)),
                        **{k:PolicyFeature(FeatureType.VISUAL,(3,256,256)) for k in CAM}},
        output_features={"action":PolicyFeature(FeatureType.ACTION,(7,))},
        vlm_model_name=str(ROOT/"models"/"vlm"), load_vlm_weights=False,
        prefix_length=0, pad_language_to="max_length", num_steps=steps,
        device="cuda", push_to_hub=False, n_action_steps=10,
        freeze_vision_encoder=True,train_expert_only=True, train_state_proj=True)
    path = src/"model.safetensors"
    if start in ("base","butter"):
        expected=json.loads((ROOT/"models/assets.lock.json").read_text())[start]["files"][path.name]["sha256"]
        assert sha(path)==expected
    net=SmolVLAPolicy(cfg)
    load_model(net, str(path), strict=True)
    net.model.vlm_with_expert.vlm.to(torch.bfloat16)
    net.eval().to("cuda")
    print("Loaded",start,sum(p.numel() for p in net.parameters()),"params /",
          sum(p.numel() for p in net.parameters() if p.requires_grad),"trainable",flush=True)
    return net

class IO:
    def __init__(self,net,stats_path=ROOT/"data/stats.json"):
        stats=json.loads(stats_path.read_text())
        def stat(name,key): return torch.as_tensor(stats[name][key],device="cuda",dtype=torch.float32)
        self.smean,self.sstd=stat("observation.state","mean"),stat("observation.state","std")
        self.amean,self.astd=stat("action","mean"),stat("action","std")
        tokenizer=net.model.vlm_with_expert.processor.tokenizer
        tokenizer.padding_side="right"
        self.text=tokenizer(TASK+"\n",padding="max_length",truncation=True,max_length=48,return_tensors="pt").to("cuda")
    def inputs(self,im1,im2,state):
        n=len(state)
        return {CAM[0]:im1.permute(0,3,1,2),CAM[1]:im2.permute(0,3,1,2),
                "observation.state":(state-self.smean)/(self.sstd+1e-8),
                OBS_LANGUAGE_TOKENS:self.text.input_ids.expand(n,-1),
                OBS_LANGUAGE_ATTENTION_MASK:self.text.attention_mask.bool().expand(n,-1)}
    def obs(self, observations):
        for o in observations:
            if o["task"].strip().lower()!=TASK: raise ValueError(o["task"])
        return self.inputs(*(torch.from_numpy(np.stack([o[k] for o in observations])).to("cuda") for k in ("image","image2","state")))

if __name__=="__main__":
    import sys
    torch.manual_seed(42)
    net=build(sys.argv[1] if len(sys.argv)>1 else "base")
    io=IO(net)
    print("Stats",io.smean,io.amean)
    with np.load(ROOT/"data/train.npz") as data:
        batch=io.inputs(*(torch.tensor(data[k][:1],device="cuda") for k in ["camera1","camera2","state"]))
    for _ in range(2):
        t=time.perf_counter()
        with torch.inference_mode(),torch.autocast("cuda",torch.bfloat16):
            a=net.predict_action_chunk(batch)
        print("actions", (a[0,:2]*io.astd+io.amean).cpu(),time.perf_counter()-t,torch.cuda.max_memory_allocated()/2**20)

