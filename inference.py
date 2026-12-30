"""Single-sample deterministic SmolVLA queries with optional CUDA graph replay."""
from unittest.mock import patch
import torch

class Predictor:
    def __init__(self,net,io,graph=True):
        self.net=net.eval()
        self.io=io
        self.use_graph=graph
        self.captured=None
        self.generator=torch.Generator(device="cuda")

    def _forward(self,batch,noise):
        with torch.autocast("cuda",torch.bfloat16,cache_enabled=False):
            result=self.net.predict_action_chunk(dict(batch),noise=noise)
        return result[0].float()*self.io.astd+self.io.amean

    def _vision(self,batch):
        with torch.autocast("cuda",torch.bfloat16):
            imgs,masks=self.net.prepare_images(batch)
            enc=self.net.model.vlm_with_expert
            return {**batch,"first":enc.embed_image(imgs[0]),"second":enc.embed_image(imgs[1]),
                    "m1":masks[0],"m2":masks[1]}

    def _policy(self,features,noise):
        from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
        with torch.autocast("cuda",torch.bfloat16,cache_enabled=False), patch.object(
            self.net.model.vlm_with_expert,"embed_image",new=lambda x:x
        ):
            result=self.net.model.sample_actions(
                [features["first"],features["second"]],[features["m1"],features["m2"]],
                features[OBS_LANGUAGE_TOKENS],features[OBS_LANGUAGE_ATTENTION_MASK],
                self.net.prepare_state(features),noise=noise)
        return result[0,:,:7].float()*self.io.astd+self.io.amean

    def _capture(self,batch,noise):
        # Hoist SmolVLA's constant scalar/list tensors out of CUDA capture.
        self.static={k:v.contiguous().clone() for k,v in batch.items()}
        self.noise=noise.clone()
        constants={}
        constructor=torch.tensor
        def constant(value,*args,**kw):
            if not str(kw.get("device","cpu")).startswith("cuda"):
                return constructor(value,*args,**kw)
            key=repr((value,args,kw))
            if key not in constants:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("unexpected uncached tensor constant")
                constants[key]=constructor(value,*args,**kw)
            return constants[key]
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream),patch.object(torch,"tensor",constant):
            for _ in range(3):
                self._policy(self.static,self.noise)
        torch.cuda.current_stream().wait_stream(stream)
        self.constants=constants
        self.captured=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.captured,stream=stream),patch.object(torch,"tensor",constant):
            self.output=self._policy(self.static,self.noise)
        for repeat in range(2):
            check=torch.randn_like(noise) if repeat else noise
            self.noise.copy_(check)
            self.captured.replay()
            ref=self._forward(batch,check)
            torch.testing.assert_close(self.output,ref,atol=1e-5,rtol=1e-5)
        print("CUDA graph validated against eager queries",flush=True)

    @torch.inference_mode()
    def query(self,obs,seed):
        batch=self.io.obs([obs])
        noise=torch.randn((1,50,32),device="cuda",generator=self.generator.manual_seed(seed))
        if not self.use_graph:
            return self._forward(batch,noise).cpu().numpy()
        batch=self._vision(batch)
        if self.captured is None:
            self._capture(batch,noise)
        for k,v in batch.items():
            self.static[k].copy_(v)
        self.noise.copy_(noise)
        self.captured.replay()
        return self.output.cpu().numpy()

if __name__=="__main__":
    from policy import build,IO,ROOT,TASK
    import numpy as np, time
    net=build()
    with np.load(ROOT/"data/train.npz") as d:
        ims=[d[x][:3] for x in ("camera1","camera2","state")]
    runner=Predictor(net,IO(net))
    for i in range(3):
        obs=dict(zip(("image","image2","state"),(im[i] for im in ims)),task=TASK)
        t=time.perf_counter()
        result=runner.query(obs,i)
        print(i,time.perf_counter()-t,result[0],torch.cuda.max_memory_allocated()/2**20)
        torch.testing.assert_close(result,runner._forward(runner.io.obs([obs]),torch.randn(1,50,32,device="cuda",generator=runner.generator.manual_seed(i))).detach().cpu().numpy(),atol=1e-5,rtol=1e-5)
