"""Fixed-resolution two-camera visual graph plus the verified SmolVLA policy graph."""
import numpy as np
import time
import torch
from policy import build,IO
from inference import Predictor
from stage4.common import *

class LanguageIO(IO):
    def __init__(self,net):
        super().__init__(net)
        tok=net.model.vlm_with_expert.processor.tokenizer
        self.texts={s:tok(s+"\n",padding="max_length",truncation=True,max_length=48,return_tensors="pt").to("cuda") for s in TASKS}

    def obs(self,observations):
        o,=observations
        self.text=self.texts[o["task"]]
        return self.inputs(*(torch.from_numpy(o[k][None]).to("cuda") for k in ("image","image2","state")))

class FastPolicy(Predictor):
    def __init__(self,net,visual_graph=True):
        super().__init__(net,LanguageIO(net))
        self.enable=visual_graph
        self.cam_graph=None

    def _prepare(self,images):
        base=self.net.model.vlm_with_expert.get_vlm_model()
        vision=base.vision_model
        # No padding at 512x512. Keep the exact learned positional embedding and SDPA mask.
        constants={}
        def get_pos(module,args,output):constants["pos"]=output
        def get_mask(module,args,kwargs):constants["mask"]=kwargs["attention_mask"]
        h1=vision.embeddings.position_embedding.register_forward_hook(get_pos)
        h2=vision.encoder.register_forward_pre_hook(get_mask,with_kwargs=True)
        try:
            self.net.model.vlm_with_expert.embed_image(images[0])
        finally:
            h1.remove();h2.remove()
        self.visual_constants=constants
        self.images=[x.clone() for x in images]
        def encode_one(image):
            patches=vision.embeddings.patch_embedding(image.to(dtype=vision.dtype))
            hidden=patches.flatten(2).transpose(1,2)+constants["pos"]
            encoded=vision.encoder(inputs_embeds=hidden,attention_mask=constants["mask"]).last_hidden_state
            return base.connector(vision.post_layernorm(encoded))
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                for i in self.images:encode_one(i)
        torch.cuda.current_stream().wait_stream(stream)
        self.cam_graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.cam_graph,stream=stream):
            self.visual_output=[encode_one(x) for x in self.images]
        self.cam_graph.replay()
        for i,v in zip(images,self.visual_output):
            ref=self.net.model.vlm_with_expert.embed_image(i)
            torch.testing.assert_close(v,ref,atol=1e-5,rtol=1e-5)
        print("Camera graph matches upstream features",flush=True)

    def _vision(self,batch):
        if not self.enable:return super()._vision(batch)
        with torch.autocast("cuda",torch.bfloat16,cache_enabled=False):
            images,masks=self.net.prepare_images(batch)
            if self.cam_graph is None:self._prepare(images)
            for dst,src in zip(self.images,images):dst.copy_(src)
            self.cam_graph.replay()
            return dict(batch,first=self.visual_output[0],second=self.visual_output[1],m1=masks[0],m2=masks[1])

    @torch.inference_mode()
    def validate(self):
        rows=[]
        for k in [0,6,9]:
            with np.load(source(k,"val")) as d:
                obs=dict(image=d["camera1"][10].copy(),image2=d["camera2"][10].copy(),
                         state=d["state"][10].copy(),task=TASKS[k])
            t=time.perf_counter()
            result=self.query(obs,117+k)
            seconds=time.perf_counter()-t
            noise=torch.randn(1,50,32,device="cuda",generator=self.generator.manual_seed(117+k))
            ref=self._forward(self.io.obs([obs]),noise).cpu().numpy()
            error=float(np.abs(ref-result).max())
            print("test",k,seconds,error,flush=True)
            if error>1e-5:raise ValueError(error)
            rows.append(dict(task=k,seconds=seconds,max_abs=error))
        return rows

if __name__=="__main__":
    import sys
    p=FastPolicy(build(sys.argv[1] if len(sys.argv)>1 else "base"))
    p.validate()
