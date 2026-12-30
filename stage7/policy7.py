"""Reuse the frozen local two-camera checkpoints and graph validation."""
import threading
from stage4.common import ROOT,digest,read
from stage7.env import gpu
from stage7.scenes import language

MUTEX=threading.Lock()
def build(seed,panels=()):
    import torch
    from stage4.experiment import modelpath,FastPolicy,build as original
    from stage5.confirm import Cached
    print('Device',gpu(),flush=True)
    path=modelpath(seed)
    if digest(path)!=read(ROOT/'stage6c/candidate.json')['policies'][str(seed)]['sha256']:
        raise ValueError('Unexpected policy weights')
    torch.manual_seed(101)
    net=original(str(path.parent))
    instance=FastPolicy(net)
    tokenizer=net.model.vlm_with_expert.processor.tokenizer
    for panel in panels:
        for t in range(10):
            label=language(panel,t)
            instance.io.texts[label]=tokenizer(label+'\n',padding='max_length',truncation=True,max_length=48,return_tensors='pt').to('cuda')
    policy=Cached(instance)
    policy.validate()
    return policy
