"""A small conditional latent dynamics model. No simulator internals or task success oracle."""
import argparse, time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from stage4.common import *
from stage4.observations import pixels

HS=(5,10,20,30)
D=24
Z=2*D
K=30
OBS=OUT/"obs"
WM=OUT/"world_v2"

def half_gap(state):
    return (state[...,6]-state[...,7])*.5

class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("centers",torch.zeros(1536))
        self.register_buffer("basis",torch.zeros(2,768,D))
        self.register_buffer("offset",torch.zeros(8))
        self.register_buffer("scale",torch.ones(8))
        self.register_buffer("dscale",torch.tensor([.10,.12,.13,.02]))
        self.register_buffer("ascale",torch.tensor([.38,.42,.45,.06,.07,.08,1.0]))
        self.register_buffer("positions",torch.arange(K))
        self.net=nn.Sequential(nn.Linear(Z+8+10+K*8,384),nn.LayerNorm(384),nn.SiLU(),
              nn.Linear(384,384),nn.SiLU(),nn.Linear(384,256),nn.SiLU(),nn.Linear(256,Z+5))

    @torch.no_grad()
    def fit_representation(self,rgb,state):
        # Independent training-only PCA per view. Temper whitening to preserve dominant motion.
        self.offset.copy_(state.mean(0))
        self.scale.copy_(state.std(0).clamp(min=.012))
        self.centers.copy_(rgb.mean(0))
        for i,view in enumerate((rgb-self.centers).split(768,1)):
            cov=view.T@view/(len(view)-1)
            values,vectors=torch.linalg.eigh(cov)
            self.basis[i].copy_(vectors[:,-D:]/values[-D:].clamp(min=1e-6).pow(.4))
        self.basis.div_(self.encode(rgb).std())

    def encode(self,rgb):
        x=(rgb-self.centers).view(-1,2,768).transpose(0,1)
        return torch.bmm(x,self.basis).transpose(0,1).reshape(-1,Z)

    def forward(self,z,s,task_vec,a,h):
        valid=self.positions[None,:]<h[:,None]
        controls=(a/self.ascale).clamp(-5,5)*valid[:,:,None]
        x=torch.cat([z,(s-self.offset)/self.scale,task_vec,controls.flatten(1),valid.float()],1)
        y=self.net(x)
        pos=torch.cat((s[:,:3],half_gap(s)[:,None]),1)
        return z+y[:,:Z],pos+y[:,Z:Z+4]*self.dscale,y[:,-1]

class Forecast:
    """Only raw cameras and gripper/arm proprioception plus proposed commands at test time."""
    def __init__(self,folder=WM):
        self.net=Dynamics().cuda().eval()
        self.net.load_state_dict(torch.load(folder/"weights.pt",weights_only=True,map_location="cuda"))
        self.h=torch.tensor(HS,device="cuda")
        self.tasks=torch.eye(10,device="cuda")

    @torch.inference_mode()
    def __call__(self,obs,actions,task):
        rgb=torch.tensor(pixels(obs["image"],obs["image2"]),device="cuda")[None]
        z=self.net.encode(rgb)
        n=len(HS)
        s=torch.as_tensor(obs["state"],device="cuda").view(1,8).expand(n,8)
        actions=torch.as_tensor(actions[:K],device="cuda").expand(n,-1,-1)
        latent,pose,logit=self.net(z.expand(n,-1),s,self.tasks[task].expand(n,-1),actions,self.h)
        motion=(latent-z).square().mean(1).sqrt()
        # columns: estimated xyz, half-aperture in metres, empty-close risk, visual displacement.
        return torch.cat([pose,logit.sigmoid()[:,None],motion[:,None]],1).cpu().numpy()

def partition():
    train=[];valid=[];test=[]
    for name in ("train","val","replay","misses"):
        with np.load(OBS/(name+".npz")) as d:
            for eid in np.unique(d["episode"]):
                idx=d["episode"]==eid
                if name=="val":group=valid
                elif (name=="replay" and (eid-120)%4==3) or (name=="misses" and (eid-160)%3==2):group=test
                else:group=train
                group.append({k:d[k][idx] for k in ["rgb","state","action","task","episode"]})
    sets=[set(int(d["episode"][0]) for d in part) for part in [train,valid,test]]
    assert sum(map(len,sets))==len(set.union(*sets))==190
    return [{k:torch.as_tensor(np.concatenate([d[k] for d in part]),device="cuda") for k in part[0]} for part in (train,valid,test)]

def pack(model,d):
    ep=d["episode"];s=d["state"]
    ids=torch.arange(len(ep)-K,device="cuda")
    ids=ids[ep[ids]==ep[ids+K]]
    # Consecutive close and nearly shut fingers indicate an empty grasp, not task success.
    closed=d["action"][:,6]>0
    count=torch.arange(len(ep),device="cuda")
    start=torch.cat([torch.ones(1,device="cuda",dtype=torch.bool),ep[1:]!=ep[:-1]])
    # state[t] is measured before action[t]. Only commands through t-1 may form its label.
    prev_closed=torch.cat([torch.zeros_like(closed[:1]),closed[:-1]])
    last=torch.where(~prev_closed|start,count,-1).cummax(0).values
    empty=((count-last)>=7)&(half_gap(s)<.006)
    return dict(z=model.encode(d["rgb"]),s=s,t=F.one_hot(d["task"],10).float(),a=d["action"],
                ids=ids,empty=empty.float(),ep=ep)

def batch(m,d,i,h,other=None):
    j=i+h
    control=d["a"][(other if other is not None else i)[:,None]+m.positions]
    z,pose,logit=m(d["z"][i],d["s"][i],d["t"][i],control,h)
    goal=d["s"][j]
    truepose=torch.cat([goal[:,:3],half_gap(goal)[:,None]],1)
    return z,pose,logit,d["z"][j],truepose,d["empty"][j]

@torch.no_grad()
def validate(m,d):
    m.eval()
    metrics={}
    for horizon in HS:
        ids=d["ids"];h=torch.full_like(ids,horizon)
        z,pose,logit,truth,p,y=batch(m,d,ids,h)
        zs,ps,*_=batch(m,d,ids,h,ids.roll(len(ids)//3))
        s=d["s"][ids]; origin=torch.cat([s[:,:3],half_gap(s)[:,None]],1)
        def err(a,b):
            return dict(latent_rmse=float((a-truth).square().mean().sqrt()),
                        position_mm=float((b[:,:3]-p[:,:3]).norm(dim=1).mean()*1000),
                        gap_mae_mm=float((b[:,3]-p[:,3]).abs().mean()*1000))
        pos=y.bool();pred=logit>=0
        metrics[str(horizon)]=dict(n=len(ids),forecast=err(z,pose),persistence=err(d["z"][ids],origin),
             shuffled_actions=err(zs,ps),empty_tp=int((pos&pred).sum()),empty_fp=int((~pos&pred).sum()),
             empty_fn=int((pos&~pred).sum()),empty_tn=int((~pos&~pred).sum()),brier=float((logit.sigmoid()-y).square().mean()))
    return metrics

def train(args):
    torch.manual_seed(args.seed)
    start=time.time()
    folder=WM
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"weights.pt").exists(): raise FileExistsError(folder)
    m=Dynamics().cuda()
    train,val,held=partition()
    m.fit_representation(train["rgb"],train["state"])
    train,val,held=[pack(m,x) for x in [train,val,held]]
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=.0001,fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.0001)
    horizons=torch.tensor(HS,device="cuda")
    ids=train["ids"]
    print("wm train",len(ids),"windows",float(train["empty"].mean()),flush=True)
    rows=[]
    m.train()
    for k in range(1,args.steps+1):
        opt.zero_grad(set_to_none=True)
        i=ids[torch.randint(len(ids),(args.batch,),device="cuda")]
        h=horizons[torch.randint(len(HS),i.shape,device="cuda")]
        z,pose,logit,truth,target,y=batch(m,train,i,h)
        visual=(z-truth).square().mean()
        state=((pose-target)/m.dscale).square().mean()
        contact=F.binary_cross_entropy_with_logits(logit,y)
        loss=visual+2*state+.35*contact
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
        opt.step()
        schedule.step()
        if k in (1,args.steps) or k%250==0:
            row=dict(step=k,loss=float(loss.detach()),visual=float(visual.detach()),state=float(state.detach()),
                     empty=float(contact.detach()),seconds=time.time()-start)
            rows.append(row)
            print(row,flush=True)
    scores={"demonstrations":validate(m,val),"replays":validate(m,held)}
    path=folder/"weights.pt"
    torch.save(m.state_dict(),path)
    save(folder/"metrics.json",dict(recipe=vars(args),sha256=digest(path),source=digest(Path(__file__)),
         inputs={x.stem:digest(x) for x in OBS.glob("*.npz")},train_episodes=train["ep"].unique().tolist(),
         val_episodes=val["ep"].unique().tolist(),held_episodes=held["ep"].unique().tolist(),training=rows,
         parameters=sum(p.numel() for p in m.parameters()),metrics=scores))
    print(scores["replays"]["10"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=3000)
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--seed",type=int,default=701)
    train(p.parse_args())
