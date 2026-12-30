"""Short-horizon, action-conditioned dynamics in the closing region. Units are mm."""
import numpy as np
from stage4.common import OUT,ROOT,source,digest,save
DEST=OUT.parent/"stage5"
WEIGHTS=DEST/'transition.npz'

def features(s,v):
    return np.r_[1., v*1e3, s[:3], (s[6]-s[7])*.5]

def fit():
    path=WEIGHTS
    data={}
    samples={}
    anchors=[]
    for split in ("train","val"):
        samples[split]=[]
        for k in range(10):
            p=source(k,split);data[p.relative_to(ROOT).as_posix()]=digest(p)
            with np.load(p) as d:
                states=d["state"].astype(float)
                actions=d["action"].astype(float)
                episodes=d["episode_index"]
            poses=[]
            for i in np.unique(episodes):
                s=states[episodes==i];a=actions[episodes==i]
                c=np.where(a[:,6]>0)[0][0]
                if .007<s[c+14,6]<.036:
                    poses.append(s[c+5,:3])
                for t in range(2,min(len(s)-3,c+4)):
                    if s[t,2] < .025:continue
                    x=np.r_[features(s[t],s[t,:3]-s[t-1,:3]),a[t:t+3,:3].reshape(-1)]
                    y=(s[t+3,:3]-s[t,:3])*1e3
                    samples[split].append((x,y))
            if split=="train":anchors.append(np.median(poses,axis=0))
    x,y=map(np.stack,zip(*samples["train"]))
    w=np.linalg.solve(x.T@x+np.eye(x.shape[1])*.15,x.T@y)
    np.savez(path,coef=w,centers=np.array(anchors))
    metrics={}
    for split,xy in samples.items():
        a,b=map(np.stack,zip(*xy))
        dist=lambda arr:float(np.linalg.norm(arr,axis=1).mean())
        metrics[split]=dict(n=len(b),mm=dist(a@w-b),persistence=dist(b),
                            shuffled=dist(a[:,:-9]@w[:-9]+np.roll(a[:,-9:],len(b)//3,0)@w[-9:]-b))
    save(DEST/'transition.json',dict(inputs=data,metrics=metrics,sha256=digest(path)))
    print(metrics)
    print("control response",w[-9:].reshape(3,3,3).sum(axis=0))
    print("momentum",w[:4])
    print(np.round(np.array(anchors)*1000))

class Local:
    def __init__(self):
        with np.load(WEIGHTS) as m:
            self.coef=m["coef"]
            self.centers=m["centers"]
        self.B=self.coef[-9:].reshape(3,3,3).sum(axis=0)
        self.inverse=np.linalg.inv(self.B@self.B.T+np.eye(3)*6)

    def control(self,history,goal):
        s=history[-1]
        f=features(s,s[:3]-history[-2][:3])@self.coef[:-9]
        delta=(goal-s[:3])*1000
        return (delta-f)@self.B.T@self.inverse

if __name__=="__main__":fit()
