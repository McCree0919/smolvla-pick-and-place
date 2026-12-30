"""Image-only guards layered on the frozen Stage 7C choice. No task ID or object labels."""
import numpy as np
import cv2
from stage7.control import Choose
from stage7.visual import FOCAL,CX,CAMERA_X,A,B
from stage5.control import repeat
from stage6.options import align

def silhouette(rgb,target):
    # First fixed-camera image. Infer the visible top along the vertical at
    # the original XY reference. Broad faces can bias this approximation.
    if rgb.shape!=(256,256,3) or rgb.dtype!=np.uint8: raise ValueError('bad camera')
    x,y=map(float,target[:2])
    depth=A*(CAMERA_X-x)+B*.65
    u=CX-FOCAL*y/depth
    v=CX+FOCAL*(A*.65-B*(CAMERA_X-x))/depth
    left,top=round(u)-14,round(v)-50
    right,bottom=left+29,top+59
    if left<0 or top<0 or right>256 or bottom>256: return None
    crop=rgb[top:bottom,left:right].astype(np.int16)
    peak=crop.max(axis=2)
    mask=((peak-crop.min(axis=2)>=32)|(peak<115)).astype(np.uint8)
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask,connectivity=8)
    choices=[]
    for j in range(1,n):
        _,b,w,h,size=(int(a) for a in stats[j])
        b+=top
        dx=abs(float(centers[j,0])+left-u)
        if size<45 or w<5 or h<6 or dx>12 or abs(b+h-v)>13: continue
        r=(b-CX)/FOCAL
        high=.65-(CAMERA_X-x)*(B+A*r)/(A-B*r)
        choices.append((dx+.55*abs(b+h-1-v),j,high,h,w))
    if not choices:return None
    _,_,high,h,w=min(choices)
    return dict(estimate_m=float(high),pixels=h,width=w)

def guard_height(z,shape):
    if shape is not None and .020<=shape['estimate_m']<=.070 and shape['pixels']<=25 and z>shape['estimate_m']:
        return float(np.clip(.30*shape['estimate_m'],.010,.020))
    return float(z)

def high_target(shape):
    return bool(shape is not None and shape['estimate_m']>=.10 and shape['pixels']>=30)

class Adaptive(Choose):
    def __init__(self,arm,world,target,visual,image):
        if arm not in ('height','path'):raise ValueError(arm)
        super().__init__('full',world,target,visual)
        self.shape=silhouette(image,target)
        self.path=arm=='path' and high_target(self.shape)
        self.routed=False

    def grasp(self,target,history):
        option=super().grasp(target,history)
        goal=self.target.copy()
        old=float(goal[2])
        goal[2]=guard_height(old,self.shape)
        self.target=goal
        self.decision.update(shape=self.shape,original_z=old,goal=goal.tolist(),routed=self.routed)
        return option

    def execute(self,plan,history,commands,retries,issue):
        # Only the second ablation enables this open-gripper approach.
        # Use the normal 20-step boundary. No extra interval or hidden commands.
        t=len(commands)
        if self.path and not self.used and t==20:
            anchor=self.target.copy()
            anchor[:2]+=self.visual[:2]
            anchor[2]=np.clip(self.shape['estimate_m']+.077,.215,.275)
            self.events.append(['overhead',t])
            self.routed=True
            for n in (3,3,3,3,3,3,2):
                delta=(anchor-history[-1][:3])/.071
                if issue(repeat(np.clip(delta,-.74,.74),-1,n)):break
            return False
        if self.routed and not self.used and t==40:
            self.option=int(self.choose(self.target,history))
            self.used=True
            align(self.option,self.target,history,issue,self.events,lambda:len(commands))
            return False
        return super().execute(plan,history,commands,retries,issue)
