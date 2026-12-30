"""Small, solid silhouettes. Refine longitudinal grasp position using the initial fixed RGB only."""
import cv2
import numpy as np
from stage7.visual import FOCAL,CX,CAMERA_X,A,B
from stage8.control import high_target
from stage9.control import Placement,placement

CAP=.60
def projection(rgb,target):
    # Use the existing background mask in a slightly taller window so the near
    # edge remains visible even if the reference point lies behind the centre.
    x,y=map(float,target[:2])
    depth=A*(CAMERA_X-x)+B*.65
    u=CX-FOCAL*y/depth
    v=CX+FOCAL*(A*.65-B*(CAMERA_X-x))/depth
    left,top=round(u)-14,round(v)-50
    right,bottom=left+29,top+68
    if left<0 or top<0 or right>256 or bottom>256:return None
    crop=rgb[top:bottom,left:right].astype(np.int16)
    peak=crop.max(axis=2)
    mask=((peak-crop.min(axis=2)>=32)|(peak<115)).astype(np.uint8)
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask,connectivity=8)
    choices=[]
    for j in range(1,n):
        _,b,w,h,size=(int(a) for a in stats[j])
        b+=top
        dx=abs(float(centers[j,0])+left-u)
        if size<45 or w<5 or h<6 or dx>12 or abs(b+h-v)>16:continue
        r=(b-CX)/FOCAL
        high=.65-(CAMERA_X-x)*(B+A*r)/(A-B*r)
        choices.append((dx+.55*abs(b+h-1-v),j,high,h,w,b,size))
    if not choices:return None
    _,_,high,h,w,b,size=min(choices)
    # Intersect the lowest visible pixel with the support plane. A roughly
    # square footprint puts the grasp centre half a projected width behind it.
    ray=(b+h-.5-CX)/FOCAL
    near=CAMERA_X-.65*(A-B*ray)/(B+A*ray)
    width=w*(A*(CAMERA_X-near)+B*.65)/FOCAL
    if (.035<width<.055 and .030<high<.060 and size/(h*w)>.87
        and .55<high/width<1.4):
        return float(near-.5*width)
    return None

def eligible(x,old):
    return x is not None and .012<abs(x-old)<.032

def limit_xy(sequence,history,log):
    # Lift has zero XY. Descent is already capped at .56. This changes only
    # the horizontal transit command, with the same feedback budget and gains.
    for block in sequence:
        if np.max(np.abs(block[:,:2]))>CAP:
            log.setdefault('limited_at',len(history)-1)
            block=block.copy()
            block[:,:2]=np.clip(block[:,:2],-CAP,CAP)
            log['blocks']=log.get('blocks',0)+1
        yield block

class Grasp(Placement):
    def __init__(self,arm,world,target,visual,image):
        if arm not in ('center','slow','both'):raise ValueError(arm)
        super().__init__('place',world,target,visual,image)
        self.fix_x=arm in ('center','both')
        self.limit=arm in ('slow','both')
        self.estimate=projection(image,target)
        self.detail={}

    def grasp(self,target,history):
        option=super().grasp(target,history)
        old=float(self.target[0])
        active=eligible(self.estimate,old)
        self.detail.update(original_x=old,estimated_x=self.estimate,active=active)
        if active and self.fix_x:
            self.target=self.target.copy()
            self.target[0]=self.estimate
            self.decision['goal']=self.target.tolist()
        return option

    def execute(self,plan,history,commands,retries,issue):
        if (self.limit and self.detail.get('active') and self.used
                and self.offset is not None and self.move is None):
            seq=placement(self.offset,history,high_target(self.shape),False,self.place_log)
            self.move=limit_xy(seq,history,self.detail)
        return super().execute(plan,history,commands,retries,issue)
