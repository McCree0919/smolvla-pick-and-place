"""Match every grasp choice to the exact protected 42 mm approach, varying only goal."""
import numpy as np

# First command is 6C fixed. Second uses image displacement alone.
OFFSETS=((0,0,0),(10,0,0),(-10,0,0),(0,9,0),(0,-9,0),(7,6,-5),(5,5,6),(4,2,0))
N=len(OFFSETS)+1

def candidates(target,visual):
    wide=np.array(target,np.float32)
    wide[:2]+=visual[:2]
    return np.vstack((target,wide+np.asarray(OFFSETS,np.float32)/1000)).astype(np.float32)
