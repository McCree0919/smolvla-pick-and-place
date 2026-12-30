"""Action-conditioned event horizons and closed-loop grasp recovery for LIBERO OSC_POSE."""
import numpy as np

ARMS=("fixed10","fixed30","heuristic","adaptive","recovery","full")
MODEL_ARMS=("adaptive","recovery","full")
H=(5,10,20,30)
LIMIT=280

def gap(state):
    return float((state[6]-state[7])*.5)

def bounded(outputs):
    a=np.asarray(outputs,dtype=np.float32)
    if not np.isfinite(a).all():raise ValueError("Nonfinite policy output")
    a=np.clip(a,-1,1)
    if a.shape!=(50,7) or not np.isfinite(a).all():raise ValueError("Invalid policy output")
    a[:,6]=np.where(a[:,6]>=0,1.,-1.)
    return a

def horizon(state,actions,f):
    """Use 10-step feedback for approach. Extend stable transport until predicted events."""
    q=gap(state)
    if not (.0065<=q<.035) or actions[0,6]<0:return 10
    delta=np.abs(f[:,3]-q)
    crossing=(delta>.006)|(f[:,4]>.30)
    # A visual change accompanied by descending motion deserves an earlier observation.
    descending=(f[:,2]<state[2]-.045)&(f[:,5]>.89)
    risky=np.flatnonzero(crossing|descending)
    if len(risky):
        return (10,10,10,20)[int(risky[0])]
    # Bound drift during fast transfers even if the aperture is steady.
    return 20 if f[-1,5]>1.10 or np.linalg.norm(f[-1,:3]-state[:3])>.19 else 30

def decide(arm,state,actions,forecast,closed_steps,elapsed,retries,prior_gap=None):
    """Both retry tests use only proprioception, policy output and observation-derived predictions."""
    if arm not in ARMS:raise ValueError(arm)
    retry_possible=(retries==0 and elapsed<=185 and closed_steps>=8 and gap(state)<.0065)
    if arm=="heuristic":
        # Direct gripper-command change rule, without learned dynamics.
        n=10 if np.any(actions[:20,6]!=actions[0,6]) or (0<closed_steps<15) else 20
        return n,retry_possible
    if arm not in MODEL_ARMS:return (10 if arm=="fixed10" else 30),False
    if forecast.shape!=(4,6) or not np.isfinite(forecast).all():raise ValueError("Bad dynamics forecast")
    # Confirm empty carry by predicting either a persistent near-zero aperture or a
    # future empty-close event. Avoid retreating from an ordinary scripted release.
    # A failed lift can already have turned into a predicted release. Compare the
    # measured half-aperture with the forecast made before this chunk as well.
    unexpected_empty=prior_gap is not None and prior_gap-gap(state)>.007
    evidence=(unexpected_empty or forecast[0,4]>.28 or forecast[1,4]>.35 or
              (forecast[0,3]<.009 and forecast[0,2]>=state[2]-.015))
    retry=arm in ("recovery","full") and retry_possible and bool(evidence)
    return (10 if arm=="recovery" or closed_steps<6 else horizon(state,actions,forecast)),retry

def retreat(state,home,index):
    """Lift vertically with open fingers and return toward the observed starting pose."""
    a=np.zeros((3,7),np.float32)
    a[:,6]=-1
    delta=home[:3]-state[:3]
    if index<3:
        delta[:2]=0
        delta[2]=max(0,delta[2])
    a[:,:3]=np.clip(delta/.085,-.72,.72)
    # The starting tool points down. Use visual feedback from the policy for the next grasp.
    return a

class Delay:
    """Single synthetic actuator fault for a separate stress test only."""
    def __init__(self,stress):
        self.stress=stress
        self.first=None
    def apply(self,requested,elapsed):
        a=requested.copy()
        if not self.stress:return a
        close=np.flatnonzero(a[:,6]>0)
        if self.first is None and len(close):self.first=elapsed+int(close[0])
        if self.first is not None:
            t=np.arange(len(a))+elapsed
            a[(t>=self.first)&(t<self.first+14),6]=-1
        return a
