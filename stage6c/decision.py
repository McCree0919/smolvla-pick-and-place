"""Method bindings for the independent replication using the same action interface."""
from stage4.common import ROOT,digest,read
from stage4.audit import check
from stage5.target import Target
from stage6b.decision import Decisions as Base
from stage6c.dynamics import Carry,Place,RUN

FOLDER=RUN/'challenge'
SPEC=ROOT/'stage6c/protocol.json'
LOCK=ROOT/'stage6c/candidate.json'

def frozen():
    rec=read(LOCK)
    for path,expected in rec['files'].items():
        check(digest(ROOT/path)==expected,'frozen input mismatch '+path)
    return rec

def reference(split):
    return RUN/'reference'/split

def trace(split,row):
    expected=reference(split) if (row.get('reuse') or row['arm'])=='servo' else FOLDER/split
    path=expected/row['trace']
    check(path.resolve().parent==expected/'traces' and digest(path)==row['trace_sha256'],'bad trace')
    return path

class Decisions(Base):
    def __init__(self):
        self.world=Carry()
        self.placement=Place()
        self.target=Target()
