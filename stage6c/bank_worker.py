"""Native worker identical to the existing simulator except for the bank of starts."""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__=='__main__':
    channel = sys.stdout.buffer
    sys.stdout = sys.stderr
    sys.path[:0] = [str(ROOT/'sim'),str(ROOT)]
    import multi_worker as multi
    import numpy as np
    from stage6c.draw import load_starts, sha
    if len(sys.argv)!=2 or sys.argv[1] not in ('check-01','independent'):
        raise ValueError('Pass a registered bank name')
    bank = ROOT/'runs'/'stage6c'/sys.argv[1]
    proof_path = bank.parent/('initial-check.json' if bank.name=='check-01' else 'initial.json')
    proof = json.loads(proof_path.read_bytes())
    if proof['bank_sha256'] != sha((bank/'manifest.json').read_bytes()):
        raise ValueError('Unverified starting poses')
    expected={(r['task'],r['init']):r['initial_hash'] for r in proof['samples']}

    class IndependentScene(multi.Scene):
        def __init__(self,task,seed):
            super().__init__(task,seed)
            self.task=task
            self.starts=load_starts(bank,task)

        def reset(self,init,hard=False):
            info, pixels = super().reset(init,hard)
            key = sha(pixels+np.asarray(info['state'],np.float32).tobytes())
            if key != expected[self.task,init]:
                raise ValueError('First observation differs from the verified bank')
            return info,pixels

    multi.Scene=IndependentScene
    multi.serve(channel)
