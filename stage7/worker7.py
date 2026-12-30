"""Private pipe worker. Only the dev configuration can snapshot and read object labels."""
import sys
from pathlib import Path
if __name__=='__main__':
    channel=sys.stdout.buffer
    sys.stdout=sys.stderr
    root=Path(__file__).resolve().parents[1]
    sys.path[:0]=[str(root/'sim'),str(root)]
    from stage6.offline import guard
    sys.addaudithook(guard)
    from stage6 import fast_sim_worker as fast
    import numpy as np
    from stage7.scenes import BASE, PANELS, starts, language
    from stage6c.consistent import postwarm
    bank, panel=sys.argv[1:3]
    train='--training' in sys.argv
    if bank not in ('dev','rep1') or (panel not in PANELS and panel!='dev'):
        raise ValueError('Unrecognized configuration')
    if (train or panel=='dev') and bank!='dev':raise PermissionError('Only development may branch')
    if bank=='dev' and panel in ('object','platform'):raise PermissionError('Transfer is held out')
    class BankScene(fast.Scene):
        def __init__(self,task,seed,training,headless):
            if panel in ('object','platform'):
                if panel=='object':from stage7.objects import build
                else:from stage7.platform_task import build
                path,self.instruction=build(task,BASE/'custom'/panel)
                self.seed=seed
                self.training=self.headless=False
                self.env=fast.worker.OffScreenRenderEnv(bddl_file_name=str(path), camera_heights=256,
                                      camera_widths=256, control_freq=20, hard_reset=True)
                self.finished=True
            else:super().__init__(task,seed,training,headless)
            if self.instruction!=language(panel,task):raise ValueError('Unexpected instruction')
            self.starts=starts(BASE/bank,task,panel)

        def reset(self,init,hard=False):
            super().reset(init,hard)
            postwarm(self.starts[init],self.env.get_sim_state(),self.env.check_success())
            if self.training:
                if not np.allclose(self.env.get_sim_state()[10:13], self.initial,atol=0.002):
                    raise RuntimeError('Unexpected target joint index')
    fast.Scene=BankScene
    fast.serve(channel)
