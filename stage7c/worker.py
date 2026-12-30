"""Stage 7C worker for local, evaluation-only LIBERO-Object and transfer scenes."""
from pathlib import Path
import sys


def main():
    channel = sys.stdout.buffer
    sys.stdout = sys.stderr
    root = Path(__file__).resolve().parents[1]
    # fast_sim_worker imports 'worker'. Resolve it to sim/worker.py.
    sys.path[:0] = [str(root / "sim"), str(root)]
    from stage6.offline import guard

    def audit(event, args):
        if event == "subprocess.Popen":
            raise PermissionError("No subprocesses from the Stage 7C simulator")
        guard(event, args)

    sys.addaudithook(audit)
    from stage6 import fast_sim_worker as fast
    from stage7c.env import ROWS
    if len(sys.argv) != 2 or sys.argv[1] not in ROWS:
        raise ValueError("Expected one Stage 7C evaluation panel")
    panel = sys.argv[1]
    base = root / "runs/stage7c"
    from stage6c.consistent import postwarm
    from stage6c.draw import WIDTH
    from stage7.scenes import language, starts

    class BankScene(fast.Scene):
        def __init__(self, task, seed, training, headless):
            if training or headless or seed != 1000 or type(task) is not int or not 0 <= task < 10:
                raise ValueError("Invalid evaluation setup")
            if panel in ("object", "platform"):
                if panel == "object":
                    from stage7.objects import build
                else:
                    from stage7.platform_task import build
                path, self.instruction = build(task, base / "custom" / panel)
                self.seed = seed
                self.training = self.headless = False
                self.env = fast.worker.OffScreenRenderEnv(
                    bddl_file_name=str(path), camera_heights=256, camera_widths=256,
                    control_freq=20, hard_reset=True)
                self.finished = True
            else:
                super().__init__(task, seed, training, headless)
            if self.instruction != language(panel, task):
                raise ValueError("Unexpected instruction")
            self.starts = starts(base / "bank", task, panel)
            if self.starts.shape != (144, WIDTH):
                raise ValueError("Expected 144 verified raw states per task")

        def reset(self, init, hard=False):
            if self.seed != 1000 or hard or type(init) is not int or init not in ROWS[panel]:
                raise ValueError("Invalid Stage 7C reset")
            super().reset(init, hard)
            postwarm(self.starts[init], self.env.get_sim_state(), self.env.check_success())

    fast.Scene = BankScene
    fast.serve(channel)


if __name__ == "__main__":
    main()
