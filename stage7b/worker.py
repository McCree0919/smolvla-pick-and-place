"""Native LIBERO-Object replay on a separate 96-layout bank, evaluation only."""
from pathlib import Path
import sys


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("clean", "delay"):
        raise ValueError("Expected one native evaluation panel")
    panel = sys.argv[1]
    channel = sys.stdout.buffer
    sys.stdout = sys.stderr
    root = Path(__file__).resolve().parents[1]
    # fast_sim_worker imports 'worker'. Resolve it to sim/worker.py, never this file.
    sys.path[:0] = [str(root / "sim"), str(root)]
    from stage6.offline import guard

    def audit(event, args):
        if event == "subprocess.Popen":
            raise PermissionError("No subprocesses from the Stage 7B simulator")
        guard(event, args)

    sys.addaudithook(audit)
    from stage6 import fast_sim_worker as fast
    from stage6c.consistent import postwarm
    from stage6c.draw import load_starts, WIDTH
    from stage7.scenes import language

    class BankScene(fast.Scene):
        def __init__(self, task, seed, training, headless):
            if training or headless or seed != 1000 or type(task) is not int or not 0 <= task < 10:
                raise ValueError("Invalid native evaluation setup")
            super().__init__(task, seed, training, headless)
            if self.instruction != language(panel, task):
                raise ValueError("Unexpected instruction")
            self.starts = load_starts(root / "runs/stage7b/bank", task)
            if self.starts.shape != (96, WIDTH):
                raise ValueError("Expected 96 verified raw states per task")

        def reset(self, init, hard=False):
            if self.seed != 1000 or hard or type(init) is not int or not 0 <= init < 96:
                raise ValueError("Invalid Stage 7B reset")
            super().reset(init, hard)
            postwarm(self.starts[init], self.env.get_sim_state(), self.env.check_success())

    fast.Scene = BankScene
    fast.serve(channel)


if __name__ == "__main__":
    main()
