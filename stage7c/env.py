"""Stage 7C evaluation bridge. Call offline() once before launching any workers."""
import os
from pathlib import Path
import subprocess
import sys

from stage6.offline import guard
from stage7.env import Env as Parent, SIM, gpu

ROWS = {"clean": range(96), "delay": range(96), "random": range(96, 112),
        "object": range(112, 128), "platform": range(128, 144)}
PANELS = tuple(ROWS)
WORKER = Path(__file__).resolve().with_name("worker.py")


def command(panel):
    if panel not in PANELS:
        raise ValueError("Expected a registered evaluation panel")
    return [str(SIM / ".venv/Scripts/python.exe"), "-B", "-u", str(WORKER), panel]


def offline():
    """Keep local inference on GPU 0 and permit only registered evaluation commands."""
    allowed = [command(panel) for panel in PANELS]

    def audit(event, args):
        if event == "subprocess.Popen":
            exe, argv = args[:2]
            for cmd in allowed:
                if exe in (None, cmd[0]) and argv in (cmd, subprocess.list2cmdline(cmd)):
                    return
            raise PermissionError("Stage 7C only launches registered evaluation workers")
        guard(event, args)

    for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE",
                 "HF_HUB_DISABLE_TELEMETRY", "DISABLE_TELEMETRY", "DO_NOT_TRACK",
                 "TORCH_COMPILE_DISABLE", "DISTUTILS_USE_SDK", "VSCMD_SKIP_SENDTELEMETRY"):
        os.environ[name] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    sys.addaudithook(audit)


class Env(Parent):
    """Native closed-loop bridge. The caller applies the registered actuator delay."""
    def __init__(self, panel):
        argv = command(panel)
        self.task, self.seed = 0, 1000
        self.training = self.headless = False
        self.panel = panel
        env = dict(os.environ)
        for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONPYCACHEPREFIX", "VIRTUAL_ENV"):
            env.pop(name, None)
        env["PYTHONFAULTHANDLER"] = "1"
        self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        cwd=SIM, env=env)
