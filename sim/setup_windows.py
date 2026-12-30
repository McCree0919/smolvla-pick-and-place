"""Install the Windows simulation stack locally, without editing the base Python."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
SP = VENV / "Lib/site-packages"
PYTHON = VENV / "Scripts/python.exe"


def run(*args):
    subprocess.run(args, check=True, cwd=ROOT)


def main():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 10):
        raise SystemExit("Use 64-bit Windows Python 3.10")
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTHONPYCACHEPREFIX"):
        os.environ.pop(name, None)
    os.environ.update(UV_CACHE_DIR=str(ROOT / ".uv"), UV_NATIVE_TLS="true",
                      VSCMD_SKIP_SENDTELEMETRY="1")
    if not PYTHON.exists():
        run("uv", "venv", "--python", sys.executable, str(VENV))
    if not (VENV / "pyvenv.cfg").is_file():
        raise SystemExit(f"Missing venv marker for {VENV}")
    run("uv", "pip", "install", "--python", PYTHON, "--link-mode", "copy",
        "--no-deps", "-r", "requirements-win.txt")
    # Torch only reads the benchmark's packaged initial states. Never pip
    # install into, symlink to, or edit the parent Python environment.
    if find_spec("torch") is not None:
        purelib = sysconfig.get_path("purelib")
        (SP / "torch_from_conda.pth").write_text(purelib + "\n", encoding="utf-8")
    else:
        run("uv", "pip", "install", "--python", PYTHON, "--link-mode", "copy",
            "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.7.1")
    # Windows robosuite 1.4.0 loads this DLL from its own utils directory.
    # Disable its forced EGL override so MUJOCO_GL=glfw takes effect.
    shutil.copyfile(SP / "mujoco/mujoco.dll", SP / "robosuite/utils/mujoco.dll")
    macros = SP / "robosuite/macros.py"
    config = macros.read_text("utf-8-sig")
    config = config.replace("MUJOCO_GPU_RENDERING = True", "MUJOCO_GPU_RENDERING = False")
    config = config.replace('FILE_LOGGING_LEVEL = "DEBUG"', 'FILE_LOGGING_LEVEL = None')
    if "MUJOCO_GPU_RENDERING = False" not in config or "FILE_LOGGING_LEVEL = None" not in config:
        raise RuntimeError("Unexpected robosuite configuration")
    tmp = macros.with_suffix(".tmp")
    tmp.write_text(config, encoding="utf-8")
    tmp.replace(macros)
    private = macros.with_name("macros_private.py")
    if not private.exists():
        private.write_text("MUJOCO_GPU_RENDERING = False\n", encoding="ascii")
    lib = SP / "libero/libero"
    paths = {"benchmark_root": lib, "assets": lib / "assets",
             "bddl_files": lib / "bddl_files", "init_states": lib / "init_files",
             "datasets": lib / "datasets"}
    (ROOT / "cache").mkdir(exist_ok=True)
    (ROOT / "cache/config.yaml").write_text(json.dumps(paths, default=str), encoding="utf-8")
    run(PYTHON, "assets.py")
    run(PYTHON, "smoke.py")


if __name__ == "__main__":
    main()
