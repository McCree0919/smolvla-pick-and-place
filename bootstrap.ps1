# Windows PowerShell 5.1 / PowerShell 7. Run from a checkout with uv on PATH.
# Derived from the working .deps + Python 3.14 environment. A fresh install
# has not been tested. The simulator and data preparation have separate envs.
[CmdletBinding()]
param([switch] $CheckOnly)

$ErrorActionPreference = "Stop"
$Venv = Join-Path $PSScriptRoot ".policy"
$Python = Join-Path $Venv "Scripts\python.exe"
$Marker = Join-Path $Venv ".smolvla-policy"
$Requirements = Join-Path $PSScriptRoot "requirements-win.txt"

function Invoke-SmolVlaUv {
    & uv @args
    if ($LASTEXITCODE -ne 0) { throw "uv failed with exit code $LASTEXITCODE" }
}

if (-not $CheckOnly) {
    if (-not (Test-Path -LiteralPath $Venv)) {
        Invoke-SmolVlaUv venv --python 3.14 $Venv
        New-Item -Path $Marker -ItemType File | Out-Null
    }
    if (-not (Test-Path -LiteralPath $Marker -PathType Leaf)) {
        throw "An unrelated directory already exists at $Venv. Refusing to modify it."
    }
}
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "No policy interpreter at $Python. Run .\bootstrap.ps1 to install it."
}
& $Python -I -B -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 14) and sys.prefix != sys.base_prefix else 1)'
if ($LASTEXITCODE -ne 0) { throw "Expected a Python 3.14 virtual environment in $Venv" }

if (-not $CheckOnly) {
    Invoke-SmolVlaUv pip install --python $Python --torch-backend cu130 --requirements $Requirements
    Invoke-SmolVlaUv pip install --python $Python --no-deps "lerobot==0.7.1"
}

# -I ignores user site-packages and any PYTHONPATH pointing to the old .deps.
# Load only project code and local wheel imports. No weights or datasets needed.
$Probe = @'
import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, sys.argv[1])
import cv2, imageio, imageio_ffmpeg
import torch, torchvision
from transformers import AutoProcessor
from policy import SmolVLAPolicy, SmolVLAConfig
from importlib.metadata import version

if (version("lerobot"), torch.__version__, torchvision.__version__) != (
    "0.7.1", "2.11.0+cu130", "0.26.0+cu130"
):
    raise SystemExit("Unexpected LeRobot, torch or torchvision version")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("A CUDA device with BF16 support is required. Check the NVIDIA driver.")
x = torch.ones((8, 8), dtype=torch.bfloat16, device="cuda")
if (x @ x)[0, 0].item() != 8:
    raise SystemExit("CUDA BF16 matrix multiplication failed")
print("SmolVLA import and BF16 check passed", torch.__version__, torch.cuda.get_device_name())
'@
$Probe | & $Python -I -B - $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw "SmolVLA runtime check failed" }
Write-Host "Use this interpreter with PYTHONPATH unset: $Python"
