param(
    [string]$PythonPath = "$HOME\miniforge3\envs\mlagents\python.exe"
)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    & $PythonPath -I setup_windows.py
    if ($LASTEXITCODE -ne 0) { throw "Failed to prepare the simulation environment" }
} finally {
    Pop-Location
}
