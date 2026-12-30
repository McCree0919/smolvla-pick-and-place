# Usage: .\run.ps1 train.py --name my_run
# Use the isolated policy environment if installed; retain the verified local overlay as fallback.
$ErrorActionPreference = "Stop"
$Previous = @{}
foreach ($Key in "PYTHONPATH","HF_HUB_OFFLINE","HF_HOME","HF_HUB_DISABLE_TELEMETRY","OMP_NUM_THREADS","TOKENIZERS_PARALLELISM","PYTHONUTF8","PYTHONDONTWRITEBYTECODE") {
    $Previous[$Key] = [Environment]::GetEnvironmentVariable($Key,"Process")
}
Push-Location $PSScriptRoot
try {
    $Interpreter = Join-Path $PSScriptRoot ".policy\Scripts\python.exe"
    if (Test-Path -LiteralPath $Interpreter) {
        $env:PYTHONPATH = $null
    } elseif (Test-Path -LiteralPath "$PSScriptRoot\.deps\lerobot") {
        $Interpreter = (Get-Command python.exe -CommandType Application | Select-Object -First 1).Source
        $env:PYTHONPATH = "$PSScriptRoot\.deps"
    } else {
        throw "Create the policy environment first with .\bootstrap.ps1"
    }
    $env:PYTHONUTF8 = "1"
    $env:PYTHONDONTWRITEBYTECODE = "1"
    $env:HF_HOME = "$PSScriptRoot\.hf"
    $env:HF_HUB_OFFLINE = "1"
    $env:HF_HUB_DISABLE_TELEMETRY = "1"
    $env:OMP_NUM_THREADS = "4"
    $env:TOKENIZERS_PARALLELISM = "false"
    & $Interpreter -u @args
    if ($LASTEXITCODE -ne 0) { throw "Python failed (exit $LASTEXITCODE)." }
} finally {
    Pop-Location
    foreach ($Key in $Previous.Keys) {
        if ($null -eq $Previous[$Key]) {
            Remove-Item -LiteralPath "Env:$Key" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($Key,$Previous[$Key],"Process")
        }
    }
}
