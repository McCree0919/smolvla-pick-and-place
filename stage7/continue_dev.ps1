# Follow the existing local collector. Never create a test bank or freeze a candidate.
$ErrorActionPreference='Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $deadline=(Get-Date).AddHours(10)
    function Wait-StageSevenOutput([scriptblock]$Ready,[string]$Name) {
        while (-not (& $Ready)) {
            if ((Get-Date) -gt $deadline) {throw "Review progress before resuming $Name"}
            Start-Sleep -Seconds 20
        }
        Write-Output "Confirmed $Name"
    }
    Wait-StageSevenOutput { (Get-ChildItem -LiteralPath 'runs/stage7/branches' -Filter 't*_i*.json').Count -eq 400 } '400 completed training and validation prefixes'
    if (-not (Test-Path -LiteralPath 'runs/stage7/fit.json')) {
        if (Test-Path -LiteralPath 'runs/stage7/model.npz'){throw 'Found weights without a completed receipt'}
        .\run.ps1 -m stage7.fit
        if ($LASTEXITCODE) {throw 'Check development fit logs'}
    }
    Wait-StageSevenOutput { Test-Path -LiteralPath 'runs/stage7/initial.json' } 'independent reset preflight'
    if ((Test-Path -LiteralPath 'runs/stage7/pilot/audit.json') -or (Test-Path -LiteralPath 'stage7/candidate.json')) {
        Write-Output 'Review existing pilot or freeze file'
    } else {
        .\run.ps1 -m stage7.execute pilot --workers 1
        if ($LASTEXITCODE) {throw 'Review pilot progress before resuming'}
    }
} finally {
    Pop-Location
}
