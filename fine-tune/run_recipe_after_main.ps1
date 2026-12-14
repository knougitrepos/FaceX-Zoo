param(
    [Parameter(Mandatory=$true)]
    [int] $CoordinatorId
)
$ErrorActionPreference = 'Stop'
$campaign = 'F:\models\facex\diagnostics\survface_clean_v3_transfer_controls_v1\clean-v3-controls-s8972-v1'
$work = 'F:\models\facex\diagnostics\survface_recipe_timing_v1\adaface-s8972-v1'
$main = Get-CimInstance Win32_Process -Filter "ProcessId=$CoordinatorId"
if ($main -and $main.CommandLine -notlike '*run_clean_v3_transfer_after_dev.ps1*') {
    throw "The main coordinator PID has been reused"
}
if ($main) {
    Write-Output "$(Get-Date -Format o) Waiting for the main campaign PID $CoordinatorId"
    Wait-Process -Id $CoordinatorId
}
$last = Get-Content -LiteralPath "$campaign\coordinator.stdout.log" -Tail 1
if ($last -notlike '*Training, evaluation, report, and retention complete.*') {
    throw 'Main campaign did not finish. No supplementary GPU tasks started.'
}
$receipt = Get-Content -LiteralPath "$campaign\RAW_RETENTION_COMPLETE.json" -Raw | ConvertFrom-Json
if ($receipt.bundle -notmatch '^clean-v3-[a-f0-9]{20}$') { throw 'Missing main result ID' }
$bundle = Join-Path 'F:\ronbun_results\facex_workflow\derived\clean_v3_transfer_study_v1' $receipt.bundle
$algorithm = [System.Security.Cryptography.SHA256]::Create()
try {
    $stream = [System.IO.File]::OpenRead("$bundle\manifest.json")
    try {
        $sha = [System.BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace('-', '')
    } finally {
        $stream.Dispose()
    }
} finally {
    $algorithm.Dispose()
}
if ($sha -ne $receipt.bundle_manifest_sha256 -or $sha -ne (Get-Content "$bundle\COMPLETED" -Raw).Trim()) {
    throw 'Main result provenance mismatch'
}
if (Test-Path -LiteralPath "$work\EVALUATION_COMPLETED.json") {
    throw 'Supplement already published. Verify the prior bundle.'
}
Push-Location -LiteralPath $PSScriptRoot
try {
    Write-Output "$(Get-Date -Format o) Main campaign complete, starting the AdaFace supplement"
    py -3.11 -B -u -X faulthandler -m modules.survface_recipe_timing train
    if ($LASTEXITCODE -ne 0) { throw "Training stopped with exit code $LASTEXITCODE" }
    py -3.11 -B -u -X faulthandler -m modules.survface_recipe_evaluation
    if ($LASTEXITCODE -ne 0) { throw "Evaluation stopped with exit code $LASTEXITCODE" }
    Write-Output "$(Get-Date -Format o) Supplement complete"
} finally {
    Pop-Location
}
