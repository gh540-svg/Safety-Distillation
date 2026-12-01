param(
    [Parameter(Mandatory=$true)][string]$RunRoot,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONFAULTHANDLER = '1'
# Call only after candidate generation has exited. All GPU stages are serial.
foreach ($stage in @('export-pool', 'judge-select', 'fit-observed', 'pilot-validate', 'pilot-evaluate')) {
    $statusPath = Join-Path $RunRoot ($stage + '_status.json')
    if (Test-Path -LiteralPath $statusPath) {
        $stageRecord = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
        if ($stageRecord.status -eq 'COMPLETE') {
            Write-Output ('SKIP_COMPLETE ' + $stage)
            continue
        }
    }
    Write-Output ('START ' + $stage + ' ' + (Get-Date -Format o))
    & $Python -u scripts/run_experiment.py $stage --config configs/offline_judge_pilot.json --root $RunRoot
    if ($LASTEXITCODE -ne 0) {
        throw ('Stage failed or requires review: ' + $stage + ', exit=' + $LASTEXITCODE + '. Artifacts preserved.')
    }
}
Write-Output 'GENERATIONS_COMPLETE: offline blinded outcome review remains required; no safety effectiveness result is implied.'
