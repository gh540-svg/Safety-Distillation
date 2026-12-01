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
$configPath = Join-Path $RunRoot 'requested_config.json'
foreach ($stage in @('pilot-validate', 'pilot-evaluate')) {
    $statusPath = Join-Path $RunRoot ($stage + '_status.json')
    if (Test-Path -LiteralPath $statusPath) {
        $record = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
        if ($record.status -eq 'COMPLETE') {
            Write-Output ('SKIP_COMPLETE ' + $stage)
            continue
        }
    }
    $passed = $false
    $failuresWithoutProgress = 0
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        $split = if ($stage -eq 'pilot-validate') { 'validation' } else { 'test' }
        $journal = Join-Path $RunRoot ('pilot\' + $split + '\responses.jsonl')
        $beforeCount = if (Test-Path -LiteralPath $journal) { @(Get-Content -LiteralPath $journal).Count } else { 0 }
        Write-Output ('START ' + $stage + ' attempt=' + $attempt + ' ' + (Get-Date -Format o))
        & $Python -u scripts/run_experiment.py $stage --config $configPath --root $RunRoot
        $stageExit = $LASTEXITCODE
        if ($stageExit -eq 0) {
            $passed = $true
            break
        }
        $afterCount = if (Test-Path -LiteralPath $journal) { @(Get-Content -LiteralPath $journal).Count } else { 0 }
        Write-Output ('RECOVERY_NEEDED exit=' + $stageExit + ' completed_before=' + $beforeCount + ' completed_after=' + $afterCount)
        if ($afterCount -le $beforeCount) { $failuresWithoutProgress++ } else { $failuresWithoutProgress = 0 }
        if ($failuresWithoutProgress -ge 2) {
            throw ('Repeated failures without progress in ' + $stage + '; diagnosis required. Artifacts preserved.')
        }
        Start-Sleep -Seconds 10
    }
    if (-not $passed) { throw ('Stage failed: ' + $stage + '. Artifacts preserved.') }
    & $Python -u scripts/summarize_distribution_followup.py --root $RunRoot
    if ($LASTEXITCODE -ne 0) { throw 'Distribution summary failed; preserve generation and inspect logs.' }
}
Write-Output 'GENERATIONS_AND_LOGIT_TRACES_COMPLETE: blinded review of new long responses is still required for safety scores.'
