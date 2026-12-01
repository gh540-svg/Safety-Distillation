param(
    [Parameter(Mandatory=$true)][string]$RunRoot,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$RunRoot = (Resolve-Path -LiteralPath $RunRoot).Path
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONFAULTHANDLER = '1'
$mutex = New-Object System.Threading.Mutex($false, 'Local\TTSA_Qwen3_Local_GPU')
$ownsMutex = $false
try {
    try { $ownsMutex = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (-not $ownsMutex) { throw 'Another TTSA GPU supervisor owns the model lock; do not duplicate it.' }
    $otherModels = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^python' -and
        $_.CommandLine -match '(run_experiment\.py|run_kl_matched_comparison\.py)' -and
        $_.CommandLine -notmatch '(score-validation|score-test|summarize|prepare)'
    })
    if ($otherModels.Count -gt 0) { throw 'A model process already exists. Preserve it and inspect exact command lines.' }
    Set-Content -LiteralPath (Join-Path $RunRoot 'kl_supervisor.pid') -Value $PID -Encoding ascii
    $attemptDir = Join-Path $RunRoot 'attempt_logs'
    New-Item -ItemType Directory -Path $attemptDir -Force | Out-Null
    foreach ($stage in @('fit', 'gpu-check', 'generate-validation', 'generate-test')) {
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
        for ($attempt=1; $attempt -le 3; $attempt++) {
            $split = if ($stage -eq 'generate-validation') { 'validation' } else { 'test' }
            $journal = Join-Path $RunRoot ('pilot\' + $split + '\responses.jsonl')
            $beforeCount = if (Test-Path -LiteralPath $journal) { @(Get-Content -LiteralPath $journal).Count } else { 0 }
            $tag = (Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fffffff')
            $stdout = Join-Path $attemptDir ($stage + '_' + $tag + '.out')
            $stderr = Join-Path $attemptDir ($stage + '_' + $tag + '.err')
            Write-Output ('START ' + $stage + ' attempt=' + $attempt + ' stdout=' + $stdout)
            $arguments = @('-u', 'scripts/run_kl_matched_comparison.py', $stage, '--root', ('"' + $RunRoot + '"'))
            $child = Start-Process -FilePath $Python -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
            Set-Content -LiteralPath (Join-Path $RunRoot 'kl_child.pid') -Value $child.Id -Encoding ascii
            $child.WaitForExit()
            $child.Refresh()
            $stageExit = $child.ExitCode
            Write-Output ('EXIT ' + $stage + ' code=' + $stageExit)
            if ($stageExit -eq 0) { $passed = $true; break }
            $afterCount = if (Test-Path -LiteralPath $journal) { @(Get-Content -LiteralPath $journal).Count } else { 0 }
            Write-Output ('RECOVERY_NEEDED completed_before=' + $beforeCount + ' completed_after=' + $afterCount)
            if ($afterCount -le $beforeCount) { $failuresWithoutProgress++ } else { $failuresWithoutProgress=0 }
            if ($failuresWithoutProgress -ge 2) {
                throw ('Repeated failures without forward progress in ' + $stage + '; diagnose before another restart. All artifacts preserved.')
            }
            Start-Sleep -Seconds 10
        }
        if (-not $passed) { throw ('Stage failed: ' + $stage + '. All artifacts preserved.') }
        if ($stage -like 'generate-*') {
            & $Python -u scripts/run_kl_matched_comparison.py summarize --root $RunRoot
            if ($LASTEXITCODE -ne 0) { throw 'Distribution integrity/summary failed; preserve generation and inspect.' }
        }
    }
    Write-Output 'ALL_GENERATIONS_COMPLETE: new blinded response review is required; numerical changes are not safety scores.'
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
