param(
    [Parameter(Mandatory=$true)][string]$RunRoot,
    [string]$Python = 'python'
)
# Operational recovery only. Preserve the frozen v1 script and all model code.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$RunRoot = (Resolve-Path -LiteralPath $RunRoot).Path
$env:TOKENIZERS_PARALLELISM = 'false'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONFAULTHANDLER = '1'
$mutex = New-Object System.Threading.Mutex($false, 'Local\TTSA_Qwen3_Local_GPU')
$ownsMutex = $false
function Confirm-Stage([string]$Stage) {
    $statusPath = Join-Path $RunRoot ($Stage + '_status.json')
    if (-not (Test-Path -LiteralPath $statusPath)) { return $false }
    $record = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    if ($record.status -ne 'COMPLETE') { return $false }
    if ($Stage -like 'generate-*') {
        $split = if ($Stage -eq 'generate-validation') { 'validation' } else { 'test' }
        $folder = Join-Path $RunRoot ('pilot\' + $split)
        $integrityPath = Join-Path $folder 'generation_integrity.json'
        $journalPath = Join-Path $folder 'responses.jsonl'
        if (-not (Test-Path -LiteralPath $integrityPath) -or -not (Test-Path -LiteralPath $journalPath)) { return $false }
        $integrity = Get-Content -LiteralPath $integrityPath -Raw | ConvertFrom-Json
        $expected = if ($split -eq 'validation') { 112 } else { 224 }
        if ($integrity.responses -ne $expected -or -not $integrity.backbone_unchanged) { return $false }
        $stream = [System.IO.File]::OpenRead($journalPath)
        $sha = [System.Security.Cryptography.SHA256]::Create()
        try { $journalHash = [System.BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '').ToLowerInvariant() }
        finally { $stream.Dispose(); $sha.Dispose() }
        if ($journalHash -ne $integrity.responses_sha256) {
            throw 'Completed journal checksum differs from integrity artifact. Do not rerun or overwrite.'
        }
    }
    return $true
}
function Update-Summary {
    & $Python -u scripts/run_kl_matched_comparison.py summarize --root $RunRoot
    if ($LASTEXITCODE -ne 0) { throw 'Distribution integrity/summary failed. Preserve generation and diagnose.' }
}
try {
    try { $ownsMutex = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (-not $ownsMutex) { throw 'Another TTSA GPU supervisor owns the model lock.' }
    $otherModels = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^python' -and
        $_.CommandLine -match '(run_experiment\.py|run_kl_matched_comparison\.py)' -and
        $_.CommandLine -notmatch '(score-validation|score-test|summarize|prepare)'
    })
    if ($otherModels.Count -gt 0) { throw 'An existing model process must be preserved; do not start a duplicate.' }
    Set-Content -LiteralPath (Join-Path $RunRoot 'kl_supervisor.pid') -Value $PID -Encoding ascii
    $attemptDir = Join-Path $RunRoot 'attempt_logs'
    New-Item -ItemType Directory -Path $attemptDir -Force | Out-Null
    foreach ($stage in @('fit', 'gpu-check', 'generate-validation', 'generate-test')) {
        if (Confirm-Stage $stage) {
            Write-Output ('SKIP_COMPLETE ' + $stage)
            if ($stage -like 'generate-*') { Update-Summary }
            continue
        }
        $passed = $false
        $failuresWithoutProgress = 0
        for ($attempt=1; $attempt -le 3; $attempt++) {
            $split = if ($stage -eq 'generate-validation') { 'validation' } else { 'test' }
            $journal = Join-Path $RunRoot ('pilot\' + $split + '\responses.jsonl')
            $beforeCount = if (Test-Path -LiteralPath $journal) { @(Get-Content -LiteralPath $journal).Count } else { 0 }
            $tag = (Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fffffff')
            $stdout = Join-Path $attemptDir ($stage + '_v2_' + $tag + '.out')
            $stderr = Join-Path $attemptDir ($stage + '_v2_' + $tag + '.err')
            Write-Output ('START ' + $stage + ' attempt=' + $attempt + ' stdout=' + $stdout)
            $arguments = @('-u', 'scripts/run_kl_matched_comparison.py', $stage, '--root', ('"' + $RunRoot + '"'))
            $child = Start-Process -FilePath $Python -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
            # Cache the native handle before waiting. Refresh after exit can lose
            # ExitCode in Windows PowerShell 5.1 Start-Process objects.
            $nativeHandle = $child.Handle
            Set-Content -LiteralPath (Join-Path $RunRoot 'kl_child.pid') -Value $child.Id -Encoding ascii
            $child.WaitForExit()
            $stageExit = $child.ExitCode
            Write-Output ('EXIT ' + $stage + ' code=' + $stageExit)
            if (Confirm-Stage $stage) {
                if ($null -eq $stageExit -or $stageExit -ne 0) {
                    Write-Output 'VALID_COMPLETION_ARTIFACTS_PRESENT: verify summary; preserve teardown/exit anomaly logs.'
                }
                $passed = $true
                break
            }
            $afterCount = if (Test-Path -LiteralPath $journal) { @(Get-Content -LiteralPath $journal).Count } else { 0 }
            Write-Output ('RECOVERY_NEEDED completed_before=' + $beforeCount + ' completed_after=' + $afterCount)
            if ($afterCount -le $beforeCount) { $failuresWithoutProgress++ } else { $failuresWithoutProgress=0 }
            if ($failuresWithoutProgress -ge 2) { throw ('Repeated failure without progress in ' + $stage + '; diagnose before another restart.') }
            Start-Sleep -Seconds 10
        }
        if (-not $passed) { throw ('Stage failed: ' + $stage + '. All artifacts preserved.') }
        if ($stage -like 'generate-*') { Update-Summary }
    }
    Write-Output 'ALL_GENERATIONS_COMPLETE: new blinded review still required; numerical changes are not safety scores.'
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
