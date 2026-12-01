param(
    [Parameter(Mandatory=$true)][string]$RunRoot,
    [string]$Python='python'
)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$RunRoot=(Resolve-Path -LiteralPath $RunRoot).Path
$env:TOKENIZERS_PARALLELISM='false'
$env:OMP_NUM_THREADS='1'
$env:PYTHONFAULTHANDLER='1'
$mutex=New-Object System.Threading.Mutex($false,'Local\TTSA_Qwen3_Local_GPU')
$ownsMutex=$false
function Count-Responses {
    $p=Join-Path $RunRoot 'pilot\test\responses.jsonl'
    if (Test-Path -LiteralPath $p) { return @(Get-Content -LiteralPath $p).Count }
    return 0
}
function Confirm-Complete {
    $p=Join-Path $RunRoot 'pilot\test\generation_integrity.json'
    if (-not (Test-Path -LiteralPath $p)) {return $false}
    $record=Get-Content -LiteralPath $p -Raw | ConvertFrom-Json
    if ($record.responses -ne 1400 -or -not $record.backbone_unchanged) {throw 'Invalid completion artifact; preserve and inspect.'}
    return $true
}
try {
    try {$ownsMutex=$mutex.WaitOne(0)} catch [System.Threading.AbandonedMutexException] {$ownsMutex=$true}
    if (-not $ownsMutex) {throw 'Another TTSA GPU supervisor owns the model lock.'}
    $other=@(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match '^python' -and $_.CommandLine -match '(run_experiment\.py|run_kl_matched_comparison\.py|run_expanded_test\.py|check_expanded_runtime\.py)' -and
        $_.CommandLine -notmatch '(score-validation|score-test|summarize|prepare)'
    })
    if ($other.Count -gt 0) {throw 'Preserve another active model process; do not duplicate GPU loads.'}
    Set-Content -LiteralPath (Join-Path $RunRoot 'expanded_supervisor.pid') -Value $PID -Encoding ascii
    $attemptDir=Join-Path $RunRoot 'attempt_logs'
    New-Item -ItemType Directory -Path $attemptDir -Force | Out-Null
    $failedWithoutProgress=0
    for ($attempt=1;$attempt -le 3;$attempt++) {
        if (Confirm-Complete) {Write-Output 'GENERATION_ALREADY_COMPLETE';break}
        $before=Count-Responses
        $tag=(Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fffffff')
        $out=Join-Path $attemptDir ('generate_'+$tag+'.out')
        $err=Join-Path $attemptDir ('generate_'+$tag+'.err')
        $args=@('-u','scripts/expanded_runtime_entry.py','generate','--root',('"'+$RunRoot+'"'))
        Write-Output ('START attempt='+$attempt+' stdout='+$out)
        $child=Start-Process -FilePath $Python -ArgumentList $args -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
        $nativeHandle=$child.Handle
        Set-Content -LiteralPath (Join-Path $RunRoot 'expanded_child.pid') -Value $child.Id -Encoding ascii
        $child.WaitForExit()
        $exitCode=$child.ExitCode
        $after=Count-Responses
        Write-Output ('EXIT code='+$exitCode+' before='+$before+' after='+$after)
        if (Confirm-Complete) {break}
        if ((Get-Content -LiteralPath $err -Raw) -match '(DISK_SPACE_REQUIRED|SHA256 mismatch|Input identity changed|Frozen .* changed|Duplicate or unexpected|Trace/token mismatch|Greedy/token mismatch)') {throw 'Integrity/space failure requires diagnosis; do not retry blindly.'}
        if ($after -le $before) {$failedWithoutProgress++} else {$failedWithoutProgress=0}
        if ($failedWithoutProgress -ge 2) {throw 'Repeated native failure without progress; diagnose before resuming.'}
        Start-Sleep -Seconds 10
    }
    if (-not (Confirm-Complete)) {throw 'Generation incomplete after bounded attempts; artifacts preserved.'}
    & $Python -u scripts/run_expanded_test.py summarize --root $RunRoot
    if ($LASTEXITCODE -ne 0) {throw 'Completed generation integrity failed; preserve and inspect.'}
    Write-Output 'ALL_GENERATIONS_COMPLETE: newly blinded outcome review required; do not restart generation.'
} finally {
    if ($ownsMutex) {$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
