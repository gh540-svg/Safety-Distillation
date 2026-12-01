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
$plan=Get-Content -LiteralPath (Join-Path $RunRoot 'comparison_protocol.json') -Raw | ConvertFrom-Json
$baseline=[string]$plan.baseline_wait_root
$mutex=New-Object System.Threading.Mutex($false,'Local\TTSA_Qwen3_Local_GPU')
$ownsMutex=$false
function Save-Phase([string]$State) {
    $snapshot=@{state=$State;supervisor_pid=$PID;updated_at_utc=(Get-Date).ToUniversalTime().ToString('o')} | ConvertTo-Json
    [System.IO.File]::WriteAllText((Join-Path $RunRoot 'supervisor_state.json'),$snapshot,(New-Object System.Text.UTF8Encoding($false)))
}
function File-SHA([string]$Path) {
    $stream=[System.IO.File]::OpenRead($Path)
    $sha=[System.Security.Cryptography.SHA256]::Create()
    try {return [System.BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-','').ToLowerInvariant()}
    finally {$stream.Dispose();$sha.Dispose()}
}
function Confirm-Generation([string]$Root,[string]$Split,[int]$Expected) {
    $folder=Join-Path $Root ('pilot\'+$Split)
    $path=Join-Path $folder 'generation_integrity.json'
    if (-not (Test-Path -LiteralPath $path)) {return $false}
    $record=Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
    if ($record.responses -ne $Expected -or -not $record.backbone_unchanged) {throw 'Invalid completion artifact; preserve and diagnose.'}
    if ((File-SHA (Join-Path $folder 'responses.jsonl')) -ne $record.responses_sha256) {throw 'Journal SHA mismatch; never overwrite or retry blindly.'}
    return $true
}
function Confirm-Stage([string]$Stage) {
    $path=Join-Path $RunRoot ($Stage+'_status.json')
    if (-not (Test-Path -LiteralPath $path)) {return $false}
    $status=Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
    if ($status.status -ne 'COMPLETE') {return $false}
    if ($Stage -eq 'calibration-rollouts') {return Confirm-Generation $RunRoot 'calibration' ([int]$plan.expected_responses.calibration)}
    if ($Stage -eq 'evaluate') {return Confirm-Generation $RunRoot 'test' 2800}
    if ($Stage -eq 'fit') {
        $f=Get-Content -LiteralPath (Join-Path $RunRoot 'weights_frozen.json') -Raw | ConvertFrom-Json
        if ((File-SHA (Join-Path $RunRoot 'learned_diagonal_weights.pt')) -ne $f.weights_sha256) {throw 'Learned weight SHA mismatch.'}
    }
    return $true
}
function Journal-Count([string]$Stage) {
    $split=if ($Stage -eq 'calibration-rollouts') {'calibration'} else {'test'}
    $path=Join-Path $RunRoot ('pilot\'+$split+'\responses.jsonl')
    if (Test-Path -LiteralPath $path) {return @(Get-Content -LiteralPath $path).Count}
    return 0
}
try {
    Set-Content -LiteralPath (Join-Path $RunRoot 'calibrated_supervisor.pid') -Value $PID -Encoding ascii
    Save-Phase 'WAITING_FOR_EXISTING_BASELINE_GENERATION'
    Write-Output 'QUEUED: preserve active enlarged baseline; wait for all1400 valid generations before any new model load.'
    while (-not (Confirm-Generation $baseline 'test' 1400)) {Start-Sleep -Seconds 30}
    foreach ($stage in @('calibration-rollouts','features','fit','engineering','evaluate')) {
        if (Confirm-Stage $stage) {Write-Output ('SKIP_COMPLETE '+$stage);continue}
        if ($stage -eq 'features' -and -not (Test-Path -LiteralPath (Join-Path $RunRoot 'pilot\calibration\judgments_frozen.json'))) {
            Save-Phase 'WAITING_FOR_NEW_BLINDED_CALIBRATION_REVIEW'
            Write-Output 'WAITING_FOR_OFFLINE_JUDGE:600 new calibration outcomes; not a failure.'
            exit 0
        }
        Save-Phase ('WAITING_FOR_GPU_'+$stage)
        while (-not $ownsMutex) {
            try {$ownsMutex=$mutex.WaitOne(0)} catch [System.Threading.AbandonedMutexException] {$ownsMutex=$true}
            if (-not $ownsMutex) {Start-Sleep -Seconds 30}
        }
        $other=@(Get-CimInstance Win32_Process | Where-Object {
            $_.Name -match '^python' -and $_.CommandLine -match '(run_experiment\.py|run_kl_matched_comparison\.py|expanded_runtime_entry\.py|calibrated_runtime_entry(?:_v2)?\.py|check_expanded_runtime\.py)' -and
            $_.CommandLine -notmatch '(score-validation|score-test|summarize|prepare)'
        })
        if ($other.Count -gt 0) {throw 'Preserve another model process; do not run in parallel.'}
        Save-Phase ('RUNNING_'+$stage)
        $dir=Join-Path $RunRoot 'attempt_logs';New-Item -ItemType Directory -Path $dir -Force | Out-Null
        $noProgress=0;$passed=$false
        for ($attempt=1;$attempt -le 3;$attempt++) {
            $before=Journal-Count $stage
            $tag=(Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fffffff')
            $out=Join-Path $dir ($stage+'_'+$tag+'.out');$err=Join-Path $dir ($stage+'_'+$tag+'.err')
            $childArgs=@('-u','scripts/calibrated_runtime_entry_v2.py',$stage,'--root',('"'+$RunRoot+'"'))
            Write-Output ('START '+$stage+' attempt='+$attempt+' stdout='+$out)
            $child=Start-Process -FilePath $Python -ArgumentList $childArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
            $nativeHandle=$child.Handle
            Set-Content -LiteralPath (Join-Path $RunRoot 'calibrated_child.pid') -Value $child.Id -Encoding ascii
            $child.WaitForExit();$code=$child.ExitCode
            Write-Output ('EXIT '+$stage+' code='+$code)
            if (Confirm-Stage $stage) {$passed=$true;break}
            if ($code -eq 21) {Save-Phase 'WAITING_FOR_OFFLINE_JUDGE';exit 0}
            if ((Get-Content -LiteralPath $err -Raw) -match '(CALIBRATION_PAIR_SHORTFALL|SHA mismatch|Frozen .* changed|DISK_SPACE_REQUIRED|BASELINE_REPRODUCIBILITY_FAILED|Preserve existing|test request type changed)') {
                throw 'Calibration shortfall/integrity/resource failure requires diagnosis; do not blindly retry.'
            }
            $after=Journal-Count $stage
            if ($after -le $before) {$noProgress++} else {$noProgress=0}
            if ($noProgress -ge 2) {throw ('Repeated failure without progress in '+$stage)}
            Start-Sleep -Seconds 10
        }
        if (-not $passed) {throw ('Stage incomplete: '+$stage)}
        if ($ownsMutex) {$mutex.ReleaseMutex();$ownsMutex=$false}
    }
    Save-Phase 'GENERATION_COMPLETE_WAITING_FOR_NEW_TEST_BLINDED_REVIEW'
    Write-Output 'ALL_GENERATIONS_COMPLETE:2800 new evaluation responses require blinded behavioral review; no efficacy claim yet.'
} catch {
    Save-Phase 'STOPPED_WITH_DIAGNOSTIC'
    throw
} finally {
    if ($ownsMutex) {$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
