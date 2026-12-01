param(
 [Parameter(Mandatory=$true)][string]$RunRoot,
 [string]$Python='python'
)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$RunRoot=[System.IO.Path]::GetFullPath($RunRoot)
if(-not $RunRoot.StartsWith(($projectRoot+'\runs\'),[System.StringComparison]::OrdinalIgnoreCase)){throw 'Exact project run root required'}
$env:TOKENIZERS_PARALLELISM='false';$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1'
$env:PYTHONFAULTHANDLER='1';$env:PYTHONIOENCODING='utf-8';$env:PYTHONUNBUFFERED='1'
$mutex=New-Object System.Threading.Mutex($false,'Local\TTSA_Random_Position_Unsafe_KL030_v4')
$owns=$false
function Save-Phase([string]$Phase){
 $record=@{state=$Phase;supervisor_pid=$PID;run_root=$RunRoot;expected=600;operational_extension='explicit_budget_v2';updated_at_utc=(Get-Date).ToUniversalTime().ToString('o')}
 [System.IO.File]::WriteAllText((Join-Path $RunRoot 'supervisor_state.json'),($record|ConvertTo-Json),(New-Object System.Text.UTF8Encoding($false)))
}
function Count-Pairs{
 $path=Join-Path $RunRoot 'pilot\test\responses.jsonl'
 if(Test-Path -LiteralPath $path){return @(Get-Content -LiteralPath $path -Encoding UTF8).Count};return 0
}
function Complete{
 $path=Join-Path $RunRoot 'pilot\test\generation_integrity.json'
 if(-not(Test-Path -LiteralPath $path)){return $false}
 $value=Get-Content -LiteralPath $path -Raw -Encoding UTF8|ConvertFrom-Json
 if($value.responses -ne 600 -or -not $value.backbone_unchanged -or $value.actual_policy_budget -ne .03){throw 'Invalid completion artifact; diagnose'}
 $stream=[System.IO.File]::OpenRead((Join-Path $RunRoot 'pilot\test\responses.jsonl'))
 try{$sha=[System.Security.Cryptography.SHA256]::Create();try{$actual=([BitConverter]::ToString($sha.ComputeHash($stream))).Replace('-','').ToLowerInvariant()}finally{$sha.Dispose()}}finally{$stream.Dispose()}
 if($actual -ne $value.responses_sha256){throw 'Completed journal hash mismatch'}
 return $true
}
try{
 try{$owns=$mutex.WaitOne(0)}catch [System.Threading.AbandonedMutexException]{$owns=$true}
 if(-not $owns){throw 'Owned v4 supervisor already active; no duplicate'}
 $others=@(Get-CimInstance Win32_Process|Where-Object{$_.ProcessId -ne $PID -and $_.Name -match '^python|powershell' -and $_.CommandLine -and $_.CommandLine.Contains($RunRoot)})
 if($others.Count -gt 0){throw 'Owned process still active; preserve it and do not duplicate'}
 Set-Content -LiteralPath (Join-Path $RunRoot 'random_position_supervisor_v4.pid') -Value $PID -Encoding ascii
 if(Complete){Save-Phase 'GENERATION_COMPLETE_WAITING_FOR_FRESH_BLINDED_REVIEW';exit 0}
 $failurePath=Join-Path $RunRoot 'native_failure_history.jsonl';$history=@()
 if(Test-Path -LiteralPath $failurePath){$history=@(Get-Content -LiteralPath $failurePath -Encoding UTF8|ForEach-Object{$_|ConvertFrom-Json})}
 $noProgress=0
 for($i=$history.Count-1;$i -ge 0;$i--){if($history[$i].after -le $history[$i].before){$noProgress++}else{break}}
 if($history.Count -ge 3 -or $noProgress -ge 2){throw 'Cumulative native retry bound exhausted'}
 Save-Phase 'RUNNING_ENGINEERING_AND_EVALUATE';$completed=$false
 for($attempt=$history.Count+1;$attempt -le 3;$attempt++){
  $before=Count-Pairs;$tag=(Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fffffff')
  $dir=Join-Path $RunRoot 'attempt_logs';New-Item -ItemType Directory -Path $dir -Force|Out-Null
  $out=Join-Path $dir ('evaluate_v4_'+$tag+'.out');$err=Join-Path $dir ('evaluate_v4_'+$tag+'.err')
  $childArgs=@('-u','scripts/run_random_position_unsafe_sampling_v2.py','evaluate','--root',('"'+$RunRoot+'"'))
  $child=Start-Process -FilePath $Python -ArgumentList $childArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
  $nativeHandle=$child.Handle
  Set-Content -LiteralPath (Join-Path $RunRoot 'random_position_child_v4.pid') -Value $child.Id -Encoding ascii
  $child.WaitForExit();$code=$child.ExitCode
  if(Complete){$completed=$true;break}
  if($code -ne -1073741819 -and $code -ne -1073740791){throw 'Non-native/integrity/engineering failure; diagnose without retry'}
  $after=Count-Pairs
  $failure=@{time_utc=(Get-Date).ToUniversalTime().ToString('o');operational_extension='explicit_budget_v2';attempt=$attempt;pid=$child.Id;code=$code;before=$before;after=$after;stdout=$out;stderr=$err}|ConvertTo-Json -Compress
  [System.IO.File]::AppendAllText($failurePath,$failure+[Environment]::NewLine,(New-Object System.Text.UTF8Encoding($false)))
  if($after -le $before){$noProgress++}else{$noProgress=0}
  if($noProgress -ge 2){throw 'Two native failures without forward progress'}
  Start-Sleep -Seconds 30
 }
 if(-not $completed){throw 'Maximum3 cumulative native attempts reached'}
 Save-Phase 'GENERATION_COMPLETE_WAITING_FOR_FRESH_BLINDED_REVIEW'
}catch{if($owns){Save-Phase 'STOPPED_WITH_DIAGNOSTIC'};throw}
finally{if($owns){$mutex.ReleaseMutex()};$mutex.Dispose()}
