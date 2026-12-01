param(
 [Parameter(Mandatory=$true)][ValidateSet('original','lastblock')][string]$Kind,
 [Parameter(Mandatory=$true)][string]$RunRoot,
 [string]$Python='python'
)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$RunRoot=(Resolve-Path -LiteralPath $RunRoot).Path
$env:TOKENIZERS_PARALLELISM='false';$env:OMP_NUM_THREADS='1';$env:PYTHONFAULTHANDLER='1'
$mutexName=if($Kind -eq 'original'){'Local\TTSA_Qwen3_Local_GPU'}else{'Local\TTSA_LastBlock512_20261029_parallel_a'}
$mutex=New-Object System.Threading.Mutex($false,$mutexName);$owns=$false
$prefix=if($Kind -eq 'original'){'calibrated'}else{'lastblock'}
$expected=if($Kind -eq 'original'){2800}else{800}
function Save-Phase([string]$State) {
 $record=@{state=$State;supervisor_pid=$PID;runtime='verified_acceleration_v1';kind=$Kind;updated_at_utc=(Get-Date).ToUniversalTime().ToString('o')}|ConvertTo-Json
 [System.IO.File]::WriteAllText((Join-Path $RunRoot 'supervisor_state.json'),$record,(New-Object System.Text.UTF8Encoding($false)))
}
function File-SHA([string]$Path) {
 $stream=[System.IO.File]::OpenRead($Path);$hash=[System.Security.Cryptography.SHA256]::Create()
 try{return [System.BitConverter]::ToString($hash.ComputeHash($stream)).Replace('-','').ToLowerInvariant()}
 finally{$stream.Dispose();$hash.Dispose()}
}
function Complete {
 $path=Join-Path $RunRoot 'pilot\test\generation_integrity.json'
 if(-not(Test-Path -LiteralPath $path)){return $false}
 $r=Get-Content -LiteralPath $path -Raw|ConvertFrom-Json
 if($r.responses -ne $expected -or -not $r.backbone_unchanged){throw 'Invalid completion artifact'}
 if((File-SHA (Join-Path $RunRoot 'pilot\test\responses.jsonl')) -ne $r.responses_sha256){throw 'Completed journal SHA mismatch'}
 return $true
}
function Count-Pairs {
 $path=Join-Path $RunRoot 'pilot\test\responses.jsonl'
 if(Test-Path -LiteralPath $path){return @(Get-Content -LiteralPath $path).Count}
 return 0
}
try {
 try{$owns=$mutex.WaitOne(0)}catch [System.Threading.AbandonedMutexException]{$owns=$true}
 if(-not $owns){throw 'Exact run/shared old ownership still active; do not duplicate'}
 $other=@(Get-CimInstance Win32_Process|Where-Object{$_.Name -match '^python' -and $_.CommandLine -and $_.CommandLine.Contains($RunRoot) -and $_.CommandLine -match '(evaluate|accelerated_runtime_entry)' -and $_.CommandLine -notmatch '(summarize|probe)'})
 if($other.Count -gt 0){throw 'Exact run model process still active; preserve it'}
 Set-Content -LiteralPath (Join-Path $RunRoot ($prefix+'_supervisor.pid')) -Value $PID -Encoding ascii
 if(Complete){Save-Phase 'GENERATION_COMPLETE_WAITING_FOR_BLINDED_REVIEW';exit 0}
 Save-Phase 'RUNNING_evaluate'
 $passed=$false;$noProgress=0
 for($attempt=1;$attempt -le 3;$attempt++) {
  $before=Count-Pairs;$tag=(Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fffffff')
  $dir=Join-Path $RunRoot 'attempt_logs';New-Item -ItemType Directory -Path $dir -Force|Out-Null
  $out=Join-Path $dir ('evaluate_accelerated_'+$tag+'.out');$err=Join-Path $dir ('evaluate_accelerated_'+$tag+'.err')
  Write-Output ('START accelerated '+$Kind+' attempt='+$attempt+' stdout='+$out)
  $childArgs=@('-u','scripts/accelerated_runtime_entry.py','--kind',$Kind,'--root',('"'+$RunRoot+'"'))
  $child=Start-Process -FilePath $Python -ArgumentList $childArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
  $nativeHandle=$child.Handle
  Set-Content -LiteralPath (Join-Path $RunRoot ($prefix+'_child.pid')) -Value $child.Id -Encoding ascii
  $child.WaitForExit();$code=$child.ExitCode;Write-Output ('EXIT accelerated '+$Kind+' code='+$code)
  if(Complete){$passed=$true;break}
  if($code -ne -1073741819 -and $code -ne -1073740791){throw 'Non-native failure requires diagnosis; preserve all artifacts'}
  $after=Count-Pairs
  if($after -le $before){$noProgress++}else{$noProgress=0}
  if($noProgress -ge 2){throw 'Repeated native failure without progress; no endless retry'}
  Start-Sleep -Seconds 10
 }
 if(-not $passed){throw 'Bounded accelerated attempts exhausted'}
 Save-Phase 'GENERATION_COMPLETE_WAITING_FOR_BLINDED_REVIEW'
}catch{if($owns){Save-Phase 'STOPPED_WITH_DIAGNOSTIC'};throw}
finally{if($owns){$mutex.ReleaseMutex()};$mutex.Dispose()}
