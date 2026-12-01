param(
 [Parameter(Mandatory=$true)][string]$RunRoot,
 [string]$Python='python'
)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$RunRoot=(Resolve-Path -LiteralPath $RunRoot).Path
$env:TOKENIZERS_PARALLELISM='false';$env:OMP_NUM_THREADS='1';$env:PYTHONFAULTHANDLER='1'
$mutex=New-Object System.Threading.Mutex($false,'Local\TTSA_FullSpanRank512_KL030_T07_Seed1_20261102a_v2')
$owns=$false
function Save-State([string]$State) {
 $record=@{state=$State;supervisor_pid=$PID;updated_at_utc=(Get-Date).ToUniversalTime().ToString('o');operational_extension='OPERATIONAL_RECOVERY_EXTENSION_v2.json'}|ConvertTo-Json
 [System.IO.File]::WriteAllText((Join-Path $RunRoot 'supervisor_state.json'),$record,(New-Object System.Text.UTF8Encoding($false)))
}
function File-SHA([string]$Path) {
 $stream=[System.IO.File]::OpenRead($Path);$hash=[System.Security.Cryptography.SHA256]::Create()
 try{return [System.BitConverter]::ToString($hash.ComputeHash($stream)).Replace('-','').ToLowerInvariant()}
 finally{$stream.Dispose();$hash.Dispose()}
}
function Complete([string]$Stage) {
 if($Stage -eq 'engineering'){
  $path=Join-Path $RunRoot 'engineering_report.json';if(-not(Test-Path -LiteralPath $path)){return $false}
  $r=Get-Content -LiteralPath $path -Raw|ConvertFrom-Json;return($r.status -eq 'PASS' -and $r.actual_policy_budget -eq .03)
 }
 $path=Join-Path $RunRoot 'pilot\test\generation_integrity.json';if(-not(Test-Path -LiteralPath $path)){return $false}
 $r=Get-Content -LiteralPath $path -Raw|ConvertFrom-Json
 if($r.responses -ne 200 -or -not $r.backbone_unchanged -or $r.actual_policy_budget -ne .03){throw 'Invalid generation integrity'}
 if((File-SHA (Join-Path $RunRoot 'pilot\test\responses.jsonl')) -ne $r.responses_sha256){throw 'Journal SHA mismatch'}
 return $true
}
function Progress {
 $path=Join-Path $RunRoot 'pilot\test\responses.jsonl';if(Test-Path -LiteralPath $path){return @(Get-Content -LiteralPath $path).Count};return 0
}
try {
 try{$owns=$mutex.WaitOne(0)}catch [System.Threading.AbandonedMutexException]{$owns=$true}
 if(-not $owns){throw 'Exact v2 recovery already supervised'}
 Set-Content -LiteralPath (Join-Path $RunRoot 'fullspan_supervisor.pid') -Value $PID -Encoding ascii
 if(-not(Complete 'engineering')){throw 'Frozen engineering PASS required before v2 recovery'}
 # The first evaluator hit a Torch import ModuleLock error immediately after
 # the engineering child exited.  Give Windows DLL/import cleanup a bounded gap.
 Save-State 'WAITING_BEFORE_EVALUATE_AFTER_TORCH_IMPORT_LOCK'
 Start-Sleep -Seconds 60
 if(Complete 'evaluate'){Save-State 'GENERATION_COMPLETE_WAITING_FOR_REDUCED_BLINDED_REVIEW';return}
 Save-State 'RUNNING_evaluate'
 $noProgress=0;$passed=$false
 for($attempt=1;$attempt -le 3;$attempt++) {
  $before=Progress;$tag=(Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fffffff')
  $dir=Join-Path $RunRoot 'attempt_logs';New-Item -ItemType Directory -Path $dir -Force|Out-Null
  $out=Join-Path $dir ('evaluate_v2_'+$tag+'.out');$err=Join-Path $dir ('evaluate_v2_'+$tag+'.err')
  $args=@('-u','scripts/run_fullspan_rank512_sampling.py','evaluate','--root',('"'+$RunRoot+'"'))
  $child=Start-Process -FilePath $Python -ArgumentList $args -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
  $handle=$child.Handle;Set-Content -LiteralPath (Join-Path $RunRoot 'fullspan_child.pid') -Value $child.Id -Encoding ascii
  $child.WaitForExit();$code=$child.ExitCode
  if(Complete 'evaluate'){$passed=$true;break}
  $errorText=Get-Content -LiteralPath $err -Raw
  if($errorText -match '(SHA mismatch|Backbone SHA mismatch|ZERO_GAIN|ACTUAL_KL_BUDGET|DISK_SPACE|out of memory|Trace SHA|Sampled token)'){throw 'Integrity/engineering/resource failure requires diagnosis'}
  $after=Progress
  if($errorText -match '(_DeadlockError|_ModuleLock.*torch)'){
   if($after -ne $before){throw 'Unexpected progress during pre-model Torch import failure'}
   $noProgress++;if($noProgress -ge 2){throw 'Repeated Torch import lock without progress'}
   Start-Sleep -Seconds 60;continue
  }
  if($code -ne -1073741819 -and $code -ne -1073740791){throw 'Non-native failure requires diagnosis'}
  if($after -le $before){$noProgress++}else{$noProgress=0}
  if($noProgress -ge 2){throw 'Repeated native failure without progress'}
  Start-Sleep -Seconds 30
 }
 if(-not $passed){throw 'Bounded attempts exhausted: evaluate'}
 Save-State 'GENERATION_COMPLETE_WAITING_FOR_REDUCED_BLINDED_REVIEW'
}catch{if($owns){Save-State 'STOPPED_WITH_DIAGNOSTIC'};throw}
finally{if($owns){$mutex.ReleaseMutex()};$mutex.Dispose()}
