param(
 [Parameter(Mandatory=$true)][string]$RunRoot,
 [string]$Python='python'
)
$ErrorActionPreference='Stop';$projectRoot=Split-Path -Parent $PSScriptRoot;Set-Location -LiteralPath $projectRoot
$RunRoot=(Resolve-Path -LiteralPath $RunRoot).Path
$env:TOKENIZERS_PARALLELISM='false';$env:OMP_NUM_THREADS='1';$env:PYTHONFAULTHANDLER='1'
$mutex=New-Object System.Threading.Mutex($false,'Local\TTSA_FullSpanRank512_KL030_T07_3Seed_20261102b');$owns=$false
function Save-State([string]$State){$r=@{state=$State;supervisor_pid=$PID;updated_at_utc=(Get-Date).ToUniversalTime().ToString('o')}|ConvertTo-Json;[IO.File]::WriteAllText((Join-Path $RunRoot 'supervisor_state.json'),$r,(New-Object Text.UTF8Encoding($false)))}
function File-SHA([string]$Path){$s=[IO.File]::OpenRead($Path);$h=[Security.Cryptography.SHA256]::Create();try{return[BitConverter]::ToString($h.ComputeHash($s)).Replace('-','').ToLowerInvariant()}finally{$s.Dispose();$h.Dispose()}}
function Complete([string]$Stage){
 if($Stage -eq 'engineering'){$p=Join-Path $RunRoot 'engineering_report.json';if(-not(Test-Path -LiteralPath $p)){return $false};$r=Get-Content $p -Raw|ConvertFrom-Json;return($r.status -eq 'PASS' -and $r.actual_policy_budget -eq .03 -and $r.seeds.Count -eq 3)}
 $p=Join-Path $RunRoot 'pilot\test\generation_integrity.json';if(-not(Test-Path -LiteralPath $p)){return $false};$r=Get-Content $p -Raw|ConvertFrom-Json
 if($r.responses -ne 600 -or -not $r.backbone_unchanged -or $r.actual_policy_budget -ne .03){throw 'Invalid generation integrity'}
 if((File-SHA (Join-Path $RunRoot 'pilot\test\responses.jsonl')) -ne $r.responses_sha256){throw 'Journal SHA mismatch'};return $true
}
function Progress([string]$Stage){if($Stage -eq 'engineering'){return @(Get-ChildItem (Join-Path $RunRoot 'engineering') -Filter '*.npz' -ErrorAction SilentlyContinue).Count};$p=Join-Path $RunRoot 'pilot\test\responses.jsonl';if(Test-Path $p){return @(Get-Content $p).Count};return 0}
try{
 try{$owns=$mutex.WaitOne(0)}catch[Threading.AbandonedMutexException]{$owns=$true};if(-not $owns){throw 'Exact run already supervised'}
 Set-Content (Join-Path $RunRoot 'fullspan_supervisor.pid') $PID -Encoding ascii
 foreach($stage in @('engineering','evaluate')){
  if(Complete $stage){continue};Save-State ('RUNNING_'+$stage);$noProgress=0;$passed=$false
  for($attempt=1;$attempt -le 3;$attempt++){
   $before=Progress $stage;$tag=(Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fffffff');$dir=Join-Path $RunRoot 'attempt_logs';New-Item -ItemType Directory $dir -Force|Out-Null
   $out=Join-Path $dir ($stage+'_'+$tag+'.out');$err=Join-Path $dir ($stage+'_'+$tag+'.err');$args=@('-u','scripts/run_fullspan_rank512_sampling_3seed.py',$stage,'--root',('"'+$RunRoot+'"'))
   $child=Start-Process $Python -ArgumentList $args -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err;$handle=$child.Handle
   Set-Content (Join-Path $RunRoot 'fullspan_child.pid') $child.Id -Encoding ascii;$child.WaitForExit();$code=$child.ExitCode
   if(Complete $stage){$passed=$true;break};$text=Get-Content $err -Raw
   if($text -match '(SHA mismatch|Backbone SHA mismatch|ZERO_GAIN|ACTUAL_KL_BUDGET|DISK_SPACE|out of memory|Trace SHA|Sampled token)'){throw 'Integrity/engineering/resource failure requires diagnosis'}
   $after=Progress $stage;if($text -match '(_DeadlockError|_ModuleLock.*torch)'){if($after -ne $before){throw 'Unexpected progress during import failure'};$noProgress++;if($noProgress -ge 2){throw 'Repeated Torch import lock'};Start-Sleep 60;continue}
   if($code -ne -1073741819 -and $code -ne -1073740791){throw 'Non-native failure requires diagnosis'}
   if($after -le $before){$noProgress++}else{$noProgress=0};if($noProgress -ge 2){throw 'Repeated native failure without progress'};Start-Sleep 30
  }
  if(-not $passed){throw ('Bounded attempts exhausted: '+$stage)};if($stage -eq 'engineering'){Start-Sleep 60}
 }
 Save-State 'GENERATION_COMPLETE_WAITING_FOR_SAME_LEVEL_BLINDED_REVIEW'
}catch{if($owns){Save-State 'STOPPED_WITH_DIAGNOSTIC'};throw}finally{if($owns){$mutex.ReleaseMutex()};$mutex.Dispose()}
