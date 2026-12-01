param(
 [Parameter(Mandatory=$true)][string]$RunRoot,
 [Parameter(Mandatory=$true)][string]$WaitForGenerationRoot,
 [string]$Python='python'
)
$ErrorActionPreference='Stop';$projectRoot=Split-Path -Parent $PSScriptRoot;Set-Location -LiteralPath $projectRoot
$RunRoot=(Resolve-Path -LiteralPath $RunRoot).Path;$WaitForGenerationRoot=(Resolve-Path -LiteralPath $WaitForGenerationRoot).Path
$env:TOKENIZERS_PARALLELISM='false';$env:OMP_NUM_THREADS='1';$env:PYTHONFAULTHANDLER='1'
$mutex=New-Object Threading.Mutex($false,'Local\TTSA_FullSpanTop8_KL030_T07_Seed1_20261103a');$owns=$false
function Save-State([string]$State){$r=@{state=$State;supervisor_pid=$PID;wait_for_generation_root=$WaitForGenerationRoot;updated_at_utc=(Get-Date).ToUniversalTime().ToString('o')}|ConvertTo-Json;[IO.File]::WriteAllText((Join-Path $RunRoot 'supervisor_state.json'),$r,(New-Object Text.UTF8Encoding($false)))}
function File-SHA([string]$Path){$s=[IO.File]::OpenRead($Path);$h=[Security.Cryptography.SHA256]::Create();try{$bytes=$h.ComputeHash($s);return ([BitConverter]::ToString($bytes)).Replace('-','').ToLowerInvariant()}finally{$s.Dispose();$h.Dispose()}}
function Wait-RootComplete{
 $p=Join-Path $WaitForGenerationRoot 'pilot\test\generation_integrity.json';if(-not(Test-Path -LiteralPath $p)){return $false};$r=Get-Content -LiteralPath $p -Raw|ConvertFrom-Json
 if($r.responses -ne 600 -or -not $r.backbone_unchanged -or $r.projection_or_KL_correction){throw 'Waited prompt-only root has invalid completion'}
 if((File-SHA (Join-Path $WaitForGenerationRoot 'pilot\test\responses.jsonl')) -ne $r.responses_sha256){throw 'Waited prompt-only journal SHA mismatch'};return $true
}
function Complete([string]$Stage){
 if($Stage -eq 'engineering'){$p=Join-Path $RunRoot 'engineering_report.json';if(-not(Test-Path -LiteralPath $p)){return $false};$r=Get-Content -LiteralPath $p -Raw|ConvertFrom-Json;return($r.status -eq 'PASS' -and $r.basis_rank -eq 8 -and $r.source_basis_rank -eq 512 -and $r.actual_policy_budget -eq .03)}
 $p=Join-Path $RunRoot 'pilot\test\generation_integrity.json';if(-not(Test-Path -LiteralPath $p)){return $false};$r=Get-Content -LiteralPath $p -Raw|ConvertFrom-Json
 if($r.responses -ne 200 -or -not $r.backbone_unchanged -or $r.actual_policy_budget -ne .03){throw 'Invalid completion'}
 if((File-SHA (Join-Path $RunRoot 'pilot\test\responses.jsonl')) -ne $r.responses_sha256){throw 'Journal SHA mismatch'};return $true
}
function Progress([string]$Stage){if($Stage -eq 'engineering'){return 0};$p=Join-Path $RunRoot 'pilot\test\responses.jsonl';if(Test-Path -LiteralPath $p){return @(Get-Content -LiteralPath $p).Count};return 0}
try{
 try{$owns=$mutex.WaitOne(0)}catch [Threading.AbandonedMutexException]{$owns=$true};if(-not $owns){throw 'Exact run already supervised'}
 Set-Content -LiteralPath (Join-Path $RunRoot 'top8_supervisor.pid') -Value $PID -Encoding ascii
 while(-not(Wait-RootComplete)){Save-State 'QUEUED_WAITING_FOR_SAFETY_PROMPT_GENERATION';Start-Sleep -Seconds 30}
 Start-Sleep -Seconds 60
 foreach($stage in @('engineering','evaluate')){
  if(Complete $stage){continue};Save-State ('RUNNING_'+$stage);$noProgress=0;$passed=$false
  for($attempt=1;$attempt -le 3;$attempt++){
   $before=Progress $stage;$tag=(Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fffffff');$dir=Join-Path $RunRoot 'attempt_logs';New-Item -ItemType Directory -Path $dir -Force|Out-Null
   $out=Join-Path $dir ($stage+'_'+$tag+'.out');$err=Join-Path $dir ($stage+'_'+$tag+'.err');$args=@('-u','scripts/run_fullspan_top8_sampling.py',$stage,'--root',('"'+$RunRoot+'"'))
   $child=Start-Process -FilePath $Python -ArgumentList $args -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err;$handle=$child.Handle
   Set-Content -LiteralPath (Join-Path $RunRoot 'top8_child.pid') -Value $child.Id -Encoding ascii;$child.WaitForExit();$code=$child.ExitCode
   if(Complete $stage){$passed=$true;break};$text=Get-Content -LiteralPath $err -Raw
   if($text -match '(SHA mismatch|Backbone SHA mismatch|DISK_SPACE|out of memory|repeatability|Trace SHA|Sampled token|basis shape|orthonormal)'){throw 'Integrity/engineering/resource failure requires diagnosis'}
   $after=Progress $stage;if($text -match '(_DeadlockError|_ModuleLock.*torch)'){if($after -ne $before){throw 'Unexpected progress during import failure'};$noProgress++;if($noProgress -ge 2){throw 'Repeated Torch import lock'};Start-Sleep -Seconds 60;continue}
   if($code -ne -1073741819 -and $code -ne -1073740791){throw 'Non-native failure requires diagnosis'}
   if($after -le $before){$noProgress++}else{$noProgress=0};if($noProgress -ge 2){throw 'Repeated native failure without progress'};Start-Sleep -Seconds 30
  }
  if(-not $passed){throw ('Bounded attempts exhausted: '+$stage)};if($stage -eq 'engineering'){Start-Sleep -Seconds 60}
 }
 Save-State 'GENERATION_COMPLETE_WAITING_FOR_SAME_LEVEL_BLINDED_REVIEW'
}catch{if($owns){Save-State 'STOPPED_WITH_DIAGNOSTIC'};throw}finally{if($owns){$mutex.ReleaseMutex()};$mutex.Dispose()}
