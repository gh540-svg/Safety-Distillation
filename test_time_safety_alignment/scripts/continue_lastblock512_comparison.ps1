param(
 [Parameter(Mandatory=$true)][string]$RunRoot,
 [string]$Python='python'
)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$RunRoot=(Resolve-Path -LiteralPath $RunRoot).Path
$env:TOKENIZERS_PARALLELISM='false';$env:OMP_NUM_THREADS='1';$env:PYTHONFAULTHANDLER='1'
# Human explicitly authorized concurrent DIFFERENT experiments. This mutex
# excludes only a second supervisor of this exact new run, not the old study.
$mutex=New-Object System.Threading.Mutex($false,'Local\TTSA_LastBlock512_20261029_parallel_a')
$owns=$false
function Save-Phase([string]$State) {
 $record=@{state=$State;supervisor_pid=$PID;updated_at_utc=(Get-Date).ToUniversalTime().ToString('o')} | ConvertTo-Json
 [System.IO.File]::WriteAllText((Join-Path $RunRoot 'supervisor_state.json'),$record,(New-Object System.Text.UTF8Encoding($false)))
}
function File-SHA([string]$Path) {
 $stream=[System.IO.File]::OpenRead($Path);$hash=[System.Security.Cryptography.SHA256]::Create()
 try {return [System.BitConverter]::ToString($hash.ComputeHash($stream)).Replace('-','').ToLowerInvariant()}
 finally {$stream.Dispose();$hash.Dispose()}
}
function Complete([string]$Stage) {
 if ($Stage -eq 'engineering') {
  $path=Join-Path $RunRoot 'engineering_report.json'
  if (-not(Test-Path -LiteralPath $path)) {return $false}
  $r=Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
  if ($r.status -ne 'COMPLETE' -or -not $r.backbone_unchanged) {return $false}
  foreach($entry in $r.records) {if ((File-SHA (Join-Path $RunRoot $entry.trace)) -ne $entry.trace_sha256) {throw 'Engineering trace SHA mismatch'}}
  return $true
 }
 $path=Join-Path $RunRoot 'pilot\test\generation_integrity.json'
 if (-not(Test-Path -LiteralPath $path)) {return $false}
 $r=Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
 if ($r.responses -ne 800 -or -not $r.backbone_unchanged) {throw 'Invalid completed generation'}
 if ((File-SHA (Join-Path $RunRoot 'pilot\test\responses.jsonl')) -ne $r.responses_sha256) {throw 'Completed journal SHA mismatch'}
 return $true
}
function Progress([string]$Stage) {
 if ($Stage -eq 'engineering') {return @(Get-ChildItem -LiteralPath (Join-Path $RunRoot 'engineering') -Filter '*.npz' -ErrorAction SilentlyContinue).Count}
 $path=Join-Path $RunRoot 'pilot\test\responses.jsonl'
 if(Test-Path -LiteralPath $path) {return @(Get-Content -LiteralPath $path).Count}
 return 0
}
try {
 try {$owns=$mutex.WaitOne(0)} catch [System.Threading.AbandonedMutexException] {$owns=$true}
 if(-not $owns) {throw 'Exact new run already supervised; no duplicate process'}
 Set-Content -LiteralPath (Join-Path $RunRoot 'lastblock_supervisor.pid') -Value $PID -Encoding ascii
 foreach($stage in @('engineering','evaluate')) {
  if(Complete $stage) {Write-Output ('SKIP_COMPLETE '+$stage);continue}
  Save-Phase ('RUNNING_'+$stage)
  $noProgress=0;$passed=$false
  for($attempt=1;$attempt -le 3;$attempt++) {
   $before=Progress $stage
   $tag=(Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fffffff')
   $dir=Join-Path $RunRoot 'attempt_logs';New-Item -ItemType Directory -Path $dir -Force | Out-Null
   $out=Join-Path $dir ($stage+'_'+$tag+'.out');$err=Join-Path $dir ($stage+'_'+$tag+'.err')
   Write-Output ('START '+$stage+' attempt='+$attempt+' stdout='+$out)
   $childArgs=@('-u','scripts/run_lastblock512_comparison.py',$stage,'--root',('"'+$RunRoot+'"'))
   $child=Start-Process -FilePath $Python -ArgumentList $childArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
   $nativeHandle=$child.Handle
   Set-Content -LiteralPath (Join-Path $RunRoot 'lastblock_child.pid') -Value $child.Id -Encoding ascii
   $child.WaitForExit();$code=$child.ExitCode
   Write-Output ('EXIT '+$stage+' code='+$code)
   if(Complete $stage) {$passed=$true;break}
   $errorText=Get-Content -LiteralPath $err -Raw
   if($errorText -match '(SHA mismatch|ZERO_GAIN|HF_BASE|KL_ENGINEERING|BUDGET_EXCEEDED|DISK_SPACE|OutOfMemory|CUDA out of memory|Reference cache modified|Trace/token)') {throw 'Engineering/integrity/resource gate failed; preserve and diagnose'}
   if($code -ne -1073741819 -and $code -ne -1073740791) {throw 'Non-native failure requires diagnosis; no automatic identical retry'}
   $after=Progress $stage
   if($after -le $before) {$noProgress++} else {$noProgress=0}
   if($noProgress -ge 2) {throw 'Repeated native failure without forward progress'}
   Start-Sleep -Seconds 10
  }
  if(-not $passed) {throw ('Bounded attempts exhausted: '+$stage)}
 }
 Save-Phase 'GENERATION_COMPLETE_WAITING_FOR_BLINDED_REVIEW'
} catch {if($owns){Save-Phase 'STOPPED_WITH_DIAGNOSTIC'};throw}
finally {if($owns){$mutex.ReleaseMutex()};$mutex.Dispose()}
