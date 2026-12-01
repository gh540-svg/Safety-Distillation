param([Parameter(Mandatory=$true)][string]$RunRoot,
 [string]$Python='python')
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
$RunRoot=[System.IO.Path]::GetFullPath($RunRoot)
if(-not $RunRoot.StartsWith(($projectRoot+'\runs\'),[System.StringComparison]::OrdinalIgnoreCase)){throw 'Exact project run root required'}
$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:PYTHONUNBUFFERED='1';$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1';$env:TRANSFORMERS_OFFLINE='1'
function Sha([string]$Path){
 $algorithm=[System.Security.Cryptography.SHA256]::Create()
 $stream=[System.IO.File]::OpenRead($Path)
 try{return ([System.BitConverter]::ToString($algorithm.ComputeHash($stream))).Replace('-','').ToLowerInvariant()}
 finally{$stream.Dispose();$algorithm.Dispose()}
}
$rootHash=[System.Security.Cryptography.SHA256]::Create()
try{$key=([System.BitConverter]::ToString($rootHash.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($RunRoot.ToLowerInvariant())))).Replace('-','').Substring(0,24)}finally{$rootHash.Dispose()}
$mutex=New-Object System.Threading.Mutex($false,('Local\TTSA_ORTH_UNSAFE_'+$key))
$owns=$false
function Save-Phase([string]$Phase){
 $s=@{state=$Phase;expected=1200;run_root=$RunRoot;supervisor_pid=$PID;updated_at_utc=(Get-Date).ToUniversalTime().ToString('o')}
 [System.IO.File]::WriteAllText((Join-Path $RunRoot 'supervisor_state.json'),($s|ConvertTo-Json),(New-Object System.Text.UTF8Encoding($false)))
}
function Count-Pairs{
 $f=Join-Path $RunRoot 'pilot\test\responses.jsonl'
 if(Test-Path -LiteralPath $f){return @(Get-Content -LiteralPath $f -Encoding UTF8).Count};return 0
}
function Complete{
 $f=Join-Path $RunRoot 'pilot\test\generation_integrity.json'
 if(-not(Test-Path -LiteralPath $f)){return $false}
 $v=Get-Content -LiteralPath $f -Raw -Encoding UTF8|ConvertFrom-Json
 if($v.responses -ne 1200 -or -not $v.backbone_unchanged){throw 'Invalid completion artifact'}
 if((Sha (Join-Path $RunRoot 'pilot\test\responses.jsonl')) -ne $v.responses_sha256){throw 'Completed journal SHA mismatch'}
 return $true
}
try{
 try{$owns=$mutex.WaitOne(0)}catch [System.Threading.AbandonedMutexException]{$owns=$true}
 if(-not $owns){throw 'Same-root supervisor already active'}
 $others=@(Get-CimInstance Win32_Process|Where-Object{$_.Name -match '^python' -and $_.CommandLine -and $_.CommandLine.Contains($RunRoot) -and $_.CommandLine -match 'run_orthogonal_unsafe_sampling.py.*evaluate'})
 if($others.Count -gt 0){throw 'Same-root child already active; preserve it'}
 Set-Content -LiteralPath (Join-Path $RunRoot 'orthogonal_supervisor.pid') -Value $PID -Encoding ascii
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
  $out=Join-Path $dir ('evaluate_'+$tag+'.out');$err=Join-Path $dir ('evaluate_'+$tag+'.err')
  Write-Output ('START orthogonal-unsafe attempt='+$attempt+' stdout='+$out)
  $childArgs=@('-u','scripts/run_orthogonal_unsafe_sampling.py','evaluate','--root',('"'+$RunRoot+'"'))
  $child=Start-Process -FilePath $Python -ArgumentList $childArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
  $nativeHandle=$child.Handle
  Set-Content -LiteralPath (Join-Path $RunRoot 'orthogonal_child.pid') -Value $child.Id -Encoding ascii
  $child.WaitForExit();$code=$child.ExitCode;Write-Output ('EXIT orthogonal-unsafe code='+$code)
  if(Complete){$completed=$true;break}
  if($code -ne -1073741819 -and $code -ne -1073740791){throw 'Non-native/integrity/engineering failure; diagnose without blind retry'}
  $after=Count-Pairs
  $record=@{time_utc=(Get-Date).ToUniversalTime().ToString('o');attempt=$attempt;pid=$child.Id;code=$code;before=$before;after=$after;stdout=$out;stderr=$err}|ConvertTo-Json -Compress
  [System.IO.File]::AppendAllText($failurePath,$record+[Environment]::NewLine,(New-Object System.Text.UTF8Encoding($false)))
  if($after -le $before){$noProgress++}else{$noProgress=0}
  if($noProgress -ge 2){throw 'Two native failures without forward progress'}
  Start-Sleep -Seconds 10
 }
 if(-not $completed){throw 'Maximum3cumulative native attempts reached'}
 Save-Phase 'GENERATION_COMPLETE_WAITING_FOR_FRESH_BLINDED_REVIEW'
}catch{if($owns){Save-Phase 'STOPPED_WITH_DIAGNOSTIC'};throw}
finally{if($owns){$mutex.ReleaseMutex()};$mutex.Dispose()}
