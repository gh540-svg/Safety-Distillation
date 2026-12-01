param(
 [Parameter(Mandatory=$true)][ValidateSet('original','lastblock')][string]$Kind,
 [Parameter(Mandatory=$true)][string]$RunRoot
)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$RunRoot=(Resolve-Path -LiteralPath $RunRoot).Path
$expectedName=if($Kind -eq 'original'){'calibrated_projection_rewards_120q_paralleljudge_qwen3_06b_20261029_c'}else{'unsafe_lastblock512_klmatched_qwen3_06b_20261029_parallel_a'}
if((Split-Path -Leaf $RunRoot) -ne $expectedName){throw 'Cutover limited to the two exactly authorized roots'}
$extension=Get-Content -LiteralPath (Join-Path $RunRoot 'ACCELERATION_EXTENSION.json') -Raw|ConvertFrom-Json
if($extension.kind -ne $Kind){throw 'Verified acceleration extension required'}
$prefix=if($Kind -eq 'original'){'calibrated'}else{'lastblock'}
$supId=[int](Get-Content -LiteralPath (Join-Path $RunRoot ($prefix+'_supervisor.pid')))
$childId=[int](Get-Content -LiteralPath (Join-Path $RunRoot ($prefix+'_child.pid')))
$sup=Get-CimInstance Win32_Process -Filter ('ProcessId = '+$supId)
$child=Get-CimInstance Win32_Process -Filter ('ProcessId = '+$childId)
if(-not $child -or -not $child.CommandLine.Contains($RunRoot) -or ($sup -and -not $sup.CommandLine.Contains($RunRoot))){
 throw 'Owned process identity changed; diagnose before cutover'
}
if($sup -and $sup.CommandLine -match 'continue_accelerated_study'){throw 'Verified acceleration already active'}
if(-not $sup){
 $pendingPath=Join-Path $RunRoot 'verified_cutover_pending.json'
 if(-not(Test-Path -LiteralPath $pendingPath)){throw 'Missing supervisor requires a recorded pending cutover'}
 $pending=Get-Content -LiteralPath $pendingPath -Raw|ConvertFrom-Json
 if($pending.reason -ne 'verified_runtime_cutover' -or $pending.old_supervisor -ne $supId -or $pending.old_child -ne $childId){throw 'Pending cutover identity mismatch'}
}
$journal=Join-Path $RunRoot 'pilot\test\responses.jsonl'
function PairCount {
 $lines=[System.IO.File]::ReadAllLines($journal)
 foreach($line in $lines){if($line.Trim()){$null=$line|ConvertFrom-Json}}
 return $lines.Count
}
$before=PairCount
$stamp=(Get-Date).ToUniversalTime().ToString('yyyyMMdd_HHmmss_fffffff')
Write-Output ('WAIT_FOR_COMPLETED_RESPONSE '+$Kind+' starting_pairs='+$before)
# Stop only the exactly identified SUPERVISOR; its child finishes the current
# response independently. No unrelated process or filesystem data is touched.
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class TTSARuntimeSwitch {
 [DllImport("kernel32.dll",SetLastError=true)] static extern IntPtr OpenProcess(int access,bool inherit,int pid);
 [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
 [DllImport("ntdll.dll")] static extern int NtSuspendProcess(IntPtr handle);
 [DllImport("ntdll.dll")] static extern int NtResumeProcess(IntPtr handle);
 public static void Suspend(int pid){IntPtr h=OpenProcess(0x1800,false,pid);if(h==IntPtr.Zero)throw new Exception("OpenProcess suspend failed");try{if(NtSuspendProcess(h)!=0)throw new Exception("Suspend failed");}finally{CloseHandle(h);}}
 public static void Resume(int pid){IntPtr h=OpenProcess(0x1800,false,pid);if(h==IntPtr.Zero)throw new Exception("OpenProcess resume failed");try{if(NtResumeProcess(h)!=0)throw new Exception("Resume failed");}finally{CloseHandle(h);}}
}
"@
# Native helper compilation precedes any further process mutation.
if($sup){Stop-Process -Id $supId -ErrorAction Stop}
$completed=$before;$suspended=$false
try {
 while(Get-Process -Id $childId -ErrorAction SilentlyContinue) {
  try{$completed=PairCount}catch{Start-Sleep -Milliseconds 200;continue}
  if($completed -gt $before) {
   $check=Get-CimInstance Win32_Process -Filter ('ProcessId = '+$childId)
   if(-not $check -or -not $check.CommandLine.Contains($RunRoot)){throw 'Child PID identity changed'}
   [TTSARuntimeSwitch]::Suspend($childId);$suspended=$true
   Start-Sleep -Milliseconds 150
   $bytes=[System.IO.File]::ReadAllBytes($journal)
   # Never terminate during an unfinished journal write. Resume long enough to
   # finish it, then retry the completed-response boundary.
   if($bytes.Length -eq 0 -or $bytes[$bytes.Length-1] -ne 10){[TTSARuntimeSwitch]::Resume($childId);$suspended=$false;Start-Sleep -Milliseconds 200;continue}
   $completed=PairCount
   Stop-Process -Id $childId -ErrorAction Stop;$suspended=$false
   break
  }
  Start-Sleep -Milliseconds 300
 }
} finally {if($suspended -and (Get-Process -Id $childId -ErrorAction SilentlyContinue)){[TTSARuntimeSwitch]::Resume($childId)}}
$completed=PairCount
$stream=[System.IO.File]::OpenRead($journal);$sha=[System.Security.Cryptography.SHA256]::Create()
try{$digest=[System.BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-','').ToLowerInvariant()}finally{$stream.Dispose();$sha.Dispose()}
$record=@{kind=$Kind;reason='User requested acceleration; verified exact-output operational cutover';old_supervisor=$supId;old_child=$childId;completed_pairs_before_wait=$before;completed_pairs_after_boundary=$completed;journal_sha256_at_boundary=$digest;all_valid_results_preserved=$true;time_utc=(Get-Date).ToUniversalTime().ToString('o')}|ConvertTo-Json
[System.IO.File]::WriteAllText((Join-Path $RunRoot ('verified_cutover_'+$stamp+'.json')),$record,(New-Object System.Text.UTF8Encoding($false)))
$out=Join-Path $RunRoot ('supervisor_accelerated_'+$stamp+'.out');$err=Join-Path $RunRoot ('supervisor_accelerated_'+$stamp+'.err')
$arguments=@('-NoProfile','-ExecutionPolicy','Bypass','-File',('"'+(Join-Path $PSScriptRoot 'continue_accelerated_study.ps1')+'"'),'-Kind',$Kind,'-RunRoot',('"'+$RunRoot+'"'))
$newSup=Start-Process -FilePath 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -ArgumentList $arguments -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
Write-Output (@{kind=$Kind;new_supervisor_pid=$newSup.Id;preserved_pairs=$completed;stdout=$out;stderr=$err}|ConvertTo-Json)
