# dev_test.ps1 - the fast development loop (AGENTS.md): compile the CPU core, only what changed, link one C test and run it.
# usage: tools\dev_test.ps1 test_sam [-Limit 60]     (from anywhere; the test runs from the repository root)
param([Parameter(Mandatory = $true)][string]$Test, [int]$Limit = 60, [switch]$Stamp)   # -Stamp: test_dlz_drift --stamp
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$obj = "build\dev"
New-Item -ItemType Directory -Force $obj, "$obj\test" | Out-Null
$clock = [Diagnostics.Stopwatch]::StartNew()
$newestHeader = (Get-ChildItem core\include\*.h | Sort-Object LastWriteTime | Select-Object -Last 1).LastWriteTime
$stale = @(Get-ChildItem core\src\*.c | Where-Object {
        $o = "$obj\$($_.BaseName).obj"
        -not (Test-Path $o) -or (Get-Item $o).LastWriteTime -lt $_.LastWriteTime -or (Get-Item $o).LastWriteTime -lt $newestHeader })
$flags = '/nologo /std:c11 /O2 /fp:precise /arch:AVX2 /W3 /D_CRT_SECURE_NO_WARNINGS /openmp /Icore\include'
$steps = @("call tools\vcvars.bat >nul")
if ($stale.Count) { $steps += "cl $flags /MP /c $(($stale | ForEach-Object { "core\src\$($_.Name)" }) -join ' ') /Fo:$obj\" }
$steps += "cl $flags tests\$Test.c $obj\*.obj /Fo:$obj\test\ /Fe:$obj\$Test.exe"
cmd /c "($($steps -join ' && ')) > $obj\build.log 2>&1"
if ($LASTEXITCODE -ne 0) { Get-Content "$obj\build.log" | Select-String 'error' | Select-Object -First 15 | ForEach-Object Line; throw "build failed" }
"built $($stale.Count) core files and $Test in $([math]::Round($clock.Elapsed.TotalSeconds, 1)) s"
$run = @{ FilePath = "$root\$obj\$Test.exe"; WorkingDirectory = $root; NoNewWindow = $true; PassThru = $true }
if ($Stamp) { $run.ArgumentList = "--stamp" }
$p = Start-Process @run
$null = $p.Handle
if (-not $p.WaitForExit(1000 * $Limit)) { Stop-Process -Id $p.Id -Force; throw "$Test did not finish in $Limit s" }
"$Test exit $($p.ExitCode); total $([math]::Round($clock.Elapsed.TotalSeconds, 1)) s"
exit $p.ExitCode
