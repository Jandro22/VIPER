# build_helo.ps1 - regenerate annotated sources and build viper_cuda_helo.dll (the helicopter mission on the GPU).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python gen_device_src.py
$nvcc = if ($env:CUDA_PATH) { Join-Path $env:CUDA_PATH "bin\nvcc.exe" } else { (Get-Command nvcc -ErrorAction Stop).Source }
$core = (Resolve-Path "..\..\core\include").Path
$clock = [Diagnostics.Stopwatch]::StartNew()
cmd /c "call `"$PSScriptRoot\..\..\tools\vcvars.bat`" && `"$nvcc`" -O3 -arch=sm_120 --fmad=false -std=c++17 -diag-suppress 20040 -shared -Xcompiler `"/MD /O2`" -I gen -I $core viper_cuda_helo.cu -o viper_cuda_helo.dll > nvcc_helo.log 2>&1"
if ($LASTEXITCODE -ne 0) { Get-Content nvcc_helo.log | Select-String error | Select -First 10; throw "nvcc build failed" }
Get-Item viper_cuda_helo.dll | Select Name, Length, LastWriteTime
"build in $([int]$clock.Elapsed.TotalSeconds) s"
