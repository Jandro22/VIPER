# build_env.ps1 - regenerate annotated sources and build viper_cuda_env.dll (full ViperEnv on the GPU)
param([string]$Extra = "")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python gen_device_src.py
$nvcc = if ($env:CUDA_PATH) { Join-Path $env:CUDA_PATH "bin\nvcc.exe" } else { (Get-Command nvcc -ErrorAction Stop).Source }
$core = (Resolve-Path "..\..\core\include").Path
cmd /c "call `"$PSScriptRoot\..\..\tools\vcvars.bat`" && `"$nvcc`" -O3 -arch=sm_120 --fmad=false $Extra -std=c++17 -diag-suppress 20040 -shared -Xcompiler `"/MD /O2`" -I gen -I $core viper_cuda_env.cu -o viper_cuda_env.dll > nvcc_env.log 2>&1"
if ($LASTEXITCODE -ne 0) { Get-Content nvcc_env.log | Select-String error | Select -First 10; throw "nvcc build failed" }
Get-Item viper_cuda_env.dll | Select Name, Length, LastWriteTime
