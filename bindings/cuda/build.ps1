# build.ps1 - generate annotated sources and build viper_cuda.dll with nvcc (CUDA 12.8, Blackwell sm_120)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python gen_device_src.py
$nvcc = if ($env:CUDA_PATH) { Join-Path $env:CUDA_PATH "bin\nvcc.exe" } else { (Get-Command nvcc -ErrorAction Stop).Source }
$core = Resolve-Path "..\..\core\include"
cmd /c "call `"$PSScriptRoot\..\..\tools\vcvars.bat`" && `"$nvcc`" -O3 -arch=sm_120 --fmad=false -std=c++17 -diag-suppress 20040 -shared -Xcompiler `"/MD /O2`" -I gen -I $core viper_cuda.cu -o viper_cuda.dll"
if ($LASTEXITCODE -ne 0) { throw "nvcc build failed" }
Get-Item viper_cuda.dll | Select Name, Length, LastWriteTime
