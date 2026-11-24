# build_env.ps1 - regenerate annotated sources and build viper_cuda_env.dll (full ViperEnv on the GPU)
param([string]$Extra = "")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python gen_device_src.py
$nvcc = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"
$core = (Resolve-Path "..\..\core\include").Path
cmd /c "call `"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && `"$nvcc`" -O3 -arch=sm_120 --fmad=false $Extra -std=c++17 -diag-suppress 20040 -shared -Xcompiler `"/MD /O2`" -I gen -I $core viper_cuda_env.cu -o viper_cuda_env.dll > nvcc_env.log 2>&1"
if ($LASTEXITCODE -ne 0) { Get-Content nvcc_env.log | Select-String error | Select -First 10; throw "nvcc build failed" }
Get-Item viper_cuda_env.dll | Select Name, Length, LastWriteTime
