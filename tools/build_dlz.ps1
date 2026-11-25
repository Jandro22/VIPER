# build_dlz.ps1 - compile tools/build_dlz_lut.cu and write core/data/dlz_lut.bin.  Run after any change to viper_weapons.c.
param([int]$Samples = 48)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
python bindings\cuda\gen_device_src.py
New-Item -ItemType Directory -Force core\data, build | Out-Null
$nvcc = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"
cmd /c "call `"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && `"$nvcc`" -O3 -arch=sm_120 --fmad=false -std=c++17 -diag-suppress 20040 -Xcompiler `"/MD /O2`" -I bindings\cuda\gen -I core\include -I bindings\cuda tools\build_dlz_lut.cu -o build\build_dlz_lut.exe > build\nvcc_dlz.log 2>&1"
if ($LASTEXITCODE -ne 0) { Get-Content build\nvcc_dlz.log | Select-String error | Select-Object -First 25; throw "nvcc build failed" }
$hash = (git hash-object core/src/viper_weapons.c).Trim()
& .\build\build_dlz_lut.exe core\data\dlz_lut.bin $hash $Samples
if ($LASTEXITCODE -ne 0) { throw "DLZ build failed" }
