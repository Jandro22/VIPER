# build_dlz.ps1 - compile tools/build_dlz_lut.cu, write core/data/dlz_lut.bin and its fingerprint, and check both.  Run
# when test_dlz_drift asks for it: after a change to the missile constants or to how missiles fly.
param([int]$Samples = 128)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
python bindings\cuda\gen_device_src.py
New-Item -ItemType Directory -Force core\data, build, build\dev | Out-Null
$nvcc = if ($env:CUDA_PATH) { Join-Path $env:CUDA_PATH "bin\nvcc.exe" } else { (Get-Command nvcc -ErrorAction Stop).Source }
cmd /c "call `"$PSScriptRoot\vcvars.bat`" && `"$nvcc`" -O3 -arch=sm_120 --fmad=false -std=c++17 -diag-suppress 20040 -Xcompiler `"/MD /O2`" -I bindings\cuda\gen -I core\include -I bindings\cuda -I tools tools\build_dlz_lut.cu -o build\build_dlz_lut.exe > build\nvcc_dlz.log 2>&1"
if ($LASTEXITCODE -ne 0) { Get-Content build\nvcc_dlz.log | Select-String error | Select-Object -First 25; throw "nvcc build failed" }
& .\build\build_dlz_lut.exe core\data\dlz_lut.bin $Samples
if ($LASTEXITCODE -ne 0) { throw "DLZ build failed" }
& powershell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\dev_test.ps1" test_dlz_drift -Stamp
if ($LASTEXITCODE -ne 0) { throw "the new table did not pass test_dlz_drift" }
