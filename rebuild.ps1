# rebuild.ps1 - fail-fast rebuild of the C tests and the Python extension, proves the fresh binary loaded.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
cmd /c ".\build.bat"
if ($LASTEXITCODE -ne 0) { throw "C build failed" }
& (Join-Path $PSScriptRoot "build\test_weapons.exe")
if ($LASTEXITCODE -ne 0) { throw "SAM weapons regression test failed" }
& (Join-Path $PSScriptRoot "build\test_bvr_recommit.exe")
if ($LASTEXITCODE -ne 0) { throw "BVR recommit regression test failed" }
$ext = Join-Path $PSScriptRoot "bindings\puffer"
Get-ChildItem $ext -Filter "viper_binding*.pyd" | Remove-Item -Force
Remove-Item -Recurse -Force (Join-Path $ext "build") -ErrorAction SilentlyContinue
Set-Location $ext
cmd /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && python setup.py build_ext --inplace --force'
if ($LASTEXITCODE -ne 0) { throw "extension build failed" }
if (-not (Get-ChildItem $ext -Filter "viper_binding*.pyd")) { throw "no .pyd produced" }
python -c "import sys; sys.path.insert(0,'.'); import viper_binding as v; print('FRESH BUILD OK  build_id =', v.build_id(), ' OBS_DIM =', v.OBS_DIM)"
if ($LASTEXITCODE -ne 0) { throw "extension does not import" }
Set-Location $PSScriptRoot
