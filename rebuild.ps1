# rebuild.ps1 - fail-fast rebuild of the C tests and the Python extension, proves the fresh binary loaded.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
cmd /c ".\build.bat"
if ($LASTEXITCODE -ne 0) { throw "C build failed" }
foreach ($t in "test_weapons", "test_l0_golden", "test_fcc", "test_scenarios") {
    & (Join-Path $PSScriptRoot "build\$t.exe")
    if ($LASTEXITCODE -ne 0) { throw "$t failed" }
}
$ext = Join-Path $PSScriptRoot "bindings\puffer"
Get-ChildItem $ext -Filter "viper_binding*.pyd" | Remove-Item -Force
Remove-Item -Recurse -Force (Join-Path $ext "build") -ErrorAction SilentlyContinue
Set-Location $ext
cmd /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 && python setup.py build_ext --inplace --force'
if ($LASTEXITCODE -ne 0) { throw "extension build failed" }
if (-not (Get-ChildItem $ext -Filter "viper_binding*.pyd")) { throw "no .pyd produced" }
python -c "import sys; sys.path.insert(0,'.'); import viper_binding as v; print('FRESH BUILD OK  build_id =', v.build_id(), ' OBS_DIM =', v.OBS_DIM)"
if ($LASTEXITCODE -ne 0) { throw "extension does not import" }
python (Join-Path $PSScriptRoot "tests\test_iface_pin.py")
if ($LASTEXITCODE -ne 0) { throw "interface pins drifted (viper_iface.h / iface.py / prereg.yaml)" }
Set-Location $PSScriptRoot
