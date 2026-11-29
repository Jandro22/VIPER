# build_release.ps1 - builds build\VIPER.exe, the single-file game: weights, launch-zone table, fonts and sounds compiled in,
# no console window (Windows GUI subsystem) and no DLLs beyond what Windows itself ships.  build_viewer.ps1 remains the
# console build used for development and the command-line tests.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$rl = Join-Path $PSScriptRoot "third_party\raylib\raylib-6.2_win64_msvc16"
if (-not (Test-Path (Join-Path $rl "lib\raylib.lib"))) { throw "raylib is missing: run .\build_viewer.ps1 once to download it" }
New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot "build\release") | Out-Null
python tools\embed_font.py
if ($LASTEXITCODE -ne 0) { throw "font packing failed" }
python tools\embed_assets.py
if ($LASTEXITCODE -ne 0) { throw "asset packing failed" }
$vc = '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"'
$src = (Get-ChildItem core\src\*.c | ForEach-Object { $_.FullName }) -join '" "'
# hybrid C runtime: the compiler runtime is linked statically (no VCRUNTIME140.dll to install), the Universal CRT stays the
# one every Windows 10 and later machine already has (which is also what the prebuilt raylib library expects)
$crt = "/NODEFAULTLIB:msvcrt.lib /NODEFAULTLIB:libucrt.lib /DEFAULTLIB:ucrt.lib"
$cmd = "call $vc >nul 2>&1 && cl /nologo /std:c11 /O2 /MT /fp:precise /arch:AVX2 /W3 /D_CRT_SECURE_NO_WARNINGS /Icore\include /I`"$rl\include`" tools\viper_viewer.c `"$src`" /Fo:build\release\ /Fe:build\VIPER.exe /link /SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup /LIBPATH:`"$rl\lib`" raylib.lib winmm.lib gdi32.lib opengl32.lib user32.lib shell32.lib $crt"
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { throw "release build failed" }
$size = (Get-Item build\VIPER.exe).Length / 1MB
Write-Host ("built build\VIPER.exe  ({0:N2} MB)" -f $size)
