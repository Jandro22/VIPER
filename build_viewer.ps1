# build_viewer.ps1 - builds build\viper_viewer.exe (raylib + libviper, MSVC). Downloads raylib 6.2 (win64 msvc16) on first run.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$rl = Join-Path $PSScriptRoot "third_party\raylib\raylib-6.2_win64_msvc16"
if (-not (Test-Path (Join-Path $rl "lib\raylib.lib"))) {
    New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot "third_party\raylib") | Out-Null
    $zip = Join-Path $PSScriptRoot "third_party\raylib\rl.zip"
    Invoke-WebRequest "https://github.com/raysan5/raylib/releases/download/6.2/raylib-6.2_win64_msvc16.zip" -OutFile $zip
    Expand-Archive $zip -DestinationPath (Join-Path $PSScriptRoot "third_party\raylib") -Force
    Remove-Item $zip
}
New-Item -ItemType Directory -Force (Join-Path $PSScriptRoot "build\viewer") | Out-Null
$vc = '"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"'
$src = (Get-ChildItem core\src\*.c | ForEach-Object { $_.FullName }) -join '" "'
$cmd = "call $vc >nul 2>&1 && cl /nologo /std:c11 /O2 /fp:precise /arch:AVX2 /W3 /D_CRT_SECURE_NO_WARNINGS /Icore\include /I`"$rl\include`" tools\viper_viewer.c `"$src`" /Fo:build\viewer\ /Fe:build\viper_viewer.exe /link /LIBPATH:`"$rl\lib`" raylib.lib winmm.lib gdi32.lib opengl32.lib user32.lib shell32.lib /NODEFAULTLIB:libcmt"
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { throw "viewer build failed" }
Write-Host "built build\viper_viewer.exe"
$cmd = "call $vc >nul 2>&1 && cl /nologo /std:c11 /O2 /fp:precise /arch:AVX2 /W3 /D_CRT_SECURE_NO_WARNINGS /Icore\include /I`"$rl\include`" tools\viper_campaign_viewer.c core\src\viper_campaign.c /Fo:build\viewer\ /Fe:build\viper_campaign_viewer.exe /link /LIBPATH:`"$rl\lib`" raylib.lib winmm.lib gdi32.lib opengl32.lib user32.lib shell32.lib /NODEFAULTLIB:libcmt"
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { throw "campaign viewer build failed" }
Write-Host "built build\viper_campaign_viewer.exe"
