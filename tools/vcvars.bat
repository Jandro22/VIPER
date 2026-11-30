@echo off
rem Puts the MSVC x64 toolchain on PATH for the calling script. Order of preference:
rem   1. VIPER_VCVARS, the full path of a vcvars64.bat
rem   2. the current shell, if it is already an x64 developer prompt
rem   3. the newest Visual Studio or Build Tools install, located with vswhere
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" if not defined VIPER_VCVARS exit /b 0

rem vcvars64.bat itself calls vswhere by name and prints an error when it is not on PATH
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
if defined VIPER_VCVARS goto :explicit

set "VIPER_VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VIPER_VSWHERE%" goto :novs
set "VIPER_VSDIR="
for /f "usebackq delims=" %%i in (`"%VIPER_VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VIPER_VSDIR=%%i"
if not defined VIPER_VSDIR goto :novs
call "%VIPER_VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
exit /b %errorlevel%

:explicit
call "%VIPER_VCVARS%" >nul
exit /b %errorlevel%

:novs
echo error: no Visual Studio install with the C++ x64 tools was found. 1>&2
echo Install "Desktop development with C++", or set VIPER_VCVARS to your vcvars64.bat. 1>&2
exit /b 1
