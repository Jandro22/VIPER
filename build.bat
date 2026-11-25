@echo off
rem Builds libviper tests with MSVC.  Usage: build.bat [asan]
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 || exit /b 1
if not exist build mkdir build
set FLAGS=/nologo /std:c11 /O2 /fp:precise /arch:AVX2 /W3 /D_CRT_SECURE_NO_WARNINGS /Icore\include
set OUT=build
if "%1"=="asan" (
  set FLAGS=%FLAGS% /fsanitize=address /Zi /Oy-
  set OUT=build\asan
)
if not exist %OUT% mkdir %OUT%
for %%T in (test_physics_sanity test_sps_benchmark test_scenarios test_live_harness bench_step test_weapons test_bvr_recommit) do (
  cl %FLAGS% core\src\*.c tests\%%T.c /Fo:%OUT%\ /Fe:%OUT%\%%T.exe || exit /b 1
)
