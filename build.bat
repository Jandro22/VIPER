@echo off
rem Builds libviper tests with MSVC.  Usage: build.bat [asan]
call "%~dp0tools\vcvars.bat" || exit /b 1
if not exist build mkdir build
set FLAGS=/nologo /std:c11 /O2 /fp:precise /arch:AVX2 /W3 /D_CRT_SECURE_NO_WARNINGS /Icore\include
set OUT=build
if "%1"=="asan" (
  set FLAGS=%FLAGS% /fsanitize=address /Zi /Oy-
  set OUT=build\asan
)
if not exist %OUT% mkdir %OUT%
for %%T in (test_mouseaim test_campaign test_physics_sanity test_sps_benchmark test_scenarios test_live_harness bench_step test_weapons test_a2a_smoke test_fpec test_acas test_fcc test_l0_golden test_dlz_drift test_express test_missions test_terrain_los test_rf test_sam test_helo test_helo_env test_tactical test_war) do (
  if not exist %OUT%\o_%%T mkdir %OUT%\o_%%T
  cl %FLAGS% /openmp core\src\*.c tests\%%T.c /Fo:%OUT%\o_%%T\ /Fe:%OUT%\%%T.exe || exit /b 1
)
