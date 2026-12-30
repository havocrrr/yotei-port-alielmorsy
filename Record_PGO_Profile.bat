@echo off
setlocal
if not exist "%~dp0_Profile" mkdir "%~dp0_Profile"
set "LLVM_PROFILE_FILE=%~dp0_Profile\kyty_manual_%%p_%%m.profraw"
cd /d "%~dp0_Build\pgo_use"
echo Recording PGO profile to: %~dp0_Profile\
echo Play through snowfields, towns, multi-enemy combat, and cutscenes, then close the game normally.
echo.
"%~dp0_Build\pgo_gen\kyty_emulator.exe" %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
  echo kyty_emulator exited with code %RC%.
) else (
  echo Profile capture finished. Saved .profraw files:
  dir /b "%~dp0_Profile\*.profraw" 2>nul
)
pause
