@echo off
setlocal
cd /d "%~dp0_Build\pgo_use"
"kyty_emulator.exe" %*
if errorlevel 1 (
  echo.
  echo kyty_emulator exited with code %ERRORLEVEL%.
  pause
)
