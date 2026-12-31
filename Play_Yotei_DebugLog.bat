@echo off
setlocal
set "ROOT=%~dp0"
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd_HH-mm-ss"') do set "STAMP=%%i"
set "SESSION=%ROOT%_DiagSessions\%STAMP%"
mkdir "%SESSION%" >nul 2>&1

echo ==============================================================
echo  Kyty Detailed Diagnostic Session
echo  Output folder: %SESSION%
echo  Play the game normally, then close it to generate REPORT.md.
echo ==============================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$session = '%SESSION%';" ^
  "$exeDir  = '%ROOT%_Build\pgo_use';" ^
  "$exe     = Join-Path $exeDir 'kyty_emulator.exe';" ^
  "$env:KYTY_PROFILE_DIR = $session;" ^
  "$env:KYTY_PERF_LOG = '1';" ^
  "$env:KYTY_PROFILE_TIMESTAMPS_ONLY = '0';" ^
  "$smi = $null;" ^
  "if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) {" ^
  "  $gpuCsv = Join-Path $session 'gpu_telemetry.csv';" ^
  "  $smi = Start-Process -FilePath 'nvidia-smi.exe' -ArgumentList '--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.free,temperature.gpu,power.draw,clocks.current.graphics,clocks.current.memory,pstate --format=csv -l 1' -RedirectStandardOutput $gpuCsv -NoNewWindow -PassThru;" ^
  "}" ^
  "$stdout = Join-Path $session 'stdout.txt';" ^
  "$stderr = Join-Path $session 'stderr.txt';" ^
  "$p = Start-Process -FilePath $exe -WorkingDirectory $exeDir -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru;" ^
  "$p.WaitForExit();" ^
  "if ($smi -and -not $smi.HasExited) { Stop-Process -Id $smi.Id -Force -ErrorAction SilentlyContinue };" ^
  "& '%ROOT%tools\analyze_session.ps1' -SessionDir $session;" ^
  "Write-Host '';" ^
  "Write-Host ('Done! Share this report: ' + (Join-Path $session 'REPORT.md'));"

pause
