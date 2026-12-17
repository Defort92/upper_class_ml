@echo off
cd /d "%~dp0..\lab3_diffusion"
set "seed=%RANDOM%"
docker compose run --rm --no-deps -v "%~dp0.:/show" full python /show/demo.py %seed%
if errorlevel 1 (
  start "" "%~dp0process_2026.png"
  pause
  exit /b 1
)
start "" "%~dp0process_%seed%.png"
start "" "%~dp0items_%seed%.png"
