@echo off
cd /d "%~dp0"
echo Starting AI App...
start "AI App" "venv\Scripts\python.exe" app.py

echo Waiting for server to be ready...
:wait_loop
timeout /t 2 /nobreak >nul
powershell -Command "try { $r = Invoke-WebRequest http://127.0.0.1:7860 -UseBasicParsing -TimeoutSec 1; exit 0 } catch { exit 1 }" >nul 2>&1
if %errorlevel%==0 goto open_browser
goto wait_loop

:open_browser
echo Server is ready! Opening browser...
start "" "http://127.0.0.1:7860"
