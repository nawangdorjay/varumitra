@echo off
title VaruMitra - DOS Demo Launcher
cd /d "%~dp0"

echo ============================================================
echo   VaruMitra - Dhemaji Flood Intelligence (Real-Data Build)
echo ============================================================
echo.
echo [1/4] Running automated data QC report...
python -m src.clean.clean_data --report
echo.
echo [2/4] Starting FastAPI server on http://127.0.0.1:8000 ...
start "VaruMitra API Server" cmd /k "cd /d %~dp0 && python -m uvicorn src.serving.api:app --host 127.0.0.1 --port 8000"
echo.
echo [3/4] Waiting for the server (first start imports torch: 5-10 s)...
powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { $r = Invoke-WebRequest 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Milliseconds 500 }; exit 1"
if errorlevel 1 (
  echo.
  echo Server did not answer on port 8000. Check the API Server window.
  pause
  exit /b 1
)
echo [4/4] Opening interactive dashboard in Google Chrome...
start "" chrome "http://127.0.0.1:8000/"
echo.
echo Done. Keep the API Server window open while presenting.
pause