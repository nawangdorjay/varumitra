@echo off
title VaruMitra - DOS Demo Launcher
cd /d "%~dp0"

echo ============================================================
echo   VaruMitra — Dhemaji Flood Intelligence (Real-Data Build)
echo ============================================================
echo.
echo [1/3] Running automated data QC report...
python -m src.clean.clean_data --report
echo.
echo [2/3] Starting FastAPI server on http://127.0.0.1:8000 ...
start "VaruMitra API Server" cmd /k "cd /d %~dp0 && python -m uvicorn src.serving.api:app --host 127.0.0.1 --port 8000"

timeout /t 3 /nobreak >nul
echo [3/3] Opening interactive dashboard in Google Chrome...
start "" chrome "http://127.0.0.1:8000/"
echo.
echo Done. Keep the API Server DOS window open while presenting.
pause
