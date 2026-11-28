@echo off
setlocal
title Intelligent Sports Analytics Assistant (PitchIQ Pro)

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"

set "BACKEND_DIR=%ROOT_DIR%\backend"
set "FRONTEND_DIR=%ROOT_DIR%\frontend"
set "VENV_PYTHON=%BACKEND_DIR%\.venv\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Backend virtual environment not found at:
    echo         "%VENV_PYTHON%"
    echo Please create it and install backend\requirements.txt first.
    pause
    exit /b 1
)

if not exist "%FRONTEND_DIR%\node_modules" (
    echo [INFO] Installing frontend dependencies...
    pushd "%FRONTEND_DIR%"
    call npm install
    if errorlevel 1 (
        echo [ERROR] npm install failed.
        popd
        pause
        exit /b 1
    )
    popd
)

echo Starting Backend API (http://127.0.0.1:8000)...
start "PitchIQ Pro - Backend API" cmd /k "cd /d "%BACKEND_DIR%" && "%VENV_PYTHON%" -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"

echo Starting Frontend UI (http://localhost:5173)...
start "PitchIQ Pro - Frontend UI" cmd /k "cd /d "%FRONTEND_DIR%" && npm run dev"

echo Waiting for servers to initialize...
timeout /t 3 /nobreak >nul
start "" "http://localhost:5173"

echo.
echo Both servers are starting in separate windows:
echo   - Frontend Dashboard : http://localhost:5173
echo   - Backend API Docs   : http://127.0.0.1:8000/docs
echo.
echo Close the two server terminal windows when you want to stop the app.
endlocal
