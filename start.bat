@echo off
setlocal EnableExtensions EnableDelayedExpansion
title Intelligent Sports Analytics Assistant (PitchIQ Pro)

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"

set "BACKEND_DIR=%ROOT_DIR%\backend"
set "FRONTEND_DIR=%ROOT_DIR%\frontend"
set "VENV_DIR=%BACKEND_DIR%\.venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "REQ_FILE=%BACKEND_DIR%\requirements.txt"
set "REQ_STAMP=%VENV_DIR%\.football_ai_setup_stamp"
set "ENV_FILE=%BACKEND_DIR%\.env"
set "NPM_STAMP=%FRONTEND_DIR%\node_modules\.football_ai_npm_stamp"

set "SETUP_ONLY=0"
set "REINSTALL=0"

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--setup-only" (
    set "SETUP_ONLY=1"
    shift
    goto parse_args
)
if /i "%~1"=="--reinstall" (
    set "REINSTALL=1"
    shift
    goto parse_args
)
if /i "%~1"=="-h" goto show_help
if /i "%~1"=="--help" goto show_help
echo [ERROR] Unknown argument: %~1 ^(use --help for usage^)
exit /b 1

:show_help
echo Usage: start.bat [--setup-only] [--reinstall]
echo.
echo   --setup-only  Install/verify backend and frontend dependencies then exit.
echo   --reinstall   Force re-installation of Python and Node dependencies.
echo.
echo Environment overrides:
echo   BACKEND_HOST  Uvicorn bind host ^(default: 127.0.0.1^)
echo   BACKEND_PORT  Uvicorn bind port ^(default: 8000^)
exit /b 0

:args_done
if not defined BACKEND_HOST set "BACKEND_HOST=127.0.0.1"
if not defined BACKEND_PORT set "BACKEND_PORT=8000"

rem ---------------------------------------------------------------------------
rem 1. Discover Python interpreter (prefer 3.12 / 3.11 / 3.10 over 3.14)
rem ---------------------------------------------------------------------------
set "BASE_PYTHON="

for %%P in (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
    "C:\Python312\python.exe"
    "C:\Python311\python.exe"
    "C:\Python310\python.exe"
) do (
    if not defined BASE_PYTHON if exist "%%~P" set "BASE_PYTHON=%%~P"
)
if defined BASE_PYTHON goto python_found

where py >nul 2>&1
if errorlevel 1 goto try_plain_python
for %%V in (-3.12 -3.11 -3.10 -3) do (
    if not defined BASE_PYTHON (
        set "TMP_PY=%TEMP%\football_ai_py_%RANDOM%.txt"
        py %%V -c "import sys; print(sys.executable) if sys.version_info >= (3,8) else sys.exit(1)" >"!TMP_PY!" 2>nul
        if not errorlevel 1 if exist "!TMP_PY!" (
            set "CAND="
            set /p CAND=<"!TMP_PY!"
            if exist "!CAND!" set "BASE_PYTHON=!CAND!"
        )
        if exist "!TMP_PY!" del /q "!TMP_PY!" >nul 2>&1
    )
)
if defined BASE_PYTHON goto python_found

:try_plain_python
where python >nul 2>&1
if errorlevel 1 goto no_python
set "TMP_PY=%TEMP%\football_ai_py_%RANDOM%.txt"
python -c "import sys; print(sys.executable) if sys.version_info >= (3,8) else sys.exit(1)" >"%TMP_PY%" 2>nul
if not errorlevel 1 if exist "%TMP_PY%" (
    set "CAND="
    set /p CAND=<"%TMP_PY%"
    if exist "%CAND%" set "BASE_PYTHON=%CAND%"
)
if exist "%TMP_PY%" del /q "%TMP_PY%" >nul 2>&1
if defined BASE_PYTHON goto python_found

:no_python
echo [ERROR] Python 3.8+ was not found.
echo Please install Python 3.12 ^(recommended^) from https://www.python.org/downloads/
pause
exit /b 1

:python_found
set "PY_VER=Python 3"
set "TMP_VER=%TEMP%\football_ai_ver_%RANDOM%.txt"
"%BASE_PYTHON%" --version >"%TMP_VER%" 2>&1
if exist "%TMP_VER%" (
    set /p PY_VER=<"%TMP_VER%"
    del /q "%TMP_VER%" >nul 2>&1
)
echo [INFO] Selected Python: %BASE_PYTHON% ^(%PY_VER%^)

rem ---------------------------------------------------------------------------
rem 2. Create backend\.venv if missing
rem ---------------------------------------------------------------------------
set "VENV_CREATED=0"
if exist "%VENV_PYTHON%" goto venv_ready
echo [INFO] Creating backend virtual environment at "%VENV_DIR%"...
"%BASE_PYTHON%" -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
)
set "VENV_CREATED=1"

:venv_ready
rem ---------------------------------------------------------------------------
rem 3. Check whether backend dependencies need installation / update
rem ---------------------------------------------------------------------------
set "REQ_HASH="
set "TMP_HASH=%TEMP%\football_ai_hash_%RANDOM%.txt"
"%VENV_PYTHON%" -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "%REQ_FILE%" >"%TMP_HASH%" 2>nul
if exist "%TMP_HASH%" (
    set /p REQ_HASH=<"%TMP_HASH%"
    del /q "%TMP_HASH%" >nul 2>&1
)

set "INSTALLED_STAMP="
if exist "%REQ_STAMP%" set /p INSTALLED_STAMP=<"%REQ_STAMP%"

set "NEED_PY_SETUP=0"
if "%VENV_CREATED%"=="1" set "NEED_PY_SETUP=1"
if "%REINSTALL%"=="1" set "NEED_PY_SETUP=1"
if not defined REQ_HASH set "NEED_PY_SETUP=1"
if not "%REQ_HASH%"=="%INSTALLED_STAMP%" set "NEED_PY_SETUP=1"

if "%NEED_PY_SETUP%"=="1" goto detect_gpu_before
"%VENV_PYTHON%" -c "import fastapi,uvicorn,cv2,numpy,docx,groq,supervision,transformers,sklearn,sports,torch,onnxruntime; from PIL import Image" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Detected missing Python package imports; refreshing backend environment...
    set "NEED_PY_SETUP=1"
)

:detect_gpu_before
set "HAS_TORCH_CUDA=0"
set "HAS_ORT_GPU=0"
set "TMP_GPU=%TEMP%\football_ai_gpu_%RANDOM%.txt"
"%VENV_PYTHON%" -c "import importlib.util as u; tc=int(bool(__import__('torch').cuda.is_available())) if u.find_spec('torch') else 0; provs=set(__import__('onnxruntime').get_available_providers()) if u.find_spec('onnxruntime') else set(); og=int('CUDAExecutionProvider' in provs or 'TensorrtExecutionProvider' in provs); print(tc, og)" >"%TMP_GPU%" 2>nul
if exist "%TMP_GPU%" (
    for /f "usebackq tokens=1,2" %%A in ("%TMP_GPU%") do (
        set "HAS_TORCH_CUDA=%%A"
        set "HAS_ORT_GPU=%%B"
    )
    del /q "%TMP_GPU%" >nul 2>&1
)

if "%NEED_PY_SETUP%"=="1" goto do_py_setup
echo [INFO] Backend virtual environment is up to date.
goto py_setup_done

:do_py_setup
echo [INFO] Installing/updating backend Python dependencies...
"%VENV_PYTHON%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo [ERROR] Failed to upgrade pip/setuptools/wheel.
    pause
    exit /b 1
)

set "GPU_MODE=none"
if "%HAS_TORCH_CUDA%"=="1" set "GPU_MODE=torch"
if "%HAS_TORCH_CUDA%"=="1" if "%HAS_ORT_GPU%"=="1" set "GPU_MODE=both"

if "%GPU_MODE%"=="both" goto install_skip_all_gpu
if "%GPU_MODE%"=="torch" goto install_skip_torch
goto install_full_req

:install_skip_all_gpu
echo [INFO] Existing CUDA PyTorch and GPU ONNX Runtime detected - preserving them.
set "TMP_REQ=%TEMP%\football_ai_req_%RANDOM%.txt"
"%VENV_PYTHON%" -c "import re,sys; pat=re.compile(r'^(torch|torchvision|onnxruntime)([<>=!~ ]|$)', re.I); lines=[l for l in open(sys.argv[1],'r',encoding='utf-8') if not pat.match(l.strip())]; open(sys.argv[2],'w',encoding='utf-8').writelines(lines)" "%REQ_FILE%" "%TMP_REQ%"
"%VENV_PYTHON%" -m pip install -r "%TMP_REQ%"
set "PIP_RC=%ERRORLEVEL%"
if exist "%TMP_REQ%" del /q "%TMP_REQ%" >nul 2>&1
if not "%PIP_RC%"=="0" goto pip_install_failed
goto after_pip_req

:install_skip_torch
echo [INFO] Existing CUDA PyTorch detected - preserving torch/torchvision.
set "TMP_REQ=%TEMP%\football_ai_req_%RANDOM%.txt"
"%VENV_PYTHON%" -c "import re,sys; pat=re.compile(r'^(torch|torchvision)([<>=!~ ]|$)', re.I); lines=[l for l in open(sys.argv[1],'r',encoding='utf-8') if not pat.match(l.strip())]; open(sys.argv[2],'w',encoding='utf-8').writelines(lines)" "%REQ_FILE%" "%TMP_REQ%"
"%VENV_PYTHON%" -m pip install -r "%TMP_REQ%"
set "PIP_RC=%ERRORLEVEL%"
if exist "%TMP_REQ%" del /q "%TMP_REQ%" >nul 2>&1
if not "%PIP_RC%"=="0" goto pip_install_failed
goto after_pip_req

:install_full_req
"%VENV_PYTHON%" -m pip install -r "%REQ_FILE%"
if errorlevel 1 goto pip_install_failed
goto after_pip_req

:pip_install_failed
echo [ERROR] Failed to install backend dependencies.
pause
exit /b 1

:after_pip_req
"%VENV_PYTHON%" -c "import sports" >nul 2>&1
if not errorlevel 1 goto after_sports
echo [INFO] Installing Roboflow sports package ^(--no-deps^)...
"%VENV_PYTHON%" -m pip install --no-deps "git+https://github.com/roboflow/sports.git"
if errorlevel 1 (
    echo [ERROR] Failed to install Roboflow sports package.
    pause
    exit /b 1
)

:after_sports
"%VENV_PYTHON%" -c "import docx; from PIL import Image" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Report generation dependencies ^(python-docx / Pillow^) failed to import.
    pause
    exit /b 1
)

rem Re-check GPU status after install
set "HAS_TORCH_CUDA=0"
set "HAS_ORT_GPU=0"
set "TMP_GPU=%TEMP%\football_ai_gpu_%RANDOM%.txt"
"%VENV_PYTHON%" -c "import importlib.util as u; tc=int(bool(__import__('torch').cuda.is_available())) if u.find_spec('torch') else 0; provs=set(__import__('onnxruntime').get_available_providers()) if u.find_spec('onnxruntime') else set(); og=int('CUDAExecutionProvider' in provs or 'TensorrtExecutionProvider' in provs); print(tc, og)" >"%TMP_GPU%" 2>nul
if exist "%TMP_GPU%" (
    for /f "usebackq tokens=1,2" %%A in ("%TMP_GPU%") do (
        set "HAS_TORCH_CUDA=%%A"
        set "HAS_ORT_GPU=%%B"
    )
    del /q "%TMP_GPU%" >nul 2>&1
)

echo [INFO] Running GPU / ONNX Runtime provider diagnostics...
"%VENV_PYTHON%" "%BACKEND_DIR%\scripts\check_gpu.py"

>"%REQ_STAMP%" echo %REQ_HASH%
echo [INFO] Backend setup complete.

:py_setup_done
rem ---------------------------------------------------------------------------
rem 4. First-start backend\.env bootstrap (never overwrites existing file)
rem ---------------------------------------------------------------------------
if exist "%ENV_FILE%" goto check_npm
set "DEFAULT_DEVICE=auto"
if "%HAS_TORCH_CUDA%"=="1" if "%HAS_ORT_GPU%"=="1" set "DEFAULT_DEVICE=cuda"
echo [INFO] Creating default backend\.env ^(VISION_DEVICE=%DEFAULT_DEVICE%^)...
(
    echo # Auto-generated by start.bat on first start
    echo VISION_DEVICE=%DEFAULT_DEVICE%
    echo GENERATE_ANNOTATED_VIDEOS=false
    echo SAMPLE_FPS=10
    echo MAX_CLIP_SECONDS=10800
    echo # Optional: enable Groq LLM commentary in Coach Chat and Match Reports
    echo # GROQ_API_KEY=
) > "%ENV_FILE%"

:check_npm
rem ---------------------------------------------------------------------------
rem 5. Check npm & install/update frontend dependencies
rem ---------------------------------------------------------------------------
where npm >nul 2>&1
if errorlevel 1 (
    echo [ERROR] npm was not found in PATH.
    echo Please install Node.js 20 LTS from https://nodejs.org/ and try again.
    pause
    exit /b 1
)

set "NPM_HASH_TARGET=%FRONTEND_DIR%\package-lock.json"
if not exist "%NPM_HASH_TARGET%" set "NPM_HASH_TARGET=%FRONTEND_DIR%\package.json"
set "NPM_HASH="
set "TMP_HASH=%TEMP%\football_ai_hash_%RANDOM%.txt"
"%VENV_PYTHON%" -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "%NPM_HASH_TARGET%" >"%TMP_HASH%" 2>nul
if exist "%TMP_HASH%" (
    set /p NPM_HASH=<"%TMP_HASH%"
    del /q "%TMP_HASH%" >nul 2>&1
)

set "NPM_INSTALLED_STAMP="
if exist "%NPM_STAMP%" set /p NPM_INSTALLED_STAMP=<"%NPM_STAMP%"

set "NEED_NPM=0"
if not exist "%FRONTEND_DIR%\node_modules" set "NEED_NPM=1"
if "%REINSTALL%"=="1" set "NEED_NPM=1"
if not defined NPM_HASH set "NEED_NPM=1"
if not "%NPM_HASH%"=="%NPM_INSTALLED_STAMP%" set "NEED_NPM=1"

if "%NEED_NPM%"=="0" (
    echo [INFO] Frontend node_modules is up to date.
    goto npm_done
)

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
if not exist "%FRONTEND_DIR%\node_modules" mkdir "%FRONTEND_DIR%\node_modules"
>"%NPM_STAMP%" echo %NPM_HASH%
echo [INFO] Frontend dependencies installed.

:npm_done
if "%SETUP_ONLY%"=="1" (
    echo.
    echo [INFO] Setup complete ^(--setup-only^). Start the app anytime with: start.bat
    exit /b 0
)

rem ---------------------------------------------------------------------------
rem 6. Launch Backend & Frontend servers
rem ---------------------------------------------------------------------------
echo Starting Backend API (http://%BACKEND_HOST%:%BACKEND_PORT%)...
start "PitchIQ Pro - Backend API" cmd /k "cd /d "%BACKEND_DIR%" && "%VENV_PYTHON%" -m uvicorn app.main:app --reload --host %BACKEND_HOST% --port %BACKEND_PORT%"

echo Starting Frontend UI (http://localhost:5173)...
start "PitchIQ Pro - Frontend UI" cmd /k "cd /d "%FRONTEND_DIR%" && npm run dev"

echo Waiting for servers to initialize...
timeout /t 3 /nobreak >nul
start "" "http://localhost:5173"

echo.
echo Both servers are starting in separate windows:
echo   - Frontend Dashboard : http://localhost:5173
echo   - Backend API Docs   : http://%BACKEND_HOST%:%BACKEND_PORT%/docs
echo.
echo Close the two server terminal windows when you want to stop the app.
endlocal
