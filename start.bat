@echo off
setlocal EnableExtensions EnableDelayedExpansion
title Intelligent Sports Analytics Assistant (PitchIQ Pro)

set "ROOT_DIR=%~dp0"
if "%ROOT_DIR:~-1%"=="\" set "ROOT_DIR=%ROOT_DIR:~0,-1%"

set "BACKEND_DIR=%ROOT_DIR%\backend"
set "FRONTEND_DIR=%ROOT_DIR%\frontend"
set "MODELS_DIR=%BACKEND_DIR%\models"
set "VENV_DIR=%BACKEND_DIR%\.venv"
set "VENV_PYTHON=%VENV_DIR%\Scripts\python.exe"
set "REQ_FILE=%BACKEND_DIR%\requirements.txt"
set "REQ_STAMP=%VENV_DIR%\.football_ai_setup_stamp"
set "ENV_FILE=%BACKEND_DIR%\.env"
set "NPM_STAMP=%FRONTEND_DIR%\node_modules\.football_ai_npm_stamp"
set "SPORTS_PKG=git+https://github.com/roboflow/sports.git@8bf418a1e493325ea39edebc67f3f53cee5f2de0"

set "SETUP_ONLY=0"
set "REINSTALL=0"
set "NO_BROWSER=0"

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
if /i "%~1"=="--no-browser" (
    set "NO_BROWSER=1"
    shift
    goto parse_args
)
if /i "%~1"=="-h" goto show_help
if /i "%~1"=="--help" goto show_help
echo [ERROR] Unknown argument: %~1 ^(use --help for usage^)
exit /b 1

:show_help
echo Usage: start.bat [--setup-only] [--reinstall] [--no-browser]
echo.
echo   --setup-only  Install/verify backend and frontend dependencies then exit.
echo   --reinstall   Force re-installation of Python and Node dependencies.
echo   --no-browser  Start servers without opening a browser tab automatically.
echo.
echo Environment overrides:
echo   BACKEND_HOST        Uvicorn bind host ^(default: 127.0.0.1^)
echo   BACKEND_PORT        Uvicorn bind port ^(default: 8000^)
echo   WINDOWS_CUDA_INDEX  PyTorch CUDA wheel index ^(default: https://download.pytorch.org/whl/cu126^)
echo   SKIP_WINDOWS_GPU    Set to 1 to skip automatic CUDA PyTorch / ONNX Runtime GPU install
exit /b 0

:args_done
if not defined BACKEND_HOST set "BACKEND_HOST=127.0.0.1"
if not defined BACKEND_PORT set "BACKEND_PORT=8000"
if not defined WINDOWS_CUDA_INDEX set "WINDOWS_CUDA_INDEX=https://download.pytorch.org/whl/cu126"
if not defined SKIP_WINDOWS_GPU set "SKIP_WINDOWS_GPU=0"

rem ---------------------------------------------------------------------------
rem 1. Verify Git LFS ONNX model files
rem ---------------------------------------------------------------------------
set "MODEL_PLAYER=%MODELS_DIR%\player_detection_model.onnx"
set "MODEL_FIELD=%MODELS_DIR%\field_detection_model.onnx"
set "NEED_LFS=0"

if not exist "%MODEL_PLAYER%" (
    echo [WARN] Missing model file: "%MODEL_PLAYER%"
    set "NEED_LFS=1"
) else (
    for %%A in ("%MODEL_PLAYER%") do (
        if %%~zA LSS 1024 (
            echo [WARN] Model file looks like a Git LFS pointer ^(%%~zA bytes^): "%MODEL_PLAYER%"
            set "NEED_LFS=1"
        )
    )
)

if not exist "%MODEL_FIELD%" (
    echo [WARN] Missing model file: "%MODEL_FIELD%"
    set "NEED_LFS=1"
) else (
    for %%A in ("%MODEL_FIELD%") do (
        if %%~zA LSS 1024 (
            echo [WARN] Model file looks like a Git LFS pointer ^(%%~zA bytes^): "%MODEL_FIELD%"
            set "NEED_LFS=1"
        )
    )
)

if "%NEED_LFS%"=="0" (
    echo [INFO] ONNX model files verified in "%MODELS_DIR%".
    goto models_ok
)

where git >nul 2>&1
if errorlevel 1 goto models_failed_no_git
git lfs version >nul 2>&1
if errorlevel 1 goto models_failed_no_lfs

echo [INFO] Pulling ONNX models via Git LFS...
pushd "%ROOT_DIR%"
git lfs install
git lfs pull
set "LFS_RC=%ERRORLEVEL%"
popd
if not "%LFS_RC%"=="0" (
    echo [ERROR] git lfs pull failed with exit code %LFS_RC%.
    goto models_failed
)

set "STILL_BAD=0"
if not exist "%MODEL_PLAYER%" set "STILL_BAD=1"
if exist "%MODEL_PLAYER%" (
    for %%A in ("%MODEL_PLAYER%") do if %%~zA LSS 1024 set "STILL_BAD=1"
)
if not exist "%MODEL_FIELD%" set "STILL_BAD=1"
if exist "%MODEL_FIELD%" (
    for %%A in ("%MODEL_FIELD%") do if %%~zA LSS 1024 set "STILL_BAD=1"
)
if "%STILL_BAD%"=="1" goto models_failed
echo [INFO] ONNX model files pulled and verified in "%MODELS_DIR%".
goto models_ok

:models_failed_no_git
echo [ERROR] git was not found in PATH, so ONNX models cannot be pulled automatically.
goto models_failed

:models_failed_no_lfs
echo [ERROR] Git LFS is not installed, so ONNX models cannot be pulled automatically.
goto models_failed

:models_failed
echo [ERROR] Required ONNX models are missing or incomplete in "%MODELS_DIR%".
echo Install Git LFS from https://git-lfs.com/ and run: git lfs install ^&^& git lfs pull
if "%SETUP_ONLY%"=="0" pause
exit /b 1

:models_ok
rem ---------------------------------------------------------------------------
rem 2. Discover Python interpreter (prefer 3.12 / 3.11 / 3.10 over 3.14)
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
if "%SETUP_ONLY%"=="0" pause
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
rem 3. Create backend\.venv if missing
rem ---------------------------------------------------------------------------
set "VENV_CREATED=0"
if exist "%VENV_PYTHON%" goto venv_ready
echo [INFO] Creating backend virtual environment at "%VENV_DIR%"...
"%BASE_PYTHON%" -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    if "%SETUP_ONLY%"=="0" pause
    exit /b 1
)
set "VENV_CREATED=1"

:venv_ready
rem ---------------------------------------------------------------------------
rem 4. Detect NVIDIA GPU and check whether backend deps need install / update
rem ---------------------------------------------------------------------------
set "HAS_NVIDIA_GPU=0"
where nvidia-smi >nul 2>&1
if not errorlevel 1 (
    nvidia-smi >nul 2>&1
    if not errorlevel 1 set "HAS_NVIDIA_GPU=1"
)
if "%HAS_NVIDIA_GPU%"=="1" (
    echo [INFO] NVIDIA GPU detected via nvidia-smi.
) else (
    echo [INFO] No NVIDIA GPU detected via nvidia-smi ^(using CPU mode unless CUDA wheels are present^).
)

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
"%VENV_PYTHON%" -c "import importlib.util as u, sys; sys.path.insert(0, sys.argv[1]); import app.device as d; d.prepare_windows_cuda_dlls(); tc=int(bool(__import__('torch').cuda.is_available())) if u.find_spec('torch') else 0; provs=set(__import__('onnxruntime').get_available_providers()) if u.find_spec('onnxruntime') else set(); og=int('CUDAExecutionProvider' in provs or 'TensorrtExecutionProvider' in provs); print(tc, og)" "%BACKEND_DIR%" >"%TMP_GPU%" 2>nul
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
    if "%SETUP_ONLY%"=="0" pause
    exit /b 1
)

set "SKIP_TORCH=0"
set "SKIP_ORT=0"
if "%HAS_TORCH_CUDA%"=="1" (
    echo [INFO] Existing CUDA PyTorch detected - preserving torch/torchvision.
    set "SKIP_TORCH=1"
)
if "%HAS_ORT_GPU%"=="1" (
    echo [INFO] Existing GPU ONNX Runtime detected - preserving onnxruntime-gpu.
    set "SKIP_ORT=1"
)

if not "%HAS_NVIDIA_GPU%"=="1" goto install_filtered_req
if "%SKIP_WINDOWS_GPU%"=="1" goto install_filtered_req

if "%SKIP_TORCH%"=="0" (
    echo [INFO] Installing CUDA-enabled PyTorch from %WINDOWS_CUDA_INDEX%...
    "%VENV_PYTHON%" -m pip install --upgrade "torch>=2.6.0,<3" "torchvision>=0.21.0,<1" --index-url "%WINDOWS_CUDA_INDEX%"
    if errorlevel 1 (
        echo [WARN] Could not install CUDA PyTorch from %WINDOWS_CUDA_INDEX%; will fall back to standard PyPI wheels.
    ) else (
        set "SKIP_TORCH=1"
    )
)

if "%SKIP_ORT%"=="0" (
    echo [INFO] Installing CUDA 12 ONNX Runtime GPU ==1.26.0...
    "%VENV_PYTHON%" -m pip uninstall -y onnxruntime onnxruntime-gpu >nul 2>&1
    "%VENV_PYTHON%" -m pip install "onnxruntime-gpu==1.26.0"
    if errorlevel 1 (
        echo [WARN] Could not install onnxruntime-gpu; will fall back to CPU onnxruntime from requirements.txt.
    ) else (
        set "SKIP_ORT=1"
    )
)

:install_filtered_req
if "%SKIP_TORCH%"=="1" if "%SKIP_ORT%"=="1" (
    set "EXCLUDE_REGEX=^(torch|torchvision|onnxruntime)([<>=!~ ]|$)"
    goto run_filtered_pip
)
if "%SKIP_TORCH%"=="1" (
    set "EXCLUDE_REGEX=^(torch|torchvision)([<>=!~ ]|$)"
    goto run_filtered_pip
)
if "%SKIP_ORT%"=="1" (
    set "EXCLUDE_REGEX=^(onnxruntime)([<>=!~ ]|$)"
    goto run_filtered_pip
)
"%VENV_PYTHON%" -m pip install -r "%REQ_FILE%"
if errorlevel 1 goto pip_install_failed
goto after_pip_req

:run_filtered_pip
set "TMP_REQ=%TEMP%\football_ai_req_%RANDOM%.txt"
"%VENV_PYTHON%" -c "import re,sys; pat=re.compile(sys.argv[3], re.I); lines=[l for l in open(sys.argv[1],'r',encoding='utf-8') if not pat.match(l.strip())]; open(sys.argv[2],'w',encoding='utf-8').writelines(lines)" "%REQ_FILE%" "%TMP_REQ%" "%EXCLUDE_REGEX%"
"%VENV_PYTHON%" -m pip install -r "%TMP_REQ%"
set "PIP_RC=%ERRORLEVEL%"
if exist "%TMP_REQ%" del /q "%TMP_REQ%" >nul 2>&1
if not "%PIP_RC%"=="0" goto pip_install_failed
goto after_pip_req

:pip_install_failed
echo [ERROR] Failed to install backend dependencies.
if "%SETUP_ONLY%"=="0" pause
exit /b 1

:after_pip_req
"%VENV_PYTHON%" -c "import sports" >nul 2>&1
if not errorlevel 1 goto after_sports
where git >nul 2>&1
if errorlevel 1 (
    echo [ERROR] git was not found in PATH; it is required to install the pinned roboflow/sports package.
    echo Please install Git from https://git-scm.com/ and try again.
    if "%SETUP_ONLY%"=="0" pause
    exit /b 1
)
echo [INFO] Installing pinned Roboflow sports package ^(--no-deps^)...
"%VENV_PYTHON%" -m pip install --no-deps "%SPORTS_PKG%"
if errorlevel 1 (
    echo [ERROR] Failed to install Roboflow sports package.
    if "%SETUP_ONLY%"=="0" pause
    exit /b 1
)

:after_sports
"%VENV_PYTHON%" -c "import fastapi,uvicorn,cv2,numpy,docx,groq,supervision,transformers,sklearn,sports,torch,onnxruntime; from PIL import Image" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] One or more required backend Python packages failed to import.
    if "%SETUP_ONLY%"=="0" pause
    exit /b 1
)

rem Re-check GPU status after install (with Windows CUDA DLL directory prep)
set "HAS_TORCH_CUDA=0"
set "HAS_ORT_GPU=0"
set "TMP_GPU=%TEMP%\football_ai_gpu_%RANDOM%.txt"
"%VENV_PYTHON%" -c "import importlib.util as u, sys; sys.path.insert(0, sys.argv[1]); import app.device as d; d.prepare_windows_cuda_dlls(); tc=int(bool(__import__('torch').cuda.is_available())) if u.find_spec('torch') else 0; provs=set(__import__('onnxruntime').get_available_providers()) if u.find_spec('onnxruntime') else set(); og=int('CUDAExecutionProvider' in provs or 'TensorrtExecutionProvider' in provs); print(tc, og)" "%BACKEND_DIR%" >"%TMP_GPU%" 2>nul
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
rem 5. First-start backend\.env bootstrap (never overwrites existing file)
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
rem 6. Check Node.js (^20.19.0 or >=22.12.0) / npm & install frontend deps
rem ---------------------------------------------------------------------------
where node >nul 2>&1
if errorlevel 1 goto no_node
where npm >nul 2>&1
if errorlevel 1 goto no_node

set "NODE_VER="
set "TMP_NODE=%TEMP%\football_ai_node_%RANDOM%.txt"
node -v >"%TMP_NODE%" 2>nul
if exist "%TMP_NODE%" (
    set /p NODE_VER=<"%TMP_NODE%"
    del /q "%TMP_NODE%" >nul 2>&1
)
node -e "const [maj,min]=process.versions.node.split('.').map(Number); process.exit((maj===20&&min>=19)||(maj===22&&min>=12)||maj>22?0:1)"
if errorlevel 1 goto bad_node_version
echo [INFO] Using Node.js %NODE_VER%.
goto node_ok

:no_node
echo [ERROR] Node.js / npm was not found in PATH.
echo Please install Node.js 20.19+ or 22.12+ LTS from https://nodejs.org/ and try again.
if "%SETUP_ONLY%"=="0" pause
exit /b 1

:bad_node_version
echo [ERROR] Unsupported Node.js version: %NODE_VER%
echo Vite 8 requires Node.js 20.19.0+ ^(20.x^) or 22.12.0+ ^(22.x/24.x^).
echo Please upgrade Node.js from https://nodejs.org/ and try again.
if "%SETUP_ONLY%"=="0" pause
exit /b 1

:node_ok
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
if exist "package-lock.json" (
    call npm ci
    if errorlevel 1 (
        echo [WARN] npm ci failed; retrying with npm install...
        call npm install
        if errorlevel 1 (
            echo [ERROR] npm install failed.
            popd
            if "%SETUP_ONLY%"=="0" pause
            exit /b 1
        )
    )
) else (
    call npm install
    if errorlevel 1 (
        echo [ERROR] npm install failed.
        popd
        if "%SETUP_ONLY%"=="0" pause
        exit /b 1
    )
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
rem 7. Launch Backend & Frontend servers
rem ---------------------------------------------------------------------------
set "UVICORN_ARGS=--host %BACKEND_HOST% --port %BACKEND_PORT%"
if "%UVICORN_RELOAD%"=="1" set "UVICORN_ARGS=--reload %UVICORN_ARGS%"
echo Starting Backend API ^(http://%BACKEND_HOST%:%BACKEND_PORT%^)...
start "PitchIQ Pro - Backend API" cmd /k "cd /d "%BACKEND_DIR%" && "%VENV_PYTHON%" -m uvicorn app.main:app %UVICORN_ARGS%"

echo Starting Frontend UI ^(http://localhost:5173^)...
set "VITE_API_PORT=%BACKEND_PORT%"
start "PitchIQ Pro - Frontend UI" cmd /k "cd /d "%FRONTEND_DIR%" && npm run dev"

if "%NO_BROWSER%"=="0" (
    echo Waiting for servers to initialize...
    timeout /t 3 /nobreak >nul
    start "" "http://localhost:5173"
)

echo.
echo Both servers are starting in separate windows:
echo   - Frontend Dashboard : http://localhost:5173
echo   - Backend API Docs   : http://%BACKEND_HOST%:%BACKEND_PORT%/docs
echo.
echo Close the two server terminal windows when you want to stop the app.
endlocal
