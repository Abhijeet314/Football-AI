#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
MODELS_DIR="$BACKEND_DIR/models"
VENV_DIR="$BACKEND_DIR/.venv"
VENV_PYTHON="$VENV_DIR/bin/python"
REQ_FILE="$BACKEND_DIR/requirements.txt"
REQ_STAMP="$VENV_DIR/.football_ai_setup_stamp"
ENV_FILE="$BACKEND_DIR/.env"
NPM_STAMP="$FRONTEND_DIR/node_modules/.football_ai_npm_stamp"
SPORTS_PKG="git+https://github.com/roboflow/sports.git@8bf418a1e493325ea39edebc67f3f53cee5f2de0"

SETUP_ONLY=0
REINSTALL=0

for arg in "$@"; do
    case "$arg" in
        --setup-only)
            SETUP_ONLY=1
            ;;
        --reinstall)
            REINSTALL=1
            ;;
        -h|--help)
            echo "Usage: ./start.sh [--setup-only] [--reinstall]"
            echo ""
            echo "  --setup-only  Install/verify all system, Python, and Node dependencies then exit."
            echo "  --reinstall   Force re-installation of Python and Node dependencies."
            echo ""
            echo "Environment overrides:"
            echo "  BACKEND_HOST        Uvicorn bind host (default: 127.0.0.1; use 0.0.0.0 for LAN access)"
            echo "  BACKEND_PORT        Uvicorn bind port (default: 8000)"
            echo "  JETSON_WHEEL_INDEX  Custom pip index URL for Jetson PyTorch/ORT GPU wheels"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $arg (use --help for usage)"
            exit 1
            ;;
    esac
done

info() { echo "[INFO] $*"; }
warn() { echo "[WARN] $*" >&2; }
err()  { echo "[ERROR] $*" >&2; }

sha256_file() {
    local target="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$target" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$target" | awk '{print $1}'
    else
        python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$target"
    fi
}

# ---------------------------------------------------------------------------
# 1. Architecture & NVIDIA Jetson detection
# ---------------------------------------------------------------------------
ARCH="$(uname -m)"
IS_ARM64=0
IS_JETSON=0

if [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]]; then
    IS_ARM64=1
fi

if [[ "$IS_ARM64" -eq 1 ]]; then
    if [[ -f /etc/nv_tegra_release ]]; then
        IS_JETSON=1
    elif [[ -r /proc/device-tree/compatible ]] && grep -qi tegra /proc/device-tree/compatible 2>/dev/null; then
        IS_JETSON=1
    fi
fi

if [[ "$IS_JETSON" -eq 1 ]]; then
    info "Detected NVIDIA Jetson platform (arch: $ARCH)."
    if [[ -f /etc/nv_tegra_release ]]; then
        info "L4T release: $(head -n 1 /etc/nv_tegra_release)"
    fi
else
    info "Detected platform: $(uname -s) ($ARCH)"
fi

# ---------------------------------------------------------------------------
# 2. System packages check (Ubuntu / Debian / JetPack)
# ---------------------------------------------------------------------------
ensure_system_packages() {
    if ! command -v dpkg >/dev/null 2>&1 || ! command -v apt-get >/dev/null 2>&1; then
        return 0
    fi

    local required_pkgs=(
        python3 python3-venv python3-pip python3-dev
        build-essential libopenblas-dev ffmpeg
        fonts-dejavu-core
        libxml2-dev libxslt1-dev zlib1g-dev
        libjpeg-dev libpng-dev libfreetype6-dev
        libgl1 libglib2.0-0
        curl ca-certificates git git-lfs
    )
    local missing_pkgs=()
    local pkg
    for pkg in "${required_pkgs[@]}"; do
        if ! dpkg -s "$pkg" >/dev/null 2>&1; then
            missing_pkgs+=("$pkg")
        fi
    done

    if [[ "${#missing_pkgs[@]}" -eq 0 ]]; then
        info "All required system packages are already installed."
        return 0
    fi

    info "Missing system packages: ${missing_pkgs[*]}"
    if [[ "$(id -u)" -eq 0 ]]; then
        apt-get update && apt-get install -y "${missing_pkgs[@]}" || warn "Some system packages failed to install."
    elif command -v sudo >/dev/null 2>&1; then
        info "Installing missing system packages with sudo apt-get..."
        if sudo apt-get update && sudo apt-get install -y "${missing_pkgs[@]}"; then
            info "System packages installed."
        else
            warn "Could not install some system packages automatically. Install them manually with:"
            warn "  sudo apt-get update && sudo apt-get install -y ${missing_pkgs[*]}"
        fi
    else
        warn "sudo is unavailable. Please install missing packages as root:"
        warn "  apt-get update && apt-get install -y ${missing_pkgs[*]}"
    fi
}

ensure_system_packages

# ---------------------------------------------------------------------------
# 3. Git LFS ONNX model verification
# ---------------------------------------------------------------------------
ensure_models() {
    local models=("player_detection_model.onnx" "field_detection_model.onnx")
    local needs_lfs=0
    local m path size

    for m in "${models[@]}"; do
        path="$MODELS_DIR/$m"
        if [[ ! -f "$path" ]]; then
            needs_lfs=1
            warn "Missing model file: $path"
        else
            size=$(wc -c < "$path" | tr -d '[:space:]')
            if [[ "$size" -lt 1024 ]]; then
                needs_lfs=1
                warn "Model file looks like a Git LFS pointer (${size} bytes): $path"
            fi
        fi
    done

    if [[ "$needs_lfs" -eq 1 ]]; then
        if command -v git-lfs >/dev/null 2>&1; then
            info "Pulling ONNX models via Git LFS..."
            (cd "$ROOT_DIR" && git lfs install && git lfs pull) || warn "git lfs pull failed. Verify network/LFS access."
        else
            warn "git-lfs is not installed; cannot pull ONNX model files automatically."
        fi

        for m in "${models[@]}"; do
            path="$MODELS_DIR/$m"
            if [[ ! -f "$path" ]] || [[ "$(wc -c < "$path" | tr -d '[:space:]')" -lt 1024 ]]; then
                warn "Model still missing or incomplete: $path (detection pipeline will fail until downloaded)."
            fi
        done
    else
        info "ONNX model files verified in $MODELS_DIR."
    fi
}

ensure_models

# ---------------------------------------------------------------------------
# 4. Python 3.8+ selection & backend virtual environment setup
# ---------------------------------------------------------------------------
select_python() {
    local candidate
    for candidate in python3.10 python3.11 python3.12 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 8) else 1)' 2>/dev/null; then
                command -v "$candidate"
                return 0
            fi
        fi
    done
    return 1
}

detect_jetson_jp_tag() {
    if [[ -f /etc/nv_tegra_release ]] && grep -qE 'R35(\.|[^0-9])' /etc/nv_tegra_release 2>/dev/null; then
        echo "jp5"
    else
        echo "jp6"
    fi
}

detect_jetson_cuda_tag() {
    local jp_tag="${1:-jp6}"
    local ver=""
    if [[ -f /usr/local/cuda/version.json ]]; then
        ver="$(python3 -c 'import json; print(json.load(open("/usr/local/cuda/version.json"))["cuda"]["version"])' 2>/dev/null || true)"
    fi
    if [[ -z "$ver" ]] && command -v nvcc >/dev/null 2>&1; then
        ver="$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
    fi
    case "$ver" in
        12.6*) echo "cu126" ;;
        12.4*) echo "cu124" ;;
        12.2*) echo "cu122" ;;
        11.4*) echo "cu114" ;;
        *)
            if [[ "$jp_tag" == "jp5" ]]; then
                echo "cu114"
            else
                echo "cu126"
            fi
            ;;
    esac
}

probe_venv_imports() {
    "$VENV_PYTHON" - <<'PY' >/dev/null 2>&1
import fastapi
import uvicorn
import cv2
import numpy
from PIL import Image
import docx
import groq
import supervision
import transformers
import sklearn
import sports
import torch
import onnxruntime
from google.protobuf.internal import builder
PY
}

check_gpu_packages() {
    # Sets HAS_TORCH_CUDA and HAS_ORT_GPU (0 or 1)
    HAS_TORCH_CUDA=0
    HAS_ORT_GPU=0
    local out
    out="$("$VENV_PYTHON" - <<'PY' 2>/dev/null || true
tc = 0
og = 0
try:
    import torch
    tc = 1 if torch.cuda.is_available() else 0
except Exception:
    pass
try:
    import onnxruntime as ort
    provs = set(ort.get_available_providers())
    og = 1 if ("CUDAExecutionProvider" in provs or "TensorrtExecutionProvider" in provs) else 0
except Exception:
    pass
print(f"{tc} {og}")
PY
)"
    if [[ -n "$out" ]]; then
        HAS_TORCH_CUDA="$(echo "$out" | awk '{print $1}')"
        HAS_ORT_GPU="$(echo "$out" | awk '{print $2}')"
    fi
}

install_filtered_requirements() {
    local exclude_regex="$1"
    local tmp_req
    tmp_req="$(mktemp)"
    grep -Ev "$exclude_regex" "$REQ_FILE" > "$tmp_req"
    local rc=0
    "$VENV_PYTHON" -m pip install -r "$tmp_req" || rc=$?
    rm -f "$tmp_req"
    return "$rc"
}

is_legacy_python() {
    "$VENV_PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info < (3, 10) else 1)'
}

install_legacy_python_requirements() {
    local skip_gpu="$1"
    info "Python < 3.10 detected; installing only missing dependencies with Python 3.8/3.9-compatible specs (preserving existing Jetson/CUDA packages)..."

    if [[ "$REINSTALL" -eq 1 ]] || ! "$VENV_PYTHON" -c "from google.protobuf.internal import builder" >/dev/null 2>&1; then
        info "Installing protobuf>=4.25.0,<5 into backend/.venv..."
        "$VENV_PYTHON" -m pip install --ignore-installed --no-deps "protobuf>=4.25.0,<5"
    fi

    local missing_output
    missing_output="$("$VENV_PYTHON" - "$skip_gpu" "$REINSTALL" <<'PY'
import importlib
import sys

skip_gpu = sys.argv[1] == "1"
reinstall = sys.argv[2] == "1"

checks = [
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn[standard]"),
    ("multipart", "python-multipart"),
    ("dotenv", "python-dotenv"),
    ("groq", "groq>=0.31.0"),
    ("cv2", "opencv-python"),
    ("numpy", "numpy<2"),
    ("transformers", "transformers"),
    ("sklearn", "scikit-learn"),
    ("more_itertools", "more-itertools"),
    ("tqdm", "tqdm"),
    ("supervision", "supervision"),
    ("PIL", "Pillow"),
    ("sentencepiece", "sentencepiece"),
    ("lxml", "lxml>=4.9.0,<5.4"),
    ("docx", "python-docx>=1.1.0"),
    ("imageio_ffmpeg", "imageio-ffmpeg>=0.5.1"),
    ("pytest", "pytest>=8.0.0"),
]

if not skip_gpu:
    checks.extend([
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("onnxruntime", "onnxruntime"),
    ])

missing = []
for mod_name, spec in checks:
    if reinstall:
        missing.append(spec)
        continue
    try:
        importlib.import_module(mod_name)
    except Exception:
        missing.append(spec)

for spec in missing:
    print(spec)
PY
)"

    local missing_specs=()
    if [[ -n "$missing_output" ]]; then
        while IFS= read -r line; do
            [[ -n "$line" ]] && missing_specs+=("$line")
        done <<< "$missing_output"
    fi

    if [[ "${#missing_specs[@]}" -gt 0 ]]; then
        info "Installing missing packages: ${missing_specs[*]}"
        "$VENV_PYTHON" -m pip install "${missing_specs[@]}"
    else
        info "All Python 3.8/3.9 backend dependencies are already installed."
    fi
}

PYTHON_BIN="$(select_python || true)"
if [[ -z "$PYTHON_BIN" ]]; then
    err "Python 3.8+ not found. Please install python3 and python3-venv and retry."
    exit 1
fi
info "Using Python interpreter: $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"

VENV_CREATED=0
if [[ ! -x "$VENV_PYTHON" ]]; then
    if [[ "$IS_JETSON" -eq 1 ]] && "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info < (3, 10) else 1)' 2>/dev/null; then
        if "$PYTHON_BIN" - <<'PY' >/dev/null 2>&1
has_gpu = False
try:
    import torch
    if torch.cuda.is_available():
        has_gpu = True
except Exception:
    pass
try:
    import onnxruntime as ort
    provs = set(ort.get_available_providers())
    if "CUDAExecutionProvider" in provs or "TensorrtExecutionProvider" in provs:
        has_gpu = True
except Exception:
    pass
raise SystemExit(0 if has_gpu else 1)
PY
        then
            info "JetPack 5 / Python < 3.10 system GPU packages detected; creating venv with --system-site-packages..."
            "$PYTHON_BIN" -m venv --system-site-packages "$VENV_DIR"
        else
            info "Creating backend virtual environment at $VENV_DIR..."
            "$PYTHON_BIN" -m venv "$VENV_DIR"
        fi
    else
        info "Creating backend virtual environment at $VENV_DIR..."
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    fi
    VENV_CREATED=1
fi

REQ_HASH="$(sha256_file "$REQ_FILE")"
INSTALLED_STAMP=""
if [[ -f "$REQ_STAMP" ]]; then
    INSTALLED_STAMP="$(cat "$REQ_STAMP" | tr -d '[:space:]')"
fi

NEED_PY_SETUP=0
if [[ "$VENV_CREATED" -eq 1 || "$REINSTALL" -eq 1 || "$REQ_HASH" != "$INSTALLED_STAMP" ]]; then
    NEED_PY_SETUP=1
elif ! probe_venv_imports; then
    info "Detected missing Python package imports; refreshing backend environment..."
    NEED_PY_SETUP=1
fi

HAS_TORCH_CUDA=0
HAS_ORT_GPU=0
check_gpu_packages

if [[ "$NEED_PY_SETUP" -eq 1 ]]; then
    info "Installing/updating backend Python dependencies..."
    "$VENV_PYTHON" -m pip install --upgrade pip setuptools wheel

    SKIP_GPU_LINES=0
    if [[ "$IS_JETSON" -eq 1 ]]; then
        if [[ "$HAS_TORCH_CUDA" -eq 1 && "$HAS_ORT_GPU" -eq 1 ]]; then
            info "Existing Jetson CUDA PyTorch and GPU ONNX Runtime detected — preserving them."
            SKIP_GPU_LINES=1
        else
            JP_TAG="$(detect_jetson_jp_tag)"
            CUDA_TAG="$(detect_jetson_cuda_tag "$JP_TAG")"
            JETSON_INDEX="${JETSON_WHEEL_INDEX:-https://pypi.jetson-ai-lab.io/${JP_TAG}/${CUDA_TAG}}"
            info "Installing Jetson GPU wheels (torch, torchvision, onnxruntime-gpu) from $JETSON_INDEX..."
            if "$VENV_PYTHON" -m pip install torch torchvision onnxruntime-gpu \
                --index-url "$JETSON_INDEX" \
                --extra-index-url https://pypi.org/simple; then
                info "Jetson GPU wheels installed."
                if "$VENV_PYTHON" -c "import torch, torchvision, onnxruntime" >/dev/null 2>&1; then
                    SKIP_GPU_LINES=1
                fi
            else
                warn "Failed to install Jetson GPU wheels from $JETSON_INDEX."
                warn "Falling back to standard PyPI wheels (you can re-run with JETSON_WHEEL_INDEX=<url> ./start.sh --reinstall)."
                "$VENV_PYTHON" -m pip install "torch>=2.6.0,<3" "torchvision>=0.21.0,<1" "onnxruntime>=1.20,<2" || warn "Fallback torch/onnxruntime install encountered errors."
                if "$VENV_PYTHON" -c "import torch, torchvision, onnxruntime" >/dev/null 2>&1; then
                    SKIP_GPU_LINES=1
                fi
            fi
        fi

        if [[ "$SKIP_GPU_LINES" -eq 1 ]]; then
            if is_legacy_python; then
                install_legacy_python_requirements 1
            elif ! install_filtered_requirements '^(torch|torchvision|onnxruntime)([<>=!~ ]|$)'; then
                if [[ "$IS_ARM64" -eq 1 ]]; then
                    warn "Requirements install failed on ARM64 (often umap-learn/llvmlite). Retrying without umap-learn (Jetson uses PCA by default)..."
                    install_filtered_requirements '^(torch|torchvision|onnxruntime|umap-learn)([<>=!~ ]|$)'
                else
                    exit 1
                fi
            fi
        else
            if is_legacy_python; then
                install_legacy_python_requirements 0
            else
                "$VENV_PYTHON" -m pip install -r "$REQ_FILE"
            fi
        fi
    else
        if is_legacy_python; then
            install_legacy_python_requirements "$HAS_TORCH_CUDA"
        elif [[ "$HAS_TORCH_CUDA" -eq 1 && "$HAS_ORT_GPU" -eq 1 ]]; then
            info "Existing CUDA PyTorch and GPU ONNX Runtime detected — preserving them."
            install_filtered_requirements '^(torch|torchvision|onnxruntime)([<>=!~ ]|$)'
        elif [[ "$HAS_TORCH_CUDA" -eq 1 ]]; then
            info "Existing CUDA PyTorch detected — preserving torch/torchvision."
            install_filtered_requirements '^(torch|torchvision)([<>=!~ ]|$)'
        else
            "$VENV_PYTHON" -m pip install -r "$REQ_FILE"
        fi
    fi

    # Install pinned Roboflow sports helper package without altering pinned versions
    if ! "$VENV_PYTHON" -c "import sports" >/dev/null 2>&1; then
        info "Installing pinned Roboflow sports package (--no-deps)..."
        "$VENV_PYTHON" -m pip install --no-deps "$SPORTS_PKG"
    fi

    # Explicit full import verification before stamping setup complete
    probe_venv_imports || {
        err "One or more required backend Python packages failed to import; not marking setup complete."
        exit 1
    }

    check_gpu_packages
    info "Running GPU / ONNX Runtime provider diagnostics..."
    "$VENV_PYTHON" "$BACKEND_DIR/scripts/check_gpu.py" || warn "check_gpu.py returned a non-zero exit code."

    echo "$REQ_HASH" > "$REQ_STAMP"
    info "Backend setup complete."
else
    info "Backend virtual environment is up to date."
fi

# ---------------------------------------------------------------------------
# 5. First-start backend/.env bootstrap (never overwrites existing file)
# ---------------------------------------------------------------------------
if [[ ! -f "$ENV_FILE" ]]; then
    DEFAULT_DEVICE="auto"
    if [[ "$HAS_TORCH_CUDA" -eq 1 && "$HAS_ORT_GPU" -eq 1 ]]; then
        DEFAULT_DEVICE="cuda"
    fi
    info "Creating default backend/.env (VISION_DEVICE=${DEFAULT_DEVICE})..."
    cat > "$ENV_FILE" <<EOF
# Auto-generated by start.sh on first start
VISION_DEVICE=${DEFAULT_DEVICE}
TEAM_REDUCER=auto
ORT_CUDNN_CONV_ALGO_SEARCH=HEURISTIC
GENERATE_ANNOTATED_VIDEOS=false
SAMPLE_FPS=10
MAX_CLIP_SECONDS=10800
# Optional: enable Groq LLM commentary in Coach Chat and Match Reports
# GROQ_API_KEY=
EOF
fi

# ---------------------------------------------------------------------------
# 6. Node.js 18+ / npm auto-setup & frontend dependencies
# ---------------------------------------------------------------------------
load_node_paths() {
    set +eu
    if [[ -s "${NVM_DIR:-$HOME/.nvm}/nvm.sh" ]]; then
        # shellcheck disable=SC1091
        source "${NVM_DIR:-$HOME/.nvm}/nvm.sh"
    fi
    local candidate
    for candidate in "$HOME/.volta/bin" "$HOME/.fnm" "$HOME/.asdf/shims" "/usr/local/bin"; do
        if [[ -d "$candidate" ]]; then
            PATH="$candidate:$PATH"
        fi
    done
    export PATH
    set -euo pipefail
}

node_major_version() {
    if ! command -v node >/dev/null 2>&1; then
        echo 0
        return
    fi
    node -p 'parseInt(process.versions.node.split(".")[0], 10)' 2>/dev/null || echo 0
}

node_version_ok() {
    if ! command -v node >/dev/null 2>&1; then
        return 1
    fi
    node -e 'const [maj,min]=process.versions.node.split(".").map(Number); process.exit((maj===20&&min>=19)||(maj===22&&min>=12)||maj>22?0:1)' >/dev/null 2>&1
}

install_node_lts() {
    info "Installing Node.js 20 LTS..."
    if command -v curl >/dev/null 2>&1; then
        set +eu
        curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
        export NVM_DIR="${NVM_DIR:-$HOME/.nvm}"
        if [[ -s "$NVM_DIR/nvm.sh" ]]; then
            # shellcheck disable=SC1091
            source "$NVM_DIR/nvm.sh"
            nvm install 20 && nvm use 20 && nvm alias default 20
        fi
        set -euo pipefail
        load_node_paths
    fi

    if command -v npm >/dev/null 2>&1 && node_version_ok; then
        info "Node.js $(node --version) installed via nvm."
        return 0
    fi

    if command -v apt-get >/dev/null 2>&1 && command -v curl >/dev/null 2>&1; then
        if [[ "$(id -u)" -eq 0 ]]; then
            curl -fsSL https://deb.nodesource.com/setup_20.x | bash - && apt-get install -y nodejs
        elif command -v sudo >/dev/null 2>&1; then
            curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash - && sudo apt-get install -y nodejs
        fi
        load_node_paths
    fi
}

load_node_paths
if ! command -v npm >/dev/null 2>&1 || ! node_version_ok; then
    warn "npm not found or Node.js version unsupported for Vite 8 (need ^20.19.0 or >=22.12.0; found $(node -v 2>/dev/null || echo 'none')). Attempting automatic Node.js 20 LTS install..."
    install_node_lts
fi

if ! command -v npm >/dev/null 2>&1 || ! node_version_ok; then
    err "Node.js ^20.19.0 or >=22.12.0 and npm are required for Vite 8 (found $(node -v 2>/dev/null || echo 'none')). Please install Node.js 20.19+ or 22.12+ LTS and retry."
    exit 1
fi
info "Using Node.js $(node --version) and npm $(npm --version)."

if [[ -f "$FRONTEND_DIR/package-lock.json" ]]; then
    NPM_HASH="$(sha256_file "$FRONTEND_DIR/package-lock.json")"
else
    NPM_HASH="$(sha256_file "$FRONTEND_DIR/package.json")"
fi
NPM_INSTALLED_STAMP=""
if [[ -f "$NPM_STAMP" ]]; then
    NPM_INSTALLED_STAMP="$(cat "$NPM_STAMP" | tr -d '[:space:]')"
fi

if [[ ! -d "$FRONTEND_DIR/node_modules" || "$REINSTALL" -eq 1 || "$NPM_HASH" != "$NPM_INSTALLED_STAMP" ]]; then
    info "Installing frontend dependencies..."
    if [[ -f "$FRONTEND_DIR/package-lock.json" ]]; then
        (cd "$FRONTEND_DIR" && (npm ci || (warn "npm ci failed; retrying with npm install..." && npm install)))
    else
        (cd "$FRONTEND_DIR" && npm install)
    fi
    mkdir -p "$FRONTEND_DIR/node_modules"
    echo "$NPM_HASH" > "$NPM_STAMP"
    info "Frontend dependencies installed."
else
    info "Frontend node_modules is up to date."
fi

# ---------------------------------------------------------------------------
# 7. Exit early if --setup-only
# ---------------------------------------------------------------------------
if [[ "$SETUP_ONLY" -eq 1 ]]; then
    echo ""
    info "Setup complete (--setup-only). Start the app anytime with: ./start.sh"
    exit 0
fi

# ---------------------------------------------------------------------------
# 8. Launch Backend & Frontend servers
# ---------------------------------------------------------------------------
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"

BACKEND_PID=""
FRONTEND_PID=""
CLEANED_UP=0

cleanup() {
    if [[ "$CLEANED_UP" -eq 1 ]]; then
        return
    fi
    CLEANED_UP=1
    echo ""
    echo "Stopping servers..."
    for pid in "$FRONTEND_PID" "$BACKEND_PID"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            pkill -P "$pid" 2>/dev/null || true
            kill "$pid" 2>/dev/null || true
        fi
    done
    wait 2>/dev/null || true
}

trap cleanup INT TERM EXIT

UVICORN_ARGS=(--host "$BACKEND_HOST" --port "$BACKEND_PORT")
if [[ "${UVICORN_RELOAD:-0}" == "1" ]]; then
    UVICORN_ARGS=(--reload "${UVICORN_ARGS[@]}")
fi

echo "Starting Backend API (http://${BACKEND_HOST}:${BACKEND_PORT})..."
(
    cd "$BACKEND_DIR"
    exec "$VENV_PYTHON" -m uvicorn app.main:app "${UVICORN_ARGS[@]}"
) &
BACKEND_PID=$!

echo "Starting Frontend UI (http://localhost:5173)..."
(
    cd "$FRONTEND_DIR"
    exec env VITE_API_PORT="$BACKEND_PORT" npm run dev
) &
FRONTEND_PID=$!

echo "Waiting for servers to initialize..."
sleep 3

if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    err "Backend API failed to start. Check the output above."
    exit 1
fi

if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    err "Frontend UI failed to start. Check the output above."
    exit 1
fi

if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    if command -v xdg-open >/dev/null 2>&1; then
        xdg-open "http://localhost:5173" >/dev/null 2>&1 &
    elif command -v open >/dev/null 2>&1; then
        open "http://localhost:5173" >/dev/null 2>&1 &
    fi
fi

echo ""
echo "Both servers are running:"
echo "  - Frontend Dashboard : http://localhost:5173"
echo "  - Backend API Docs   : http://${BACKEND_HOST}:${BACKEND_PORT}/docs"
echo ""
echo "Press Ctrl+C to stop both servers."

wait "$BACKEND_PID" "$FRONTEND_PID"
