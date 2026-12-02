#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
VENV_PYTHON="$BACKEND_DIR/.venv/bin/python"

if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "[ERROR] Backend virtual environment not found at:"
    echo "        $VENV_PYTHON"
    echo "Please create it and install backend/requirements.txt first."
    exit 1
fi

# Ensure npm is available (also checks common Linux Node version managers)
if ! command -v npm >/dev/null 2>&1; then
    set +eu
    if [[ -s "${NVM_DIR:-$HOME/.nvm}/nvm.sh" ]]; then
        # shellcheck disable=SC1091
        source "${NVM_DIR:-$HOME/.nvm}/nvm.sh"
    fi
    for candidate in "$HOME/.volta/bin" "$HOME/.fnm" "$HOME/.asdf/shims" "/usr/local/bin"; do
        if [[ -d "$candidate" ]]; then
            PATH="$candidate:$PATH"
        fi
    done
    export PATH
    set -euo pipefail
fi

if ! command -v npm >/dev/null 2>&1; then
    echo "[ERROR] npm was not found in PATH."
    echo "Please install Node.js / npm (or load your nvm environment) and try again."
    exit 1
fi

if [[ ! -d "$FRONTEND_DIR/node_modules" ]]; then
    echo "[INFO] Installing frontend dependencies..."
    (cd "$FRONTEND_DIR" && npm install)
fi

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

echo "Starting Backend API (http://127.0.0.1:8000)..."
(
    cd "$BACKEND_DIR"
    exec "$VENV_PYTHON" -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
) &
BACKEND_PID=$!

echo "Starting Frontend UI (http://localhost:5173)..."
(
    cd "$FRONTEND_DIR"
    exec npm run dev
) &
FRONTEND_PID=$!

echo "Waiting for servers to initialize..."
sleep 3

if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "[ERROR] Backend API failed to start. Check the output above."
    exit 1
fi

if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    echo "[ERROR] Frontend UI failed to start. Check the output above."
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
echo "  - Backend API Docs   : http://127.0.0.1:8000/docs"
echo ""
echo "Press Ctrl+C to stop both servers."

wait "$BACKEND_PID" "$FRONTEND_PID"
