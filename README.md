# PitchIQ Pro — Intelligent Football Tactical Analytics Assistant

PitchIQ Pro turns raw football (soccer) match footage into an interactive coaching dashboard, AI tactical chat assistant, and downloadable Word (`.docx`) match report — running **100% locally** on your machine using bundled YOLOv8 ONNX vision models.

> **Deep-Dive Coaching & Metrics Guide**: For a detailed explanation of every tactical metric, pitch visualization, heatmap, and coaching workflow, see [README_MATCH_ANALYSIS.md](README_MATCH_ANALYSIS.md).

---

## What This Project Does

When you upload a short clip or a full match recording (up to **3 hours**, with no application file-size limit):

1. **Local Computer Vision (No Roboflow API Key Needed)**
   - **Player, Goalkeeper, Referee & Ball Detection**: Runs locally via `backend/models/player_detection_model.onnx` (`1280×1280`).
   - **32-Keypoint Pitch Detection & Homography**: Maps camera coordinates onto a standard 2D tactical pitch via `backend/models/field_detection_model.onnx` (`640×640`).
2. **Automatic Team Separation**
   - Groups players into two teams from jersey appearance using **SigLIP** vision embeddings + dimensionality reduction (**PCA** on ARM64/Jetson, **UMAP** on x86/Windows) + **K-Means**, accelerated by a conservative Lab jersey-color fast path.
3. **5-Tab Interactive Tactical Dashboard (`http://localhost:5173`)**
   - **Overview**: Match summary, 2D pitch scrubber replay, team centroid timelines, and ball progression.
   - **Player Analysis**: Per-player heatmaps, movement/workload proxies, possession involvement, and isolated track replay.
   - **Tactical Analysis**: Team compactness, defensive/attacking line heights, 12×7 spatial zone heatmaps, and territorial control.
   - **Transitions & Events**: Progressive carries, pass networks/chains, turnovers, and possession phases.
   - **Key Moments**: Automatically detected high-impact moments with 2D spatial snapshots and geometric pass options.
4. **AI Coach Chat & Automated `.docx` Match Report**
   - Ask natural-language tactical questions in **Coach Chat** or generate a **Full Match Tactical Report (`.docx`)** complete with rendered 2D pitch diagrams.
   - Uses **Groq LLM** when `GROQ_API_KEY` is configured in `backend/.env`, and automatically falls back to grounded deterministic coaching summaries when offline or without an API key.

---

## Project Structure

```text
Football-AI/
├── start.sh                         # One-command auto-installer & launcher (Linux / Jetson / macOS)
├── start.bat                        # One-click auto-installer & launcher (Windows)
├── README.md                        # Setup, platform guide, and configuration reference
├── README_MATCH_ANALYSIS.md         # Coaching & tactical analytics documentation
├── backend/
│   ├── app/                         # FastAPI server, ONNX/TensorRT pipeline, analytics, chat & DOCX reports
│   ├── models/                      # Local YOLOv8 ONNX models (Git LFS) + trt_cache/ (Jetson TensorRT cache)
│   ├── scripts/
│   │   ├── check_gpu.py             # Verifies PyTorch CUDA & ONNX Runtime GPU providers
│   │   └── setup_gpu_windows.ps1    # Installs CUDA PyTorch + ONNX Runtime GPU on Windows
│   ├── apply_full_match_profile.py  # Applies balanced full-match defaults to backend/.env
│   └── requirements.txt             # Python dependencies (Python 3.10+ pins; start.sh adapts for Python 3.8+)
├── frontend/                        # React + Vite tactical dashboard UI
└── storage/                         # Local SQLite job database + per-match JSON & DOCX outputs
```

---

## Step 0 — Clone the Repo & Verify the Two ONNX Model Files (All Platforms)

The two vision models in `backend/models/` are stored with **Git LFS** and are **~273 MB** and **~279 MB**:
- `backend/models/player_detection_model.onnx`
- `backend/models/field_detection_model.onnx`

> **Important**: If you downloaded a GitHub ZIP or cloned without Git LFS installed, those two files will only be **~130 bytes** (tiny text pointer files) and model loading will fail.

To pull the real model files with Git LFS:

```bash
git lfs install
git lfs pull
```

*(On Linux and NVIDIA Jetson, `./start.sh` automatically installs `git-lfs` and pulls the models if it detects missing or 130-byte pointer files.)*

---

## Running on Linux or NVIDIA Jetson (Automatic Setup via `./start.sh`)

On Ubuntu/Debian Linux and **NVIDIA Jetson** (e.g., Jetson Orin on JetPack 5 / Ubuntu 20.04 or JetPack 6 / Ubuntu 22.04), you do **not** need to install dependencies manually.

From the project root, simply run:

```bash
chmod +x start.sh
./start.sh
```

### What `./start.sh` does automatically
1. **Detects your hardware**: Checks whether you are on standard Linux or an **NVIDIA Jetson** (`aarch64` / L4T Tegra).
2. **Installs missing system packages (`apt-get`)**: Ensures `python3-venv`, `python3-dev`, `build-essential`, `libopenblas-dev`, `ffmpeg`, `libxml2-dev`, `libxslt1-dev`, `libjpeg-dev`, `libpng-dev`, `libfreetype6-dev`, `fonts-dejavu-core`, and `git-lfs` are installed (prompts for `sudo` password only if packages are missing).
3. **Verifies ONNX models**: Checks that both `.onnx` files in `backend/models/` are full binaries (runs `git lfs pull` if needed).
4. **Creates & configures `backend/.venv` smartly**:
   - **Preserves Jetson GPU packages**: If your environment already has working Jetson CUDA PyTorch and GPU ONNX Runtime (`TensorrtExecutionProvider` / `CUDAExecutionProvider`), `start.sh` keeps them intact instead of overwriting them with CPU wheels from PyPI.
   - **Installs Jetson GPU wheels if missing**: On Jetson without GPU wheels, attempts to install `torch`, `torchvision`, and `onnxruntime-gpu` from the Jetson AI Lab wheel index (customizable via `JETSON_WHEEL_INDEX`).
   - **Supports both Python 3.10+ and Python 3.8/3.9 (JetPack 5)**: If Python `< 3.10` is detected (such as Ubuntu 20.04 / JetPack 5's Python 3.8), `start.sh` automatically installs Python 3.8-compatible package versions (including `lxml<5.4` and `protobuf 4.25.x` inside `.venv`), skips `umap-learn` on ARM64 (Jetson uses fast `PCA` by default), and installs `roboflow/sports` (`--no-deps`) + `python-docx`.
5. **Creates `backend/.env` on first run**: Generates sensible defaults (`VISION_DEVICE=cuda` when GPU is ready) without ever overwriting an existing `.env`.
6. **Sets up Node.js 20.19+ / 22.12+ & Frontend**: Locates `node`/`npm` (from `PATH`, `nvm`, `volta`, `fnm`, `asdf`, or `/usr/local/bin`), auto-installs **Node.js 20 LTS** if missing or incompatible with Vite 8 (`^20.19.0 || >=22.12.0`), and runs `npm ci` in `frontend/` whenever dependencies change.
7. **Launches both servers**:
   - Frontend Dashboard: `http://localhost:5173`
   - Backend API & Swagger Docs: `http://127.0.0.1:8000/docs`
   - Press **`Ctrl+C`** once to stop both servers cleanly.

### Useful `./start.sh` options
```bash
./start.sh --setup-only              # Install & verify everything, run GPU check, then exit
./start.sh --reinstall               # Force re-check/re-install of Python and Node packages
BACKEND_HOST=0.0.0.0 ./start.sh      # Expose backend on your local network (for viewing from another device)
```

### NVIDIA Jetson Performance & Setup Checklist
To get the best speed on **Jetson Orin**:

1. **Enable Maximum Power & Lock Clocks** (prevents CPU cores from dropping to idle frequencies between video frames):
   ```bash
   sudo nvpmodel -m 0
   sudo jetson_clocks
   ```
2. **Understand TensorRT FP16 vs. CUDA Mode (`VISION_TENSORRT` in `backend/.env`)**:
   - **Fastest inference (`VISION_TENSORRT=true`)**: Uses Jetson's FP16 Tensor Cores and caches compiled `.engine` files in `backend/models/trt_cache/`.
     - *First-run heads-up*: The **very first time** TensorRT compiles the two ~275 MB models, it stays at `Loading models (2%)` for **10–30+ minutes** and prints many harmless `[W:onnxruntime:...]` TensorRT warnings. Once finished, the `.engine` files are saved in `backend/models/trt_cache/`, and **every future run loads in ~2–5 seconds** and runs **5–8× faster**.
   - **Instant startup without waiting for first TensorRT build (`VISION_TENSORRT=false`)**: Runs immediately on `CUDAExecutionProvider` (~5s startup), at slower per-frame detection speed. You can use `VISION_TENSORRT=false` while pre-building the TensorRT cache in the background, then flip back to `VISION_TENSORRT=true`.
3. **Recommended `backend/.env` values for Jetson Orin (32 GB / 64 GB)**:
   ```env
   VISION_DEVICE=cuda
   VISION_TENSORRT=true
   VISION_TENSORRT_FP16=true
   ORT_CUDNN_CONV_ALGO_SEARCH=HEURISTIC
   TEAM_REDUCER=auto
   TEAM_EMBEDDING_BATCH_SIZE=64
   TEAM_PREDICTION_BATCH_SIZE=64
   TEAM_PREDICTION_FLUSH_INTERVAL_FRAMES=32
   ```
4. **JetPack 5 vs. JetPack 6 GPU Wheels**:
   - If creating a brand-new `.venv` on **JetPack 5 (L4T R35 / Python 3.8)** where PyTorch or `onnxruntime-gpu` was installed at the system level, create the venv with `--system-site-packages` (`python3 -m venv --system-site-packages backend/.venv`) before running `./start.sh`, or install the NVIDIA wheels matching your exact L4T/JetPack release.

---

## Running on Windows (Automatic Setup via `start.bat`)

On Windows 10 / Windows 11, use **`start.bat`** (do not run `start.sh` on Windows, and do not run `start.bat` on Linux).

### 1. One-time Windows Prerequisites
Install these tools first if you don't already have them:
- **Python 3.10, 3.11, or 3.12** (**Python 3.12 recommended** — avoid Python 3.14, as several ML wheels do not exist for it yet). Check **"Add Python to PATH"** in the installer.
- **Node.js 20.19+ LTS or 22.12+ LTS** from [nodejs.org](https://nodejs.org/) (includes `npm`; required by Vite 8).
- **Git + Git LFS** from [git-scm.com](https://git-scm.com/) so `backend\models\*.onnx` are full ~275 MB files and the pinned `roboflow/sports` package can be installed.
- *(For NVIDIA GPUs)* An up-to-date **NVIDIA GPU Driver** (`nvidia-smi` should work in PowerShell).

### 2. Start the App with `start.bat`
Double-click **`start.bat`** in File Explorer, or run from Command Prompt / PowerShell:

```bat
start.bat
```

### What `start.bat` does automatically
1. Verifies both ONNX model files in `backend\models\` are full ~275 MB binaries (runs `git lfs pull` automatically if pointer files are detected).
2. Finds a compatible Python (`3.12` → `3.11` → `3.10` → `3.8+`) and creates `backend\.venv`.
3. Detects NVIDIA GPUs via `nvidia-smi`, installs CUDA PyTorch (`cu126`) + `onnxruntime-gpu` automatically (preserving existing GPU packages and falling back safely to CPU if needed), installs pinned `backend\requirements.txt` and `roboflow/sports` (`--no-deps`), and verifies all core imports.
4. Runs `backend\scripts\check_gpu.py` to display your active CPU/GPU providers.
5. Creates a default `backend\.env` if you don't have one yet (`VISION_DEVICE=cuda` when GPU is ready).
6. Checks Node.js version (`^20.19.0 || >=22.12.0`) and runs `npm ci` in `frontend\` if `node_modules` is missing or `package-lock.json` changed.
7. Opens **two command windows** (`PitchIQ Pro - Backend API` on port `8000` and `PitchIQ Pro - Frontend UI` on port `5173`, passing `VITE_API_PORT`) and opens `http://localhost:5173` in your default browser.
   - To stop the app on Windows, close those two terminal windows (or press `Ctrl+C` in each).

Useful flags on Windows:
```bat
start.bat --setup-only
start.bat --reinstall
start.bat --no-browser
```

### 3. NVIDIA GPU Acceleration on Windows (Automatic, Plus Manual Script)
`start.bat` automatically detects an NVIDIA GPU via `nvidia-smi` and installs CUDA-enabled PyTorch (`cu126`) and `onnxruntime-gpu==1.26.0` (CUDA 12.x compatible) into `backend\.venv` on first setup (no separate system-wide CUDA Toolkit required — PyTorch's bundled CUDA/cuDNN DLLs are registered automatically).

If you ever want to manually re-install or repair the Windows GPU wheels:

1. Close any running backend window, open **PowerShell** in the project root, and run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\backend\scripts\setup_gpu_windows.ps1 -InstallOnnxRuntimeGpu
   ```
   This installs CUDA-enabled PyTorch (`cu126`) and `onnxruntime-gpu==1.26.0`, then verifies `CUDAExecutionProvider`.
3. In `backend\.env`, make sure you have:
   ```env
   VISION_DEVICE=cuda
   VISION_TENSORRT=false
   ```
   *(Windows uses `CUDAExecutionProvider` directly rather than TensorRT.)*
4. **Laptops with small VRAM (2 GB – 4 GB, e.g., MX450 / RTX 3050)**:
   - Keep `TEAM_EMBEDDING_BATCH_SIZE=4` (or `8`) in `backend\.env` so SigLIP does not run out of VRAM, or apply the balanced profile:
     ```powershell
     cd backend
     .\.venv\Scripts\python.exe .\apply_full_match_profile.py
     ```
5. Verify anytime with:
   ```powershell
   .\backend\.venv\Scripts\python.exe .\backend\scripts\check_gpu.py
   ```

---

## Manual Installation (Without `start.sh` or `start.bat`)

If you prefer to set up and run the backend and frontend manually in two terminals:

### 1. Backend Setup
```bash
cd backend

# Create & activate virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# Upgrade pip & install dependencies
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install --no-deps "git+https://github.com/roboflow/sports.git@8bf418a1e493325ea39edebc67f3f53cee5f2de0"

# (Windows NVIDIA GPU only) Run scripts/setup_gpu_windows.ps1 -InstallOnnxRuntimeGpu

# Start the FastAPI backend
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup (in a second terminal)
```bash
cd frontend
npm install
npm run dev
```
Then open **`http://localhost:5173`** in your browser.

---

## Key `backend/.env` Settings Explained

`start.sh` and `start.bat` create `backend/.env` automatically on first run. You can customize it anytime (restart the backend after editing):

| Setting | Default | What It Controls |
| :--- | :--- | :--- |
| `VISION_DEVICE` | `cuda` (if GPU found) or `auto` | `cuda` forces GPU and fails fast if CUDA/TensorRT is unavailable; `auto` falls back to CPU; `cpu` forces CPU. |
| `VISION_TENSORRT` | `true` on Linux/Jetson, `false` on Windows | Enables `TensorrtExecutionProvider` (FP16 cached engines in `backend/models/trt_cache/`). |
| `GROQ_API_KEY` | *(empty)* | Optional Groq API key enabling LLM responses in **Coach Chat** and richer narratives in **`.docx` Match Reports**. Works offline without it using metrics-based fallback. |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model ID used when `GROQ_API_KEY` is provided. |
| `SAMPLE_FPS` / `LONG_MATCH_SAMPLE_FPS` | `10` | Target frames per second analyzed from the video (minimum enforced in pipeline is 10 FPS unless customized). |
| `MAX_CLIP_SECONDS` | `10800` | Maximum allowed video duration in seconds (`10800` = 3 hours). |
| `TEAM_EMBEDDING_BATCH_SIZE` | `4`–`64` | Batch size for SigLIP jersey embeddings (`4`–`8` for 2–4 GB laptop GPUs; `32`–`64` for Jetson Orin / desktop GPUs). |
| `TEAM_REDUCER` | `auto` | Dimensionality reducer for team clustering (`auto` selects `PCA` on ARM64/Jetson and `UMAP` on x86/Windows). |
| `GENERATE_ANNOTATED_VIDEOS` | `false` | Keep `false` for fast JSON + interactive 2D dashboard analysis. Set `true` to also render annotated MP4 video overlays (requires `ffmpeg` and significantly increases processing time). |

---

## Troubleshooting Common Issues

- **Error loading ONNX model / invalid protobuf / file is ~130 bytes**
  - Your `.onnx` files are still Git LFS pointers. Run `git lfs install && git lfs pull` and confirm both files in `backend/models/` are ~270+ MB.
- **Stuck at `Loading models (2%)` with lots of `[W:onnxruntime:...]` warnings on Jetson**
  - TensorRT is doing its **one-time FP16 engine compilation**. Wait for `backend/models/trt_cache/` to populate (subsequent runs take ~2–5s), or set `VISION_TENSORRT=false` in `backend/.env` and restart to run on standard CUDA right away.
- **`ImportError: cannot import name 'builder' from 'google.protobuf.internal'` (Ubuntu 20.04 / JetPack 5)**
  - Occurs when a `--system-site-packages` venv picks up Ubuntu's old system `protobuf 3.6.1`. Running `./start.sh` fixes this automatically, or run:
    `backend/.venv/bin/python -m pip install --ignore-installed --no-deps "protobuf>=4.25.0,<5"`.
- **CUDA Out-of-Memory on a Windows laptop**
  - Lower `TEAM_EMBEDDING_BATCH_SIZE=4` and `TEAM_PREDICTION_BATCH_SIZE=16` in `backend/.env`, close other GPU apps, or set `VISION_DEVICE=auto`.
- **`start.bat` fails on Linux / `start.sh` fails on Windows**
  - Use `./start.sh` on Linux / Jetson / macOS, and `start.bat` on Windows.

---

## Important Limitations

- Tracking and event numbers depend on broadcast camera angle, cuts, zoom level, and player occlusions. High unique track counts over a long match typically reflect track fragmentation across camera cuts or occlusions rather than distinct players; true identity-switch metrics require labeled ground truth.
- Passes, possession %, carries, pressing intensity, physical distance/speed proxies, and tactical zones are geometric estimates derived from detected coordinates and homography — validate pitch calibration on a short clip before treating physical figures as ground truth.
