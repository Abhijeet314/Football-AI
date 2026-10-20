param(
  [switch]$InstallOnnxRuntimeGpu
)
$ErrorActionPreference = 'Stop'
$BackendDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$PythonExe = Join-Path $BackendDir '.venv\Scripts\python.exe'
if (!(Test-Path $PythonExe)) {
  throw "Couldn't find $PythonExe. Create the backend virtual environment first: python -m venv .venv"
}

Write-Host 'Checking NVIDIA driver...' -ForegroundColor Cyan
try { nvidia-smi } catch { Write-Host 'nvidia-smi was not found. Install/update the NVIDIA driver first.' -ForegroundColor Yellow }

Write-Host 'Installing CUDA-enabled PyTorch from the official CUDA 12.6 wheel index...' -ForegroundColor Cyan
& $PythonExe -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) { throw 'PyTorch CUDA install failed. Use https://pytorch.org/get-started/locally/ to select a compatible Windows/Pip/CUDA wheel for your driver.' }

if ($InstallOnnxRuntimeGpu) {
  Write-Host 'Replacing CPU ONNX Runtime with CUDA-capable ONNX Runtime 1.21.1...' -ForegroundColor Yellow
  Write-Host 'This optional step can affect Roboflow inference dependency compatibility. If pip check reports conflicts, restore the dependency version required by your inference package.' -ForegroundColor Yellow
  & $PythonExe -m pip uninstall -y onnxruntime
  if ($LASTEXITCODE -ne 0) { throw 'Could not uninstall CPU ONNX Runtime.' }
  & $PythonExe -m pip install onnxruntime-gpu==1.21.1
  if ($LASTEXITCODE -ne 0) { throw 'ONNX Runtime GPU installation failed. Check the official ONNX Runtime CUDA/cuDNN compatibility matrix.' }
}

Write-Host 'Checking PyTorch CUDA support...' -ForegroundColor Cyan
& $PythonExe -c "import torch; print('torch:',torch.__version__); print('cuda available:',torch.cuda.is_available()); print('cuda runtime:',torch.version.cuda); print('gpu:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE')"
if ($LASTEXITCODE -ne 0) { throw 'Unable to import PyTorch after installation.' }

Write-Host 'Checking ONNX Runtime providers...' -ForegroundColor Cyan
& $PythonExe -c "import importlib.util; s=importlib.util.find_spec('onnxruntime'); print('onnxruntime installed:',bool(s)); import onnxruntime as ort; print('providers:',ort.get_available_providers()) if s else print('ONNX Runtime provider not present; this may be okay for a non-ONNX model backend')"
Write-Host 'Next: set VISION_DEVICE=auto in backend/.env, then run: python scripts/check_gpu.py' -ForegroundColor Green
Write-Host 'GPU visibility does not prove every model uses CUDA. Check each job\x27s runtime diagnostics and compare its measured detector latency.' -ForegroundColor Yellow
