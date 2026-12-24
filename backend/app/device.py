"""Hardware/runtime diagnostics and device selection for local inference."""
from __future__ import annotations
import os
import platform
from functools import lru_cache


_DLL_DIR_HANDLES = []
_WINDOWS_DLLS_PREPARED = False


def prepare_windows_cuda_dlls() -> None:
    """Register PyTorch/NVIDIA pip-package DLL directories on Windows so ONNX Runtime finds CUDA/cuDNN."""
    global _WINDOWS_DLLS_PREPARED
    if platform.system() != "Windows" or _WINDOWS_DLLS_PREPARED:
        return
    _WINDOWS_DLLS_PREPARED = True
    try:
        from pathlib import Path
        import site
        import sys
    except Exception:
        return

    candidate_dirs = []
    try:
        import torch
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            candidate_dirs.append(torch_lib)
    except Exception:
        pass

    search_roots = []
    try:
        search_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        search_roots.append(str(Path(sys.prefix) / "Lib" / "site-packages"))
    except Exception:
        pass

    seen_roots = set()
    for root in search_roots:
        if not root or root in seen_roots:
            continue
        seen_roots.add(root)
        nvidia_dir = Path(root) / "nvidia"
        if nvidia_dir.is_dir():
            for sub in nvidia_dir.iterdir():
                if not sub.is_dir():
                    continue
                for leaf in ("bin", "lib"):
                    d = sub / leaf
                    if d.is_dir():
                        candidate_dirs.append(d)

    path_entries = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    path_set = {p.lower() for p in path_entries}
    for d in candidate_dirs:
        ds = str(d)
        if ds.lower() not in path_set:
            path_entries.insert(0, ds)
            path_set.add(ds.lower())
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(ds))
            except OSError:
                pass
    os.environ["PATH"] = os.pathsep.join(path_entries)

    try:
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
    except Exception:
        pass


@lru_cache(maxsize=1)
def _prewarm_umap_before_cuda() -> None:
    """Only pre-warm UMAP if explicitly requested via TEAM_REDUCER=umap on aarch64."""
    if platform.machine().lower() not in {"aarch64", "arm64"}:
        return
    if os.getenv("TEAM_REDUCER", "auto").strip().lower() != "umap":
        return
    try:
        import numpy as np
        import umap

        rng = np.random.default_rng(0)
        for dtype in (np.float32, np.float64):
            reducer = umap.UMAP(n_components=3, n_neighbors=10)
            reducer.fit_transform(rng.standard_normal((32, 16)).astype(dtype))
            reducer.transform(rng.standard_normal((8, 16)).astype(dtype))
    except Exception as exc:
        print(f"UMAP pre-warm skipped: {exc}")


@lru_cache(maxsize=1)
def configure_vision_device() -> dict:
    """Select CUDA when available and report ONNX Runtime execution providers."""
    _prewarm_umap_before_cuda()
    requested = os.getenv("VISION_DEVICE", "auto").strip().lower() or "auto"
    torch_available = False
    cuda_version = None
    gpu_name = None
    gpu_memory_total_mb = None
    gpu_memory_reserved_mb = None
    torch_error = None
    try:
        import torch
        torch_available = bool(torch.cuda.is_available())
        cuda_version = getattr(torch.version, "cuda", None)
        if torch_available:
            gpu_name = torch.cuda.get_device_name(0)
            try:
                props = torch.cuda.get_device_properties(0)
                gpu_memory_total_mb = round(float(props.total_memory) / (1024**2), 1)
                gpu_memory_reserved_mb = round(float(torch.cuda.memory_reserved(0)) / (1024**2), 1)
            except Exception:
                pass
            try:
                torch.backends.cudnn.benchmark = True
            except Exception:
                pass
            threads = int(os.getenv("TORCH_CPU_THREADS", "4"))
            if threads > 0:
                try:
                    torch.set_num_threads(threads)
                except Exception:
                    pass
    except Exception as exc:  # Keep CPU fallback and health endpoint alive.
        torch_error = f"{type(exc).__name__}: {exc}"

    if requested in {"cpu", "none"}:
        effective = "cpu"
    elif requested in {"cuda", "cuda:0", "gpu"}:
        effective = "cuda:0" if torch_available else "cpu"
    else:  # auto
        effective = "cuda:0" if torch_available else "cpu"

    prepare_windows_cuda_dlls()

    ort_providers = None
    ort_error = None
    try:
        import onnxruntime as ort
        ort_providers = list(ort.get_available_providers())
    except Exception as exc:
        ort_error = f"{type(exc).__name__}: {exc}"

    warnings = []
    if requested in {"cuda", "cuda:0", "gpu"} and not torch_available:
        warnings.append("CUDA was requested but torch.cuda.is_available() is false; using CPU. Install a CUDA-enabled PyTorch build and check the NVIDIA driver.")
    if torch_available and ort_providers is not None and "CUDAExecutionProvider" not in ort_providers:
        warnings.append("PyTorch can see the GPU, but ONNX Runtime reports no CUDAExecutionProvider. The team classifier may use GPU while an ONNX detector may still use CPU.")
    if not torch_available:
        warnings.append("CUDA is not active in PyTorch; this does not necessarily mean the laptop has no NVIDIA GPU. Check the CUDA-enabled runtime installation.")
    if ort_providers is None:
        warnings.append("ONNX Runtime is not importable in this environment; its detector provider could not be verified. This may be fine if the loaded model uses a different backend.")
    return {
        "requested_device": requested,
        "effective_device": effective,
        "torch_cuda_available": torch_available,
        "torch_cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "gpu_memory_total_mb": gpu_memory_total_mb,
        "gpu_memory_reserved_mb_at_diagnostic": gpu_memory_reserved_mb,
        "model_backend_cuda_verified": False,
        "model_backend_note": "CUDA runtime availability is diagnostic; verify actual detector/classifier providers from per-job timings and runtime logs.",
        "onnxruntime_providers": ort_providers,
        "onnxruntime_error": ort_error,
        "torch_error": torch_error,
        "warnings": warnings,
    }


def get_device_info() -> dict:
    """Return JSON-safe runtime info, lazily initializing device selection."""
    try:
        return configure_vision_device()
    except Exception as exc:
        return {"requested_device": os.getenv("VISION_DEVICE", "auto"),
                "effective_device": "unknown", "warnings": [f"Device diagnostic failed: {exc}"]}
