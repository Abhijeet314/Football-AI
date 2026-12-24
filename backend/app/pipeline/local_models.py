"""Local YOLOv8 ONNX inference for the bundled football models."""
from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import supervision as sv


@dataclass
class _Letterbox:
    image: np.ndarray
    scale: float
    pad_x: float
    pad_y: float


def _letterbox(frame: np.ndarray, size: int) -> _Letterbox:
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return _Letterbox(canvas, scale, float(left), float(top))


class LocalYoloOnnx:
    """Run a fixed-shape YOLOv8 ONNX export using ONNX Runtime."""

    def __init__(self, model_path: Path, task: str):
        try:
            from ..device import prepare_windows_cuda_dlls
            prepare_windows_cuda_dlls()
        except Exception:
            pass
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("ONNX Runtime is required for local models. Install backend/requirements.txt.") from exc
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise RuntimeError(f"Local {task} model not found: {self.model_path}")
        self.task = task
        self.size = 1280 if task == "detect" else 640
        available = set(ort.get_available_providers())
        requested = os.getenv("VISION_DEVICE", "auto").strip().lower()
        providers = []
        if requested not in {"cpu", "none"}:
            # TensorRT is preferred on Jetson; CUDA is the usual laptop provider.
            use_tensorrt = os.getenv("VISION_TENSORRT", "true" if platform.system() != "Windows" else "false").strip().lower() in {"1", "true", "yes", "on"}
            if use_tensorrt and "TensorrtExecutionProvider" in available:
                trt_cache_dir = Path(os.getenv("VISION_TENSORRT_CACHE_DIR", str(self.model_path.parent / "trt_cache"))).resolve()
                trt_cache_dir.mkdir(parents=True, exist_ok=True)
                trt_fp16 = os.getenv("VISION_TENSORRT_FP16", "true").strip().lower() in {"1", "true", "yes", "on"}
                trt_workspace = max(256, int(os.getenv("VISION_TENSORRT_WORKSPACE_MB", "2048"))) * 1024 * 1024
                providers.append((
                    "TensorrtExecutionProvider",
                    {
                        "trt_fp16_enable": trt_fp16,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": str(trt_cache_dir),
                        "trt_timing_cache_enable": True,
                        "trt_max_workspace_size": trt_workspace,
                    },
                ))
            if "CUDAExecutionProvider" in available:
                # HEURISTIC avoids multi-minute cuDNN exhaustive search on Jetson GPUs.
                algo_search = os.getenv("ORT_CUDNN_CONV_ALGO_SEARCH", "HEURISTIC").strip().upper()
                providers.append((
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": algo_search,
                        "arena_extend_strategy": "kSameAsRequested",
                    },
                ))
            if requested in {"cuda", "cuda:0", "gpu"} and not providers:
                raise RuntimeError("CUDA/TensorRT requested, but ONNX Runtime has no GPU execution provider.")
        has_gpu_provider = bool(providers)
        providers.append("CPUExecutionProvider")
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if has_gpu_provider:
            options.enable_cpu_mem_arena = False
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.model_path), sess_options=options, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        if len(shape) != 4 or int(shape[2]) != self.size or int(shape[3]) != self.size:
            raise RuntimeError(f"Unexpected {task} model input shape: {shape}")
        self.providers = self.session.get_providers()
        if requested in {"cuda", "cuda:0", "gpu"} and not any(
            provider in self.providers for provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider")
        ):
            raise RuntimeError(f"{task} ONNX session did not activate a GPU provider: {self.providers}")
        self.output_name = self.session.get_outputs()[0].name
        # Preallocate reusable letterbox and CHW float32 input buffers to avoid per-frame allocations.
        self._canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        self._tensor = np.empty((1, 3, self.size, self.size), dtype=np.float32)

    def _run(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        scale = min(self.size / w, self.size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        left, top = (self.size - nw) // 2, (self.size - nh) // 2
        self._canvas.fill(114)
        cv2.resize(frame, (nw, nh), dst=self._canvas[top:top + nh, left:left + nw], interpolation=cv2.INTER_LINEAR)
        inv_255 = np.float32(1.0 / 255.0)
        np.multiply(self._canvas[:, :, 2], inv_255, out=self._tensor[0, 0], casting="unsafe")
        np.multiply(self._canvas[:, :, 1], inv_255, out=self._tensor[0, 1], casting="unsafe")
        np.multiply(self._canvas[:, :, 0], inv_255, out=self._tensor[0, 2], casting="unsafe")
        output = self.session.run([self.output_name], {self.input_name: self._tensor})[0]
        return np.asarray(output)[0], _Letterbox(self._canvas, scale, float(left), float(top))

    @staticmethod
    def _rows(output: np.ndarray, fields: int) -> np.ndarray:
        # YOLOv8 exports can be [channels, candidates] or [candidates, channels].
        if output.ndim != 2:
            raise RuntimeError(f"Unexpected YOLO output rank: {output.shape}")
        return output.T if output.shape[0] == fields else output

    def detect(self, frame: np.ndarray, confidence: float = 0.3) -> sv.Detections:
        if self.task != "detect":
            raise RuntimeError("detect() called on a pose model")
        output, lb = self._run(frame)
        rows = self._rows(output, 8)
        scores_by_class = rows[:, 4:8]
        class_ids = scores_by_class.argmax(axis=1).astype(np.int32)
        scores = scores_by_class[np.arange(len(rows)), class_ids]
        keep = scores >= float(confidence)
        rows, scores, class_ids = rows[keep], scores[keep], class_ids[keep]
        if not len(rows):
            return sv.Detections.empty()
        xywh = rows[:, :4]
        boxes = np.column_stack((xywh[:, 0] - xywh[:, 2] / 2,
                                 xywh[:, 1] - xywh[:, 3] / 2,
                                 xywh[:, 0] + xywh[:, 2] / 2,
                                 xywh[:, 1] + xywh[:, 3] / 2))
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - lb.pad_x) / lb.scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - lb.pad_y) / lb.scale
        h, w = frame.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, class_ids = boxes[valid], scores[valid], class_ids[valid]
        if not len(boxes):
            return sv.Detections.empty()
        # Apply class-aware OpenCV NMS in source image coordinates.
        selected = []
        for class_id in np.unique(class_ids):
            indices = np.flatnonzero(class_ids == class_id)
            xywh_nms = [[float(x1), float(y1), float(x2-x1), float(y2-y1)]
                        for x1, y1, x2, y2 in boxes[indices]]
            picked = cv2.dnn.NMSBoxes(xywh_nms, scores[indices].tolist(), float(confidence), 0.45)
            selected.extend(indices[int(i)] for i in np.asarray(picked).reshape(-1))
        selected = np.asarray(selected, dtype=np.int64)
        return sv.Detections(xyxy=boxes[selected].astype(np.float32),
                             confidence=scores[selected].astype(np.float32),
                             class_id=class_ids[selected])

    def predict_keypoints(self, frame: np.ndarray, confidence: float = 0.3):
        if self.task != "pose":
            raise RuntimeError("predict_keypoints() called on a detection model")
        output, lb = self._run(frame)
        rows = self._rows(output, 101)
        best = int(np.argmax(rows[:, 4]))
        row = rows[best]
        if float(row[4]) < float(confidence):
            return SimpleNamespace(predictions=[])
        keypoints = row[5:].reshape(32, 3).copy()
        keypoints[:, 0] = (keypoints[:, 0] - lb.pad_x) / lb.scale
        keypoints[:, 1] = (keypoints[:, 1] - lb.pad_y) / lb.scale
        h, w = frame.shape[:2]
        points = [SimpleNamespace(class_id=i, x=float(x), y=float(y), confidence=float(c))
                  for i, (x, y, c) in enumerate(keypoints)
                  if np.isfinite([x, y, c]).all() and 0 <= x < w and 0 <= y < h]
        prediction = SimpleNamespace(keypoints=points, confidence=float(row[4]))
        return SimpleNamespace(predictions=[prediction])


def load_local_models(models_dir: Path) -> tuple[LocalYoloOnnx, LocalYoloOnnx]:
    return (
        LocalYoloOnnx(models_dir / os.getenv("PLAYER_MODEL_FILE", "player_detection_model.onnx"), "detect"),
        LocalYoloOnnx(models_dir / os.getenv("FIELD_MODEL_FILE", "field_detection_model.onnx"), "pose"),
    )
