# Intelligent Sports Analytics Assistant — Full-Half Ready Update

This update prepares the current project for testing a full football half while retaining the JSON-only pipeline, dashboard, analytics, and Groq chat integration.

> **Tactical Features & Coaching Guide**: For a breakdown of all tactical analysis features, pitch visualizations, metrics, and examples, refer to [README_MATCH_ANALYSIS.md](README_MATCH_ANALYSIS.md).

## Apply to your existing Windows project

1. Stop the backend and frontend terminals with `Ctrl+C`.
2. Back up your project folder. Keep your current `backend/.env` safe; it contains your API keys.
3. Extract this ZIP. Merge the included `intelligent-sports-analytics` folder over your existing project folder. This ZIP intentionally does not include your personal `.env`, virtual environment, uploaded videos, job history, model caches, or `node_modules`.
4. The two ONNX files in `backend/models` are run locally. Roboflow credentials are no longer needed for detection. Install the backend dependencies with `pip install -r requirements.txt` from `backend` (the bundled virtual environment already contains ONNX Runtime).
5. Open PowerShell in the `backend` folder and run:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   python .\apply_full_match_profile.py
   ```

   The helper backs up `.env`, preserves API keys and unrelated settings, and applies the recommended full-match profile. Confirm it prints `Full-match profile applied successfully.`
6. Start the backend from `backend`:

   ```powershell
   python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```

7. Start the frontend from `frontend` in a separate terminal:

   ```powershell
   npm install
   npm run dev
   ```

   Skip `npm install` if dependencies are already installed and working.

## Local GPU inference

- Set `VISION_DEVICE=cuda` in `backend/.env` to require a GPU provider; processing will stop with a clear error if ONNX Runtime cannot use CUDA instead of silently running the detectors on CPU. Use `auto` only when CPU fallback is acceptable.
- On a supported Windows laptop, stop the backend, then run `backend/scripts/setup_gpu_windows.ps1 -InstallOnnxRuntimeGpu` from PowerShell. It installs CUDA-enabled PyTorch (used by the team classifier) and ONNX Runtime GPU 1.20.2 (CUDA 12.x, used by both detectors), then checks the CUDA provider. Run `python scripts/check_gpu.py` from `backend` and restart the backend. Job logs should show `CUDAExecutionProvider` for both models.
- Jetson uses the same ONNX models and runtime adapter. Install the ONNX Runtime build compatible with the installed JetPack/CUDA/TensorRT stack, with `TensorrtExecutionProvider` or `CUDAExecutionProvider` available. Jetson packages are platform-specific; use the build matched to that device rather than the Windows setup script. The runtime prefers TensorRT on Linux/Jetson when available, then CUDA, then CPU; Windows uses CUDA directly.
- `MODELS_DIR` can point to another folder. Optional filename overrides are `PLAYER_MODEL_FILE` and `FIELD_MODEL_FILE`.
- Detector classes are expected in the saved model's training order: 0 ball, 1 goalkeeper, 2 player, 3 referee. The pitch model must return 32 keypoints ordered to match the bundled soccer pitch configuration.
- CUDA accelerates the neural models. Video decoding, tracking, crop preparation, and UMAP/K-means analytics still use CPU, so overall GPU utilization will vary with the workload and is not expected to stay at 100%.

## Processing profile

- Upload duration limit: 3 hours (`MAX_CLIP_SECONDS=10800`), allowing a complete match recording with halftime, extra time, stoppage, and celebrations.
- The application does not impose an upload-size limit. Available disk space and any reverse-proxy/server limits still apply.
- Clips shorter than 2 minutes and longer matches both use a nominal 10 FPS sampling target. Actual cadence depends on source FPS and frame stride.
- Pitch-keypoint detection is refreshed every 12 sampled frames by default.
- Annotated video rendering is disabled by default. The pipeline writes `raw_match.json`, `meaningful_match.json`, `analytics.json`, and `pipeline_diagnostics.json`.
- Classifier training uses 16 distributed sample frames and caps crops at 120 by default. The SigLIP + UMAP + K-means method is retained. A conservative jersey-colour shortcut is enabled only when training clusters are clearly separated; ambiguous examples still use SigLIP.
- Short-tracklet stitching only joins highly constrained, non-overlapping, nearby same-team fragments. It is a heuristic, not a substitute for a trained player ReID model.
- Ball filtering prioritizes confidence and bounded temporal continuity. The code does not invent ball detections by interpolation; reported coverage may remain lower rather than adding dubious points.
- Team shape reports unique observed track IDs separately from frame observations; displayed sampling rates are taken from the active processing profile.

## Important limitations

The current detector and pitch models are not guaranteed to give perfect tracking or events. A high track count can still reflect track fragmentation, camera cuts, occlusions, or detector errors. Reliable identity-switch rates require labelled tracking ground truth. Possession, passes, shots, goals, physical distances, and xG are not ground truth unless separately validated/calibrated.

For the first full-half test, compare the generated diagnostics with a short clip before relying on the figures. On an NVIDIA MX450 with 2 GB VRAM, 45-minute local processing may take hours depending on model runtime, detector backend and disk speed. This bundle is configured to accept a full half; it has not been benchmarked on your specific laptop, so exact completion time and metric accuracy cannot be guaranteed.
