# Intelligent Sports Analytics Assistant — Full-Half Ready Update

This update prepares the current project for testing a full football half while retaining the JSON-only pipeline, dashboard, analytics, and Groq chat integration.

## Apply to your existing Windows project

1. Stop the backend and frontend terminals with `Ctrl+C`.
2. Back up your project folder. Keep your current `backend/.env` safe; it contains your API keys.
3. Extract this ZIP. Merge the included `intelligent-sports-analytics` folder over your existing project folder. This ZIP intentionally does not include your personal `.env`, virtual environment, uploaded videos, job history, model caches, or `node_modules`.
4. Open PowerShell in the `backend` folder and run:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   python .\apply_full_match_profile.py
   ```

   The helper backs up `.env`, preserves API keys and unrelated settings, and applies the recommended full-match profile. Confirm it prints `Full-match profile applied successfully.`
5. Start the backend from `backend`:

   ```powershell
   python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```

6. Start the frontend from `frontend` in a separate terminal:

   ```powershell
   npm install
   npm run dev
   ```

   Skip `npm install` if dependencies are already installed and working.

## Processing profile

- Upload duration limit: 90 minutes (`MAX_CLIP_SECONDS=5400`).
- Upload size limit: 4 GB (`MAX_UPLOAD_MB=4096`), suitable for the approximately 1 GB 720p half described for this project.
- Clips shorter than 2 minutes use nominal 8 FPS sampling; longer videos use nominal 2 FPS sampling to keep local processing feasible. At 25 source FPS the sampled cadence is approximately 1.92 FPS due to integer frame stride.
- Pitch-keypoint detection is refreshed every 12 sampled frames by default.
- Annotated video rendering is disabled by default. The pipeline writes `raw_match.json`, `meaningful_match.json`, `analytics.json`, and `pipeline_diagnostics.json`.
- Classifier training uses 16 distributed sample frames and caps crops at 120 by default. The SigLIP + UMAP + K-means method is retained. A conservative jersey-colour shortcut is enabled only when training clusters are clearly separated; ambiguous examples still use SigLIP.
- Short-tracklet stitching only joins highly constrained, non-overlapping, nearby same-team fragments. It is a heuristic, not a substitute for a trained player ReID model.
- Ball filtering prioritizes confidence and bounded temporal continuity. The code does not invent ball detections by interpolation; reported coverage may remain lower rather than adding dubious points.
- Team shape reports unique observed track IDs separately from frame observations; displayed sampling rates are taken from the active processing profile.

## Important limitations

The current detector and pitch models are not guaranteed to give perfect tracking or events. A high track count can still reflect track fragmentation, camera cuts, occlusions, or detector errors. Reliable identity-switch rates require labelled tracking ground truth. Possession, passes, shots, goals, physical distances, and xG are not ground truth unless separately validated/calibrated.

For the first full-half test, compare the generated diagnostics with a short clip before relying on the figures. On an NVIDIA MX450 with 2 GB VRAM, 45-minute local processing may take hours depending on model runtime, detector backend and disk speed. This bundle is configured to accept a full half; it has not been benchmarked on your specific laptop, so exact completion time and metric accuracy cannot be guaranteed.
