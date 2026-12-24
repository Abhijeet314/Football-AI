from __future__ import annotations
import json
import mimetypes
import os
import shutil
import uuid
from pathlib import Path
from typing import List
try:
    from typing import Annotated
except ImportError:
    from typing_extensions import Annotated
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .config import JOBS_DIR, MAX_CLIP_SECONDS, GROQ_API_KEY, GROQ_MODEL
from .jobs import create_job, delete_job, get_job, job_directory, list_jobs
from .device import get_device_info
from .processor import probe_video, run_processing
from .chat_service import answer_question
from .report_generator import generate_match_report, get_or_build_key_moments

app = FastAPI(title="Intelligent Sports Analytics Assistant API", version="1.0.0")
origins = [v.strip() for v in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if v.strip()]
origin_regex = os.getenv(
    "CORS_ALLOW_ORIGIN_REGEX",
    r"^https?://(localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[0-1])\.\d+\.\d+|192\.168\.\d+\.\d+|[\w.-]+\.local):5173$",
).strip() or None
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=origin_regex,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=4000)

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: List[ChatMessage] = Field(default_factory=list, max_length=12)

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "football-analytics-api",
        "max_clip_seconds": MAX_CLIP_SECONDS,
        "chat_provider": "groq" if GROQ_API_KEY else "metrics_fallback",
        "chat_mode": "groq" if GROQ_API_KEY else "metrics_fallback",
        "chat_model": GROQ_MODEL if GROQ_API_KEY else None,
        "gpu": get_device_info(),
    }

@app.get("/api/jobs")
def recent_jobs(limit: int = 30):
    """Return persisted analyses for the history sidebar / page refresh recovery."""
    return {"jobs": list_jobs(limit)}

@app.post("/api/jobs", status_code=202)
async def upload_video(background_tasks: BackgroundTasks, file: Annotated[UploadFile, File(description="Football video up to the configured duration limit")]):
    filename = Path(file.filename or "football_clip.mp4").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"Unsupported file type. Upload one of: {', '.join(sorted(ALLOWED_EXTENSIONS))}.")
    job_id = uuid.uuid4().hex
    stored_name = f"input_clip{ext}"
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    input_path = job_dir / stored_name
    try:
        with input_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if input_path.stat().st_size == 0:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        try:
            video_info = probe_video(input_path)
        except ValueError as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        (job_dir / "outputs").mkdir(parents=True, exist_ok=True)
        record = create_job(job_id, filename, stored_name)
        record["video_info"] = video_info
        from .jobs import save_job
        save_job(record)
        background_tasks.add_task(run_processing, job_id, input_path)
        return {"job_id": job_id, "status": "queued", "status_url": f"/api/jobs/{job_id}",
                "analytics_url": f"/api/jobs/{job_id}/analytics", "video_list_url": f"/api/jobs/{job_id}/videos"}
    except HTTPException:
        raise
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Could not save upload: {exc}") from exc
    finally:
        await file.close()

@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    record = get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    result = {k: record.get(k) for k in (
        "job_id", "status", "progress", "stage", "message", "error", "created_at", "updated_at",
        "original_filename", "video_info", "overview")}
    if record.get("status") == "completed":
        result["analytics_url"] = f"/api/jobs/{job_id}/analytics"
        result["videos_url"] = f"/api/jobs/{job_id}/videos"
        result["artifacts_url"] = f"/api/jobs/{job_id}/artifacts"
        result["diagnostics_url"] = f"/api/jobs/{job_id}/diagnostics"
    return result

@app.delete("/api/jobs/{job_id}")
def remove_job(job_id: str):
    result, record = delete_job(job_id)
    if result == "not_found":
        raise HTTPException(status_code=404, detail="Job not found.")
    if result == "active":
        raise HTTPException(status_code=409, detail="This match is still processing. Remove it after processing finishes.")
    return {"job_id": record["job_id"], "deleted": True}

@app.get("/api/jobs/{job_id}/analytics")
def get_analytics(job_id: str):
    record = get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Analytics are not ready yet.")
    path = job_directory(job_id) / "outputs" / "analytics.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Analytics file not found.")
    return json.loads(path.read_text(encoding="utf-8"))

@app.get("/api/jobs/{job_id}/match-data")
def get_match_data(job_id: str):
    record = get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Match data is not ready yet.")
    path = job_directory(job_id) / "outputs" / "meaningful_match.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Match data file not found.")
    return json.loads(path.read_text(encoding="utf-8"))

@app.get("/api/jobs/{job_id}/diagnostics")
def get_diagnostics(job_id: str):
    record = get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Diagnostics are not ready yet.")
    path = job_directory(job_id) / "outputs" / "pipeline_diagnostics.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Pipeline diagnostics file not found.")
    return json.loads(path.read_text(encoding="utf-8"))

@app.get("/api/jobs/{job_id}/videos")
def list_videos(job_id: str):
    record = get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Video processing is not complete yet.")
    manifest_path = job_directory(job_id) / "outputs" / "video_manifest.json"
    # JSON-only mode writes an empty manifest; this fallback also supports older jobs.
    if not manifest_path.is_file():
        return {"videos": []}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"videos": [{**v, "url": f"/api/jobs/{job_id}/files/{v['filename']}"} for v in manifest]}

@app.get("/api/jobs/{job_id}/artifacts")
def list_artifacts(job_id: str):
    record = get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Artifacts are not ready yet.")
    files = [
        {"key": "raw_json", "title": "Raw match data", "filename": "raw_match.json"},
        {"key": "meaningful_json", "title": "Meaningful match data", "filename": "meaningful_match.json"},
        {"key": "analytics_json", "title": "Dashboard analytics", "filename": "analytics.json"},
        {"key": "diagnostics", "title": "Pipeline diagnostics", "filename": "pipeline_diagnostics.json"},
        {"key": "key_moments_json", "title": "Enriched key moments", "filename": "key_moments_report.json"},
        {"key": "match_report_docx", "title": "Full match tactical report (DOCX)", "filename": "match_report.docx"},
    ]
    return {"files": [{**f, "url": f"/api/jobs/{job_id}/files/{f['filename']}"} for f in files]}

@app.get("/api/jobs/{job_id}/key-moments")
def get_key_moments(job_id: str, refresh: bool = False):
    record = get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Key moments are not ready yet.")
    try:
        return get_or_build_key_moments(job_id, refresh=refresh)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

@app.post("/api/jobs/{job_id}/report")
def build_match_report(job_id: str, refresh: bool = False, use_llm: bool = True):
    record = get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Wait until processing is complete before generating a report.")
    try:
        return generate_match_report(job_id, refresh=refresh, use_llm=use_llm)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Report generation failed: {type(exc).__name__}: {exc}") from exc

@app.get("/api/jobs/{job_id}/files/{filename}")
def download_job_file(job_id: str, filename: str):
    record = get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    job_dir = job_directory(job_id)
    allowed = {
        record.get("stored_filename"),
        "raw_match.json",
        "meaningful_match.json",
        "analytics.json",
        "pipeline_diagnostics.json",
        "key_moments_report.json",
        "match_report.docx",
    }
    manifest_path = job_dir / "outputs" / "video_manifest.json"
    if manifest_path.is_file():
        allowed.update(v["filename"] for v in json.loads(manifest_path.read_text(encoding="utf-8")))
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="File not found.")
    candidates = [job_dir / filename, job_dir / "outputs" / filename, job_dir / "outputs" / "videos" / filename]
    resolved_job_dir = job_dir.resolve()
    for path in candidates:
        if path.is_file():
            try:
                path.resolve().relative_to(resolved_job_dir)
            except ValueError:
                continue
            is_video = path.suffix.lower() in {".mp4", ".m4v", ".mov", ".webm", ".avi", ".mkv"}
            if path.suffix.lower() == ".docx":
                media_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            else:
                media_type = mimetypes.guess_type(path.name)[0] or ("video/mp4" if is_video else "application/json")
            return FileResponse(path, media_type=media_type, filename=path.name,
                                content_disposition_type="inline" if is_video else "attachment")
    raise HTTPException(status_code=404, detail="File not found.")

@app.post("/api/jobs/{job_id}/chat")
def chat(job_id: str, request: ChatRequest):
    record = get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if record.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Wait until processing is complete before asking questions.")
    try:
        history = [{"role": m.role, "content": m.content} for m in request.history]
        return answer_question(job_id, request.question, history)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=502, detail=f"Chat request failed: {type(exc).__name__}: {exc}") from exc
