"""Durable job metadata backed by SQLite, with per-job JSON mirrors for portability."""
from __future__ import annotations
import json
import shutil
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from .config import DATABASE_PATH, JOBS_DIR

_LOCK = threading.RLock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def job_directory(job_id: str) -> Path:
    # IDs are generated as UUID hex strings; never accept arbitrary path fragments.
    if not job_id or any(ch not in "0123456789abcdef-" for ch in job_id.lower()):
        raise ValueError("Invalid job ID")
    path = (JOBS_DIR / job_id).resolve()
    if path.parent != JOBS_DIR.resolve():
        raise ValueError("Invalid job ID")
    return path


def _record_path(job_id: str) -> Path:
    return job_directory(job_id) / "job.json"


def _connect() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DATABASE_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_database() -> None:
    with _LOCK, _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                record_json TEXT NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC)")
        conn.commit()
    # One-time migration from the earlier prototype's per-job JSON-only records.
    try:
        legacy_records = list(JOBS_DIR.glob("*/job.json"))
    except OSError:
        legacy_records = []
    for path in legacy_records:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("job_id"):
                _save_to_sqlite(record, insert_only=True)
        except Exception:
            continue
    # FastAPI BackgroundTasks are process-bound. A server restart cannot resume a live
    # Python call stack, so mark unfinished rows clearly rather than showing endless progress.
    with _LOCK, _connect() as conn:
        rows = conn.execute("SELECT record_json FROM jobs WHERE status IN ('queued','processing')").fetchall()
        for row in rows:
            try:
                record = json.loads(row["record_json"])
            except json.JSONDecodeError:
                continue
            record["status"] = "failed"
            record["progress"] = 100
            record["stage"] = "interrupted"
            record["message"] = "Backend restarted before this processing job completed. Please re-upload the clip; partial outputs may remain."
            record["error"] = record["message"]
            record["updated_at"] = utc_now()
            conn.execute("UPDATE jobs SET status=?, updated_at=?, record_json=? WHERE job_id=?",
                         (record["status"], record["updated_at"], json.dumps(record, ensure_ascii=False, separators=(",", ":")), record["job_id"]))
        conn.commit()


def _save_to_sqlite(record: dict[str, Any], insert_only: bool = False) -> None:
    payload = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    with _LOCK, _connect() as conn:
        if insert_only:
            conn.execute("""INSERT OR IGNORE INTO jobs(job_id,status,created_at,updated_at,record_json)
                            VALUES(?,?,?,?,?)""",
                         (record["job_id"], record.get("status", "queued"),
                          record.get("created_at", utc_now()), record.get("updated_at", utc_now()), payload))
        else:
            conn.execute("""INSERT INTO jobs(job_id,status,created_at,updated_at,record_json)
                            VALUES(?,?,?,?,?)
                            ON CONFLICT(job_id) DO UPDATE SET status=excluded.status,
                              created_at=excluded.created_at, updated_at=excluded.updated_at,
                              record_json=excluded.record_json""",
                         (record["job_id"], record.get("status", "queued"),
                          record.get("created_at", utc_now()), record.get("updated_at", utc_now()), payload))
        conn.commit()


def create_job(job_id: str, original_filename: str, stored_filename: str) -> dict[str, Any]:
    directory = job_directory(job_id)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "outputs").mkdir(exist_ok=True)
    record = {
        "job_id": job_id, "status": "queued", "progress": 0,
        "stage": "queued", "message": "Video uploaded; waiting to start.",
        "error": None, "original_filename": original_filename,
        "stored_filename": stored_filename, "created_at": utc_now(), "updated_at": utc_now(),
    }
    save_job(record)
    return record


def save_job(record: dict[str, Any]) -> None:
    with _LOCK:
        record["updated_at"] = utc_now()
        _save_to_sqlite(record)
        try:
            path = _record_path(record["job_id"])
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
        except OSError:
            # SQLite remains the source of truth even if a compatibility mirror cannot be written.
            pass


def update_job(job_id: str, **changes: Any) -> dict[str, Any]:
    with _LOCK:
        current = get_job(job_id)
        if current is None:
            raise KeyError(f"Job not found: {job_id}")
        current.update(changes)
        save_job(current)
        return current


def get_job(job_id: str) -> dict[str, Any] | None:
    try:
        job_directory(job_id)
    except ValueError:
        return None
    with _LOCK, _connect() as conn:
        row = conn.execute("SELECT record_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row:
            try:
                return json.loads(row["record_json"])
            except json.JSONDecodeError:
                pass
    # Fallback for recovery if the DB row is damaged but the old JSON mirror remains.
    path = _record_path(job_id)
    if path.is_file():
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            _save_to_sqlite(record, insert_only=True)
            return record
        except (OSError, json.JSONDecodeError):
            return None
    return None


def list_jobs(limit: int = 30) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit), 100))
    with _LOCK, _connect() as conn:
        rows = conn.execute("SELECT record_json FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    result = []
    for row in rows:
        try:
            record = json.loads(row["record_json"])
        except json.JSONDecodeError:
            continue
        # This endpoint needs only list-card fields; analytics/video files are fetched separately.
        result.append({k: record.get(k) for k in (
            "job_id", "status", "progress", "stage", "message", "error", "created_at",
            "updated_at", "original_filename", "video_info", "overview")})
    return result


def delete_job(job_id: str) -> tuple[str, dict[str, Any] | None]:
    """Remove a finished job and all of its uploaded video/output files."""
    try:
        directory = job_directory(job_id)
    except ValueError:
        return "not_found", None

    with _LOCK:
        record = get_job(job_id)
        if record is None:
            return "not_found", None
        if record.get("status") in {"queued", "processing"}:
            return "active", record

        if directory.exists():
            shutil.rmtree(directory)
        with _connect() as conn:
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            conn.commit()
        return "deleted", record


init_database()
