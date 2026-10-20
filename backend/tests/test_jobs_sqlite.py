from pathlib import Path
import app.jobs as jobs


def test_sqlite_job_persistence_and_recent_list(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATABASE_PATH", tmp_path / "history.sqlite3")
    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path / "jobs")
    jobs.init_database()
    record = jobs.create_job("a123", "sample.mp4", "input_clip.mp4")
    assert jobs.get_job("a123")["original_filename"] == "sample.mp4"
    jobs.update_job("a123", status="completed", progress=100, runtime_seconds=8.0)
    assert jobs.get_job("a123")["status"] == "completed"
    assert jobs.list_jobs(limit=10)[0]["job_id"] == "a123"
    assert (tmp_path / "jobs" / "a123" / "job.json").is_file()
