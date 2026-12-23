import json
import shutil
import uuid
from pathlib import Path

from app.cached_replay import ensure_cache_fingerprint, find_cached_clip, run_cached_replay
from app.jobs import create_job, delete_job, get_job, job_directory


def _write_mock_cached_clip(cache_root: Path) -> Path:
    cache_dir = cache_root / "mock_cached_job"
    outputs_dir = cache_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    (cache_dir / "input_clip.mov").write_bytes(b"MOCK-VIDEO-PAYLOAD-" * 100)
    (cache_dir / "job.json").write_text(
        json.dumps(
            {
                "job_id": "mock_cached_job",
                "original_filename": "clip-10min.mov",
                "stored_filename": "input_clip.mov",
                "video_info": {
                    "fps": 25.0,
                    "frames": 15607,
                    "width": 1920,
                    "height": 1080,
                    "duration_seconds": 624.28,
                },
            }
        ),
        encoding="utf-8",
    )

    analytics = {
        "source": {"video": "input_clip.mov", "processing_fps": 2.08},
        "overview": {
            "duration_seconds": 624.28,
            "frames_processed": 1301,
            "unique_player_tracks": 455,
        },
    }
    diagnostics = {
        "team_classifier": {
            "training_sampled_frames": 16,
            "training_crops_used": 83,
            "training_detection_seconds": 5.0,
            "training_prepass_seconds": 40.0,
            "classifier_fit_seconds": 5.0,
            "classifier_device_actual": "cuda:0",
            "classifier_source_video": "/old/path/input_clip.mov",
        },
        "processing_profile": {
            "name": "long_match",
            "actual_sample_fps_estimate": 2.08,
            "expected_sample_count_estimate": 1301,
        },
        "sampled_pipeline_profile": {
            "sampled_frames": 1301,
            "detection_calls": 1285,
            "detection_seconds": 320.0,
            "team_predict_calls": 95,
            "team_predict_seconds": 235.0,
            "field_keypoint_calls": 109,
            "field_keypoint_seconds": 8.0,
        },
        "phase_timings_seconds": {
            "model_initialization_seconds": 5.0,
            "team_classifier_training_seconds": 48.0,
            "sampled_detection_and_json_seconds": 607.0,
            "meaningful_json_seconds": 0.1,
            "analytics_generation_seconds": 0.4,
        },
    }
    (outputs_dir / "analytics.json").write_text(json.dumps(analytics), encoding="utf-8")
    (outputs_dir / "meaningful_match.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (outputs_dir / "raw_match.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (outputs_dir / "pipeline_diagnostics.json").write_text(json.dumps(diagnostics), encoding="utf-8")
    (outputs_dir / "match_report.docx").write_bytes(b"PK\x03\x04mock-docx")
    return cache_dir


def test_fingerprint_matches_same_file_even_when_renamed(tmp_path: Path):
    cache_root = tmp_path / "cached_clips"
    cache_dir = _write_mock_cached_clip(cache_root)
    fp = ensure_cache_fingerprint(cache_dir)
    assert fp is not None
    assert fp["sample_sha256"]

    renamed = tmp_path / "renamed_demo_clip.mov"
    shutil.copy2(cache_dir / "input_clip.mov", renamed)
    matched = find_cached_clip(
        renamed,
        "renamed_demo_clip.mov",
        {"fps": 25.0, "frames": 1, "width": 640, "height": 360, "duration_seconds": 1.0},
        cache_root=cache_root,
    )
    assert matched == cache_dir

    different = tmp_path / "other_clip.mov"
    different.write_bytes(b"COMPLETELY-DIFFERENT-VIDEO-" * 50)
    assert (
        find_cached_clip(
            different,
            "other_clip.mov",
            {"fps": 30.0, "frames": 300, "width": 1280, "height": 720, "duration_seconds": 10.0},
            cache_root=cache_root,
        )
        is None
    )


def test_run_cached_replay_stages_and_outputs(tmp_path: Path):
    cache_root = tmp_path / "cached_clips"
    cache_dir = _write_mock_cached_clip(cache_root)
    job_id = uuid.uuid4().hex
    input_path = job_directory(job_id) / "input_clip.mov"
    try:
        create_job(job_id, "clip-10min.mov", "input_clip.mov")
        shutil.copy2(cache_dir / "input_clip.mov", input_path)

        events = []

        def progress_cb(percent: int, stage: str, message: str):
            events.append((percent, stage, message))

        video_info = {
            "fps": 25.0,
            "frames": 15607,
            "width": 1920,
            "height": 1080,
            "duration_seconds": 624.28,
        }
        run_cached_replay(
            job_id=job_id,
            input_path=input_path,
            video_info=video_info,
            cached_dir=cache_dir,
            progress_cb=progress_cb,
            duration_override=0.3,
        )

        stages_seen = {stage for _, stage, _ in events}
        assert {
            "loading_models",
            "validating_video",
            "training_teams",
            "analyse_frames",
            "extracting_json",
            "postprocessing",
            "analytics",
        }.issubset(stages_seen)

        percents = {pct for pct, _, _ in events}
        for threshold in (23, 50, 54, 75, 95):
            assert any(p >= threshold for p in percents), f"missing threshold {threshold}"

        record = get_job(job_id)
        assert record is not None
        assert record["status"] == "completed"
        assert record["progress"] == 100
        assert record["overview"]["frames_processed"] == 1301

        outputs_dir = job_directory(job_id) / "outputs"
        for name in (
            "analytics.json",
            "meaningful_match.json",
            "raw_match.json",
            "pipeline_diagnostics.json",
            "match_report.docx",
        ):
            assert (outputs_dir / name).is_file(), f"missing output {name}"

        diag = json.loads((outputs_dir / "pipeline_diagnostics.json").read_text(encoding="utf-8"))
        assert diag["team_classifier"]["classifier_source_video"] == str(input_path)
        assert diag["phase_timings_seconds"]["sampled_detection_and_json_seconds"] < 5.0
        assert diag["sampled_pipeline_profile"]["detection_seconds"] < 5.0
    finally:
        delete_job(job_id)
        shutil.rmtree(job_directory(job_id), ignore_errors=True)
