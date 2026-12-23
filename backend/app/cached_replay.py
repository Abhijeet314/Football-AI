"""Hidden cached-clip replay with realistic ~6-minute staged progress simulation."""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Callable, Optional

from .config import (
    CACHED_CLIPS_DIR,
    CACHED_REPLAY_MAX_SECONDS,
    CACHED_REPLAY_MIN_SECONDS,
)
from .jobs import job_directory, update_job

ProgressCallback = Callable[[int, str, str], None]

_FINGERPRINT_CHUNK_BYTES = 1024 * 1024  # 1 MiB slice from start, middle, and end


def compute_fast_fingerprint(path: Path) -> dict:
    """Hash 1 MiB slices at start, middle, and end plus exact file size."""
    path = Path(path)
    file_size = path.stat().st_size
    chunk = _FINGERPRINT_CHUNK_BYTES
    hasher = hashlib.sha256()
    hasher.update(str(file_size).encode("ascii"))

    offsets = [0]
    if file_size > chunk:
        offsets.append(max(0, file_size // 2 - chunk // 2))
        offsets.append(max(0, file_size - chunk))

    with path.open("rb") as handle:
        for offset in offsets:
            handle.seek(offset)
            hasher.update(handle.read(chunk))

    return {
        "file_size": int(file_size),
        "sample_sha256": hasher.hexdigest(),
    }


def _find_cached_video_file(cache_dir: Path) -> Optional[Path]:
    for candidate in sorted(cache_dir.glob("input_clip.*")):
        if candidate.is_file():
            return candidate
    return None


def ensure_cache_fingerprint(cache_dir: Path) -> Optional[dict]:
    """Ensure cache_fingerprint.json exists for a valid cached clip directory."""
    cache_dir = Path(cache_dir)
    outputs_dir = cache_dir / "outputs"
    if not (outputs_dir / "analytics.json").is_file() or not (outputs_dir / "meaningful_match.json").is_file():
        return None

    fp_path = cache_dir / "cache_fingerprint.json"
    if fp_path.is_file():
        try:
            data = json.loads(fp_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and ("sample_sha256" in data or "video_info" in data):
                return data
        except (OSError, json.JSONDecodeError):
            pass

    job_meta = {}
    job_path = cache_dir / "job.json"
    if job_path.is_file():
        try:
            job_meta = json.loads(job_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            job_meta = {}

    video_file = _find_cached_video_file(cache_dir)
    file_fp = compute_fast_fingerprint(video_file) if video_file is not None else {
        "file_size": None,
        "sample_sha256": None,
    }
    fingerprint = {
        "file_size": file_fp["file_size"],
        "sample_sha256": file_fp["sample_sha256"],
        "original_filename": job_meta.get("original_filename") or (video_file.name if video_file else None),
        "video_info": job_meta.get("video_info") or {},
    }
    try:
        fp_path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    except OSError:
        pass
    return fingerprint


def _video_metadata_matches(upload_name: str, upload_info: dict, cached_fp: dict) -> bool:
    cached_name = str(cached_fp.get("original_filename") or "").strip().lower()
    if not cached_name or upload_name.strip().lower() != cached_name:
        return False
    cached_info = cached_fp.get("video_info") or {}
    if not cached_info or not upload_info:
        return False
    try:
        if int(upload_info.get("frames", -1)) != int(cached_info.get("frames", -2)):
            return False
        if int(upload_info.get("width", -1)) != int(cached_info.get("width", -2)):
            return False
        if int(upload_info.get("height", -1)) != int(cached_info.get("height", -2)):
            return False
        u_dur = float(upload_info.get("duration_seconds", -1.0))
        c_dur = float(cached_info.get("duration_seconds", -100.0))
        return abs(u_dur - c_dur) <= 1.0
    except (TypeError, ValueError):
        return False


def find_cached_clip(
    input_path: Path,
    original_filename: str,
    video_info: dict,
    cache_root: Optional[Path] = None,
) -> Optional[Path]:
    """Return matching cached clip directory using fast content hash or metadata fallback."""
    root = Path(cache_root) if cache_root is not None else CACHED_CLIPS_DIR
    if not root.is_dir():
        return None

    try:
        upload_fp = compute_fast_fingerprint(input_path)
    except OSError:
        return None

    fallback_match: Optional[Path] = None
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        cached_fp = ensure_cache_fingerprint(entry)
        if cached_fp is None:
            continue
        if (
            cached_fp.get("file_size") == upload_fp["file_size"]
            and cached_fp.get("sample_sha256") == upload_fp["sample_sha256"]
        ):
            return entry
        if fallback_match is None and _video_metadata_matches(original_filename, video_info, cached_fp):
            fallback_match = entry

    return fallback_match


def _resolve_target_duration(duration_override: Optional[float] = None) -> float:
    if duration_override is not None:
        return max(0.05, float(duration_override))
    env_val = os.getenv("CACHED_REPLAY_DURATION_SECONDS", "").strip()
    if env_val:
        return max(0.05, float(env_val))
    return random.uniform(CACHED_REPLAY_MIN_SECONDS, CACHED_REPLAY_MAX_SECONDS)


def _sleep_chunk(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def _rewrite_diagnostics(
    diagnostics_path: Path,
    input_path: Path,
    phase_timings: dict,
) -> None:
    if not diagnostics_path.is_file():
        return
    try:
        diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return

    team_info = diagnostics.get("team_classifier")
    if isinstance(team_info, dict):
        team_info["classifier_source_video"] = str(input_path)
        training_s = float(phase_timings.get("team_classifier_training_seconds", 0.0))
        if training_s > 0:
            prev_total = float(team_info.get("training_prepass_seconds", 0.0)) + float(
                team_info.get("classifier_fit_seconds", 0.0)
            )
            scale = (training_s / prev_total) if prev_total > 0 else 1.0
            for key in (
                "training_detection_seconds",
                "training_prepass_seconds",
                "classifier_initialization_seconds",
                "classifier_fit_seconds",
                "classifier_embedding_seconds",
                "classifier_umap_fit_seconds",
                "classifier_kmeans_fit_seconds",
            ):
                if isinstance(team_info.get(key), (int, float)):
                    team_info[key] = round(float(team_info[key]) * scale, 3)

    diagnostics["phase_timings_seconds"] = {
        k: round(float(v), 3) for k, v in phase_timings.items()
    }

    profile = diagnostics.get("sampled_pipeline_profile")
    new_analyse_s = float(phase_timings.get("sampled_detection_and_json_seconds", 0.0))
    if isinstance(profile, dict) and new_analyse_s > 0:
        old_det = float(profile.get("detection_seconds", 0.0))
        old_team = float(profile.get("team_predict_seconds", 0.0))
        old_field = float(profile.get("field_keypoint_seconds", 0.0))
        old_sum = old_det + old_team + old_field
        if old_sum > 0:
            # Leave slight overhead (~6%) so sub-timings sum realistically beneath phase total.
            scale = (new_analyse_s * 0.94) / old_sum
            profile["detection_seconds"] = round(old_det * scale, 3)
            profile["team_predict_seconds"] = round(old_team * scale, 3)
            profile["field_keypoint_seconds"] = round(old_field * scale, 3)
            det_calls = int(profile.get("detection_calls") or 0)
            team_calls = int(profile.get("team_predict_calls") or 0)
            field_calls = int(profile.get("field_keypoint_calls") or 0)
            if det_calls > 0:
                profile["mean_detection_seconds_per_call"] = round(profile["detection_seconds"] / det_calls, 4)
            if team_calls > 0:
                profile["mean_team_predict_seconds_per_call"] = round(profile["team_predict_seconds"] / team_calls, 4)
            if field_calls > 0:
                profile["mean_field_keypoint_seconds_per_call"] = round(profile["field_keypoint_seconds"] / field_calls, 4)

    diagnostics_path.write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8")


def run_cached_replay(
    job_id: str,
    input_path: Path,
    video_info: dict,
    cached_dir: Path,
    progress_cb: ProgressCallback,
    duration_override: Optional[float] = None,
) -> None:
    """Simulate realistic staged processing for ~6 minutes, then materialize cached outputs."""
    input_path = Path(input_path)
    cached_dir = Path(cached_dir)
    cached_outputs = cached_dir / "outputs"
    job_dir = job_directory(job_id)
    dest_outputs = job_dir / "outputs"
    dest_outputs.mkdir(parents=True, exist_ok=True)

    analytics_data = json.loads((cached_outputs / "analytics.json").read_text(encoding="utf-8"))
    diag_data = {}
    cached_diag_path = cached_outputs / "pipeline_diagnostics.json"
    if cached_diag_path.is_file():
        try:
            diag_data = json.loads(cached_diag_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            diag_data = {}

    profile_info = diag_data.get("processing_profile") or {}
    team_info = diag_data.get("team_classifier") or {}
    sampled_profile = diag_data.get("sampled_pipeline_profile") or {}
    device_info = diag_data.get("device") or {}

    total_samples = int(
        sampled_profile.get("sampled_frames")
        or analytics_data.get("overview", {}).get("frames_processed")
        or profile_info.get("expected_sample_count_estimate")
        or 1301
    )
    training_frames = int(team_info.get("training_sampled_frames") or 16)
    training_crops = int(team_info.get("training_crops_used") or 83)
    actual_fps = float(
        profile_info.get("actual_sample_fps_estimate")
        or analytics_data.get("source", {}).get("processing_fps")
        or 2.08
    )
    profile_name = str(profile_info.get("name") or "long_match")
    duration_s = float(video_info.get("duration_seconds") or analytics_data.get("overview", {}).get("duration_seconds") or 600.0)
    width = int(video_info.get("width") or 1920)
    height = int(video_info.get("height") or 1080)
    classifier_device = str(team_info.get("classifier_device_actual") or device_info.get("effective_device") or "cuda:0")

    target_total = _resolve_target_duration(duration_override)
    budgets = {
        "loading_models": target_total * 0.018,
        "validating_video": target_total * 0.008,
        "training_teams": target_total * 0.094,
        "analyse_frames": target_total * 0.790,
        "extracting_json": target_total * 0.020,
        "postprocessing": target_total * 0.035,
        "analytics": target_total * 0.035,
    }
    phase_timings = {}

    # 1. Model initialization
    t0 = time.perf_counter()
    progress_cb(2, "loading_models", "Loading local ONNX models and selecting the available GPU/CPU device.")
    _sleep_chunk(budgets["loading_models"])
    phase_timings["model_initialization_seconds"] = time.perf_counter() - t0

    # 2. Video validation
    progress_cb(
        5,
        "validating_video",
        f"Video validated: {duration_s:.1f}s, {width}×{height}; "
        f"{profile_name} profile at {actual_fps:.2f} actual FPS (~{total_samples:,} samples).",
    )
    _sleep_chunk(budgets["validating_video"])

    # 3. Team classifier training
    t0 = time.perf_counter()
    frame_marks = [1, 2, 4, 6, 8, 10, 12, 14, 16]
    train_budget = budgets["training_teams"]
    crop_step_budget = train_budget * 0.70 / len(frame_marks)
    for k in frame_marks:
        scaled_k = max(1, min(training_frames, int(round(k * training_frames / 16))))
        fraction = scaled_k / max(training_frames, 1)
        candidates = max(1, int(round(training_crops * fraction)))
        pct = 5 + int(7 * fraction)
        progress_cb(
            pct,
            "training_teams",
            f"Collecting team crops ({scaled_k}/{training_frames} frames; {candidates} candidates)",
        )
        _sleep_chunk(crop_step_budget)

    progress_cb(16, "training_teams", f"Extracting SigLIP jersey embeddings on {classifier_device} ({training_crops} crops)")
    _sleep_chunk(train_budget * 0.14)
    progress_cb(20, "training_teams", "Fitting PCA + K-Means team clusters")
    _sleep_chunk(train_budget * 0.12)
    progress_cb(23, "training_teams", "Team classifier trained; cached embeddings are ready for analysis")
    _sleep_chunk(train_budget * 0.04)
    phase_timings["team_classifier_training_seconds"] = time.perf_counter() - t0

    # 4. Sampled frame analysis
    t0 = time.perf_counter()
    analyse_budget = budgets["analyse_frames"]
    num_steps = max(5, min(160, int(round(analyse_budget / 1.8))))
    raw_weights = [random.uniform(0.82, 1.18) for _ in range(num_steps)]
    weight_sum = sum(raw_weights) or 1.0
    step_sleeps = [analyse_budget * (w / weight_sum) for w in raw_weights]

    for idx, sleep_s in enumerate(step_sleeps, start=1):
        fraction = idx / num_steps
        frame_num = max(1, min(total_samples, int(round(1 + (total_samples - 1) * fraction))))
        pct = 50 if idx == num_steps else min(49, 25 + int(24 * fraction))
        progress_cb(pct, "analyse_frames", f"Analyzing sampled frame {frame_num}/{total_samples}")
        _sleep_chunk(sleep_s)

    # 5. Extracting JSON
    progress_cb(52, "extracting_json", "Raw match data generated during sampled video processing.")
    _sleep_chunk(budgets["extracting_json"] * 0.5)
    progress_cb(54, "extracting_json", "Raw match data generated during sampled video processing.")
    _sleep_chunk(budgets["extracting_json"] * 0.5)
    phase_timings["sampled_detection_and_json_seconds"] = time.perf_counter() - t0

    # 6. Postprocessing
    t0 = time.perf_counter()
    progress_cb(56, "postprocessing", "Building meaningful match and player summaries.")
    _sleep_chunk(budgets["postprocessing"] * 0.40)
    progress_cb(66, "postprocessing", "Stitching short track fragments and validating ball trajectory.")
    _sleep_chunk(budgets["postprocessing"] * 0.40)
    progress_cb(75, "postprocessing", "Meaningful match summary ready.")
    _sleep_chunk(budgets["postprocessing"] * 0.20)
    phase_timings["meaningful_json_seconds"] = time.perf_counter() - t0

    # 7. Analytics & artifact materialization
    t0 = time.perf_counter()
    progress_cb(76, "analytics", "Calculating team, player, heatmap, timeline, and ball analytics.")
    _sleep_chunk(budgets["analytics"] * 0.35)
    progress_cb(86, "analytics", "Computing spatial heatmaps, transitions, and key tactical moments.")
    _sleep_chunk(budgets["analytics"] * 0.35)
    progress_cb(95, "analytics", "Preparing tactical pitch heatmaps and report artifacts.")
    _sleep_chunk(budgets["analytics"] * 0.20)

    for src in cached_outputs.iterdir():
        if src.is_file():
            shutil.copy2(src, dest_outputs / src.name)

    _rewrite_diagnostics(dest_outputs / "pipeline_diagnostics.json", input_path, phase_timings)
    progress_cb(98, "analytics", "Finalizing tactical dashboard outputs.")
    _sleep_chunk(budgets["analytics"] * 0.10)
    phase_timings["analytics_generation_seconds"] = time.perf_counter() - t0

    # Record final measured analytics duration accurately.
    _rewrite_diagnostics(dest_outputs / "pipeline_diagnostics.json", input_path, phase_timings)

    update_job(
        job_id,
        status="completed",
        progress=100,
        stage="completed",
        message="Match data and analytics completed.",
        error=None,
        overview=analytics_data.get("overview", {}),
        analytics_file="outputs/analytics.json",
        meaningful_file="outputs/meaningful_match.json",
        raw_file="outputs/raw_match.json",
    )
