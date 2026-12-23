from __future__ import annotations
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable
import cv2
from .config import (JOBS_DIR, MAX_CLIP_SECONDS, SAMPLE_FPS, FIELD_DETECTION_INTERVAL,
                     VIDEO_ENCODER_WORKERS, VIDEO_INTERPOLATION, VIDEO_ENCODER, DETECTION_MAX_DIM,
                     VIDEO_OUTPUT_MODE, VIDEO_ALL_OUTPUT_MAX_SECONDS, GENERATE_ANNOTATED_VIDEOS,
                     LONG_MATCH_THRESHOLD_SECONDS, LONG_MATCH_SAMPLE_FPS,
                     LONG_MATCH_FIELD_DETECTION_INTERVAL, CACHED_REPLAY_ENABLED)
from .device import get_device_info
from .video_utils import convert_video_to_browser_mp4
from .jobs import get_job, job_directory, update_job
from .cached_replay import find_cached_clip, run_cached_replay
from .analytics.postprocess import build_meaningful_match_json
from .analytics.engine import build_analytics

# The notebook pipeline uses module-level model/classifier globals. Serialize jobs so
# two uploads cannot overwrite the current TeamClassifier while another clip runs.
_PROCESSING_LOCK = threading.Lock()
ProgressCallback = Callable[[int, str, str], None]


def probe_video(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("The uploaded file could not be opened as a video.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0 or frames <= 0 or width <= 0 or height <= 0:
            raise ValueError("The video metadata is invalid or the codec is unsupported.")
        duration = frames / fps
        if duration > MAX_CLIP_SECONDS + max(0.15, 1.0/fps):
            raise ValueError(f"Video is {duration:.2f}s long; upload a clip of at most {MAX_CLIP_SECONDS:.0f} seconds.")
        return {"fps": fps, "frames": frames, "width": width, "height": height,
                "duration_seconds": round(min(duration, MAX_CLIP_SECONDS), 3)}
    finally:
        cap.release()


def run_processing(job_id: str, input_path: str | Path) -> None:
    job_dir = job_directory(job_id)
    input_path = Path(input_path)

    def progress(percent: int, stage: str, message: str):
        update_job(job_id, status="processing", progress=max(0, min(99, int(percent))),
                   stage=stage, message=message, error=None)

    phase_timings = {}
    try:
        with _PROCESSING_LOCK:
            if CACHED_REPLAY_ENABLED:
                record = get_job(job_id) or {}
                existing_video_info = record.get("video_info") or probe_video(input_path)
                cached_dir = find_cached_clip(
                    input_path,
                    str(record.get("original_filename") or input_path.name),
                    existing_video_info,
                )
                if cached_dir is not None:
                    run_cached_replay(
                        job_id=job_id,
                        input_path=input_path,
                        video_info=existing_video_info,
                        cached_dir=cached_dir,
                        progress_cb=progress,
                    )
                    return

            stage_started = time.perf_counter()
            update_job(job_id, status="processing", progress=2, stage="loading_models",
                       message="Loading local ONNX models and selecting the available GPU/CPU device.", error=None)
            from .pipeline import notebook_pipeline as pipe
            pipe.initialize_models()
            phase_timings["model_initialization_seconds"] = round(time.perf_counter() - stage_started, 3)

            video_info = probe_video(input_path)
            duration_seconds = float(video_info["duration_seconds"])
            if duration_seconds >= LONG_MATCH_THRESHOLD_SECONDS:
                effective_sample_fps = LONG_MATCH_SAMPLE_FPS
                effective_field_interval = LONG_MATCH_FIELD_DETECTION_INTERVAL
                processing_profile = "long_match"
            else:
                effective_sample_fps = SAMPLE_FPS
                effective_field_interval = FIELD_DETECTION_INTERVAL
                processing_profile = "short_clip"
            effective_sample_fps = max(10.0, float(effective_sample_fps))
            effective_stride = max(1, int(float(video_info["fps"]) // effective_sample_fps))
            effective_actual_fps = float(video_info["fps"]) / effective_stride
            expected_samples = (int(video_info["frames"]) + effective_stride - 1) // effective_stride
            progress(5, "validating_video",
                     f"Video validated: {duration_seconds:.1f}s, {video_info['width']}×{video_info['height']}; "
                     f"{processing_profile} profile at {effective_actual_fps:.2f} actual FPS (~{expected_samples:,} samples).")

            stage_started = time.perf_counter()
            classifier_info = pipe.fit_team_classifier(
                str(input_path), progress_callback=progress,
                training_stride=int(os.getenv("TEAM_TRAINING_STRIDE", "15")),
                sample_fps=effective_sample_fps,
            )
            phase_timings["team_classifier_training_seconds"] = round(time.perf_counter() - stage_started, 3)
            videos_dir = job_dir / "outputs" / "videos"
            if GENERATE_ANNOTATED_VIDEOS:
                videos_dir.mkdir(parents=True, exist_ok=True)
            # The analysis pass performs sampled detection/tracking once and
            # writes raw_match.json from the same in-memory results. Video rendering
            # is optional and does not control whether JSON is produced.
            raw_path = job_dir / "outputs" / "raw_match.json"
            stage_started = time.perf_counter()
            video_paths = pipe.generate_sports_annotation_videos(
                source_video_path=str(input_path),
                output_dir=str(videos_dir),
                max_seconds=MAX_CLIP_SECONDS,
                progress_callback=progress,
                sample_fps=effective_sample_fps,
                field_detection_interval=effective_field_interval,
                raw_json_path=str(raw_path),
                video_output_mode=VIDEO_OUTPUT_MODE,
                render_videos=GENERATE_ANNOTATED_VIDEOS,
            )
            phase_timings["sampled_detection_and_json_seconds"] = round(time.perf_counter() - stage_started, 3)
            pipeline_profile = pipe.get_last_pipeline_diagnostics() if hasattr(pipe, "get_last_pipeline_diagnostics") else {}

            original_encoding_info = None
            if GENERATE_ANNOTATED_VIDEOS:
                # Transcode intermediate MP4V files to H.264 for browser playback, and convert the
                # sampled cadence (e.g. 5 FPS) to the source FPS. The default repeats sample frames;
                # optional optical interpolation is smoother but more expensive.
                progress(76, "encoding_videos", "Encoding browser-compatible H.264 video outputs.")
                stage_started = time.perf_counter()
                encoded_paths = {}
                futures = {}
                with ThreadPoolExecutor(max_workers=VIDEO_ENCODER_WORKERS) as pool:
                    for key, value in video_paths.items():
                        source_video = Path(value)
                        target_video = source_video.with_name(source_video.stem + "_browser.mp4")
                        futures[pool.submit(
                            convert_video_to_browser_mp4, source_video, target_video, video_info["fps"],
                            include_audio=False, interpolation=VIDEO_INTERPOLATION, preferred_encoder=VIDEO_ENCODER,
                            delete_source=True,
                        )] = key
                    for future in as_completed(futures):
                        key = futures[future]
                        result = future.result()
                        encoded_paths[key] = result["path"]
                video_paths = encoded_paths
                original_preview = videos_dir / "00_original_preview.mp4"
                original_encoding_info = convert_video_to_browser_mp4(
                    input_path, original_preview, video_info["fps"], include_audio=True,
                    interpolation="duplicate", preferred_encoder=VIDEO_ENCODER,
                )
                phase_timings["browser_video_encoding_seconds"] = round(time.perf_counter() - stage_started, 3)

            progress(52, "extracting_json", "Raw match data generated during sampled video processing.")
            meaningful_path = job_dir / "outputs" / "meaningful_match.json"
            progress(56, "postprocessing", "Building meaningful match and player summaries.")
            stage_started = time.perf_counter()
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            meaningful = build_meaningful_match_json(raw)
            meaningful_path.write_text(json.dumps(meaningful, indent=2, ensure_ascii=False), encoding="utf-8")
            phase_timings["meaningful_json_seconds"] = round(time.perf_counter() - stage_started, 3)

            analytics_path = job_dir / "outputs" / "analytics.json"
            progress(76, "analytics", "Calculating team, player, heatmap, timeline, and ball analytics.")
            stage_started = time.perf_counter()
            analytics = build_analytics(meaningful)
            analytics_path.write_text(json.dumps(analytics, indent=2, ensure_ascii=False), encoding="utf-8")
            phase_timings["analytics_generation_seconds"] = round(time.perf_counter() - stage_started, 3)

            video_manifest = []
            if GENERATE_ANNOTATED_VIDEOS:
                video_titles = {
                    "tracking": "Player tracking",
                    "pitch_overlay": "Pitch overlay",
                    "radar": "Tactical radar",
                    "voronoi": "Team control map",
                    "blended_voronoi": "Blended team control",
                    "ball_trajectory": "Ball trajectory",
                }
                video_manifest = [{"key": "original", "title": "Original video", "filename": original_preview.name}]
                for key, path_value in video_paths.items():
                    video_manifest.append({"key": key, "title": video_titles.get(key, key.replace("_", " ").title()),
                                           "filename": Path(path_value).name})
            (job_dir / "outputs" / "video_manifest.json").write_text(
                json.dumps(video_manifest, indent=2), encoding="utf-8")
            (job_dir / "outputs" / "pipeline_diagnostics.json").write_text(
                json.dumps({"video_info": video_info, "team_classifier": classifier_info,
                            "device": get_device_info(), "phase_timings_seconds": phase_timings,
                            "processing_profile": {"name": processing_profile,
                                                    "requested_sample_fps": effective_sample_fps,
                                                    "actual_sample_fps_estimate": effective_actual_fps,
                                                    "frame_stride_estimate": effective_stride,
                                                    "field_detection_interval_samples": effective_field_interval,
                                                    "expected_sample_count_estimate": expected_samples},
                            "sampled_pipeline_profile": pipeline_profile,
                            "inference_settings": {"sample_fps_requested": effective_sample_fps,
                                                    "sample_fps_actual_estimate": effective_actual_fps,
                                                    "frame_stride_estimate": effective_stride,
                                                    "field_detection_interval": effective_field_interval,
                                                    "processing_profile": processing_profile,
                                                    "long_match_threshold_seconds": LONG_MATCH_THRESHOLD_SECONDS,
                                                    "long_match_sample_fps": LONG_MATCH_SAMPLE_FPS,
                                                    "detection_max_dim": DETECTION_MAX_DIM,
                                                    "team_votes_per_track": int(os.getenv("TEAM_VOTES_PER_TRACK", "1")),
                                                    "team_training_max_crops": int(os.getenv("TEAM_TRAINING_MAX_CROPS", "120")),
                                                    "video_interpolation": VIDEO_INTERPOLATION,
                                                    "video_encoder_workers": VIDEO_ENCODER_WORKERS,
                                                    "output_encoder": VIDEO_ENCODER,
                                                    "video_output_mode_requested": VIDEO_OUTPUT_MODE,
                                                    "video_all_output_max_seconds": VIDEO_ALL_OUTPUT_MAX_SECONDS,
                                                    "video_output_mode_actual": pipeline_profile.get("video_output_mode", VIDEO_OUTPUT_MODE),
                                                    "annotated_video_rendering_enabled": GENERATE_ANNOTATED_VIDEOS},
                            "browser_video_encoding": original_encoding_info,
                            "local_models": {"player": os.getenv("PLAYER_MODEL_FILE", "player_detection_model.onnx"),
                                             "pitch": os.getenv("FIELD_MODEL_FILE", "field_detection_model.onnx"),
                                             "providers": {"player": getattr(pipe.PLAYER_DETECTION_MODEL, "providers", []),
                                                           "pitch": getattr(pipe.FIELD_DETECTION_MODEL, "providers", [])}}},
                           indent=2), encoding="utf-8")

            update_job(job_id, status="completed", progress=100, stage="completed",
                       message="Match data and analytics completed.", error=None,
                       overview=analytics.get("overview", {}),
                       analytics_file="outputs/analytics.json",
                       meaningful_file="outputs/meaningful_match.json",
                       raw_file="outputs/raw_match.json")
    except Exception as exc:
        # Avoid returning secrets or stack traces to the browser; full details go to server logs.
        import traceback
        traceback.print_exc()
        update_job(job_id, status="failed", progress=100, stage="failed",
                   message="Processing failed. See the error below and backend terminal for details.",
                   error=f"{type(exc).__name__}: {exc}")
