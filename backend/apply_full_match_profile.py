from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil
import sys

BACKEND_DIR = Path(__file__).resolve().parent
ENV_PATH = BACKEND_DIR / ".env"

# Update these values while preserving all API keys and unrelated settings.
PROFILE = {
    "MAX_CLIP_SECONDS": "5400",
    "MAX_UPLOAD_MB": "4096",
    "SAMPLE_FPS": "8",
    "LONG_MATCH_THRESHOLD_SECONDS": "120",
    "LONG_MATCH_SAMPLE_FPS": "2",
    "FIELD_DETECTION_INTERVAL": "12",
    "LONG_MATCH_FIELD_DETECTION_INTERVAL": "12",
    "DETECTION_MAX_DIM": "1280",
    "TEAM_TRAINING_STRIDE": "15",
    "TEAM_TRAINING_SAMPLE_FRAMES": "16",
    "TEAM_TRAINING_MAX_CROPS": "120",
    "TEAM_TRAINING_MAX_CROPS_PER_FRAME": "16",
    "TEAM_EMBEDDING_BATCH_SIZE": "4",
    "TEAM_EMBEDDING_CACHE_MAX_ITEMS": "1024",
    "TEAM_PREDICTION_BATCH_SIZE": "24",
    "TEAM_PREDICTION_FLUSH_INTERVAL_FRAMES": "8",
    "TEAM_VOTES_PER_TRACK": "1",
    "TRACKER_LOST_BUFFER_30FPS": "120",
    "TRACK_MINIMUM_CONSECUTIVE_FRAMES": "2",
    "TRACK_ACTIVATION_THRESHOLD": "0.25",
    "TRACK_MINIMUM_MATCHING_THRESHOLD": "0.80",
    "DETECTION_CONFIDENCE_FLOOR": "0.04",
    "TRACKING_DETECTION_MIN_CONFIDENCE": "0.10",
    "OTHER_DETECTION_MIN_CONFIDENCE": "0.28",
    "TRACKLET_STITCHING_ENABLED": "true",
    "TRACKLET_STITCH_MAX_GAP_SECONDS": "0.75",
    "TRACKLET_STITCH_MAX_DISTANCE_UNITS": "450",
    "TRACKLET_STITCH_MAX_SHORT_OBSERVATIONS": "2",
    "BALL_DETECTION_MIN_CONFIDENCE": "0.07",
    "BALL_BOOTSTRAP_MIN_CONFIDENCE": "0.15",
    "BALL_DISCONTINUITY_MIN_CONFIDENCE": "0.30",
    "BALL_CONTINUITY_MAX_GAP_SECONDS": "1.0",
    "BALL_MAX_COORDINATE_SPEED_PER_SECOND": "5000",
    "BALL_CONTINUITY_MARGIN_UNITS": "300",
    "BALL_MAX_CONTINUITY_STEP_UNITS": "3500",
    "POSSESSION_MIN_BALL_COVERAGE": "75",
    "POSSESSION_MIN_ASSIGNED_COVERAGE": "60",
    "GENERATE_ANNOTATED_VIDEOS": "false",
    "VISION_DEVICE": "cuda",
}


def main() -> int:
    if not ENV_PATH.is_file():
        print(f"No .env found at {ENV_PATH}")
        print("Create backend/.env with your optional GROQ_API_KEY, then run this script again.")
        return 2

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = ENV_PATH.with_name(f".env.before-full-match-{timestamp}")
    shutil.copy2(ENV_PATH, backup)

    lines = ENV_PATH.read_text(encoding="utf-8-sig").splitlines()
    emitted: set[str] = set()
    output: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            output.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key not in PROFILE:
            output.append(line)
            continue
        if key in emitted:
            # Remove duplicate assignments for managed keys to avoid ambiguity.
            continue
        prefix = line[: len(line) - len(line.lstrip())]
        output.append(f"{prefix}{key}={PROFILE[key]}")
        emitted.add(key)

    if output and output[-1].strip():
        output.append("")
    missing = [key for key in PROFILE if key not in emitted]
    if missing:
        output.extend(["# Full-match processing profile (managed by apply_full_match_profile.py)"])
        output.extend(f"{key}={PROFILE[key]}" for key in missing)
    ENV_PATH.write_text("\n".join(output).rstrip() + "\n", encoding="utf-8")

    print("Full-match profile applied successfully.")
    print(f"Backup created: {backup.name}")
    print("API keys and unrelated .env settings were preserved.")
    print("Short clips (<2 minutes): 8 FPS; longer videos: 2 FPS; max duration: 90 minutes; max upload: 4 GB.")
    print("Restart the backend for the settings to take effect.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
