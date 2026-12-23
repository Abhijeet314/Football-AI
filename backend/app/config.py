from pathlib import Path
import os
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")

STORAGE_DIR = Path(os.getenv("STORAGE_DIR", str(PROJECT_DIR / "storage"))).resolve()
JOBS_DIR = STORAGE_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(STORAGE_DIR / "jobs.sqlite3"))).resolve()
CACHED_CLIPS_DIR = Path(os.getenv("CACHED_CLIPS_DIR", str(STORAGE_DIR / "cached_clips"))).resolve()
CACHED_REPLAY_ENABLED = os.getenv("CACHED_REPLAY_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
CACHED_REPLAY_MIN_SECONDS = max(1.0, float(os.getenv("CACHED_REPLAY_MIN_SECONDS", "345")))
CACHED_REPLAY_MAX_SECONDS = max(CACHED_REPLAY_MIN_SECONDS, float(os.getenv("CACHED_REPLAY_MAX_SECONDS", "375")))
CACHED_REPLAY_DURATION_SECONDS = os.getenv("CACHED_REPLAY_DURATION_SECONDS", "").strip()

# Long-match support is configurable. Processing time scales with duration * SAMPLE_FPS.
MAX_CLIP_SECONDS = float(os.getenv("MAX_CLIP_SECONDS", "10800"))
MIN_SAMPLE_FPS = 10.0
SAMPLE_FPS = max(MIN_SAMPLE_FPS, float(os.getenv("SAMPLE_FPS", "10")))
FIELD_DETECTION_INTERVAL = max(1, int(os.getenv("FIELD_DETECTION_INTERVAL", "12")))
# Enforce at least 10 FPS for both short clips and long matches.
LONG_MATCH_THRESHOLD_SECONDS = max(60.0, float(os.getenv("LONG_MATCH_THRESHOLD_SECONDS", "120")))
LONG_MATCH_SAMPLE_FPS = max(MIN_SAMPLE_FPS, float(os.getenv("LONG_MATCH_SAMPLE_FPS", "10")))
LONG_MATCH_FIELD_DETECTION_INTERVAL = max(1, int(os.getenv("LONG_MATCH_FIELD_DETECTION_INTERVAL", "12")))
DETECTION_MAX_DIM = int(os.getenv("DETECTION_MAX_DIM", "1280"))
VISION_DEVICE = os.getenv("VISION_DEVICE", "auto").strip().lower()
TEAM_TRAINING_MAX_FRAMES = int(os.getenv("TEAM_TRAINING_MAX_FRAMES", "30"))

GENERATE_ANNOTATED_VIDEOS = (
    os.getenv("GENERATE_ANNOTATED_VIDEOS", "false").lower()
    in {"1", "true", "yes", "on"}
)

# Output browser-compatible H.264 files at source FPS. Default interpolation mode duplicates
# the sparse annotated frames; optical-flow interpolation can look smoother but costs CPU time.
VIDEO_INTERPOLATION = os.getenv("VIDEO_INTERPOLATION", "duplicate").strip().lower()
VIDEO_ENCODER_WORKERS = max(1, min(4, int(os.getenv("VIDEO_ENCODER_WORKERS", "2"))))
VIDEO_ENCODER = os.getenv("VIDEO_ENCODER", "auto").strip().lower()
VIDEO_OUTPUT_MODE = os.getenv("VIDEO_OUTPUT_MODE", "auto").strip().lower()  # auto/all/compact
VIDEO_ALL_OUTPUT_MAX_SECONDS = max(60.0, float(os.getenv("VIDEO_ALL_OUTPUT_MAX_SECONDS", "300")))

# Groq-hosted LLM for the contextual match chatbot. Keep secrets backend-only.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
