from pathlib import Path
import json
import zipfile
from docx import Document

import app.jobs as jobs
from app.analytics.engine import build_analytics
from app.analytics.postprocess import build_meaningful_match_json
from app.analytics.moment_context import (
    _find_open_teammates,
    extract_enriched_key_moments,
    select_report_players,
)
from app.report_generator import generate_match_report


def _build_synthetic_match():
    """Create a minimal deterministic match with a close-contact turnover and an open teammate."""
    raw = {
        "metadata": {
            "video": "synth.mp4",
            "original_fps": 25,
            "processed_fps": 10,
            "total_frames": 250,
            "sampled_frames_expected": 10,
            "frames_processed": 10,
            "pitch_coordinate_system": {"width": 12000, "height": 7000},
        },
        "frames": [],
        "ball_trajectory": [],
        "diagnostics": {},
    }
    # Carrier #23 (T0) at (5000, 3500) -> loses ball to #27 (T1) at (5280, 3520) -> close duel!
    # Teammate #25 (T0) is wide open at (5600, 1200) with clear passing lane.
    # Teammate #26 (T0) is blocked by defender #30 (T1) standing directly between #23 and #26.
    for i in range(25):
        t = round(i * 0.1, 2)
        if i < 12:
            ball = {"x": 5020 + i * 5, "y": 3500, "confidence": 0.9}
        else:
            ball = {"x": 5300 + (i - 12) * 35, "y": 3520, "confidence": 0.9}
        players = [
            {"track_id": 23, "team": 0, "x": 5000 + i * 5, "y": 3500},
            {"track_id": 25, "team": 0, "x": 5600, "y": 1200},
            {"track_id": 26, "team": 0, "x": 7500, "y": 3500},
            {"track_id": 27, "team": 1, "x": 5500 - min(i, 12) * 20, "y": 3520},
            {"track_id": 30, "team": 1, "x": 6200, "y": 3500},
            {"track_id": 31, "team": 1, "x": 9200, "y": 2600},
        ]
        raw["frames"].append({"frame": i * 2, "timestamp": t, "players": players, "referees": [], "ball": ball})
        raw["ball_trajectory"].append({"frame": i * 2, "timestamp": t, **ball})

    meaningful = build_meaningful_match_json(raw)
    analytics = build_analytics(meaningful)
    return raw, meaningful, analytics


def test_open_teammate_excludes_blocked_passing_lane():
    carrier = {"track_id": 23, "team": 0, "x": 5000.0, "y": 3500.0}
    players = [
        carrier,
        {"track_id": 25, "team": 0, "x": 5600.0, "y": 1200.0},  # Open & clear lane
        {"track_id": 26, "team": 0, "x": 7500.0, "y": 3500.0},  # Blocked by #30
        {"track_id": 27, "team": 1, "x": 5280.0, "y": 3520.0},
        {"track_id": 30, "team": 1, "x": 6200.0, "y": 3500.0},  # Sits on lane 23->26
    ]
    options = _find_open_teammates(carrier, players, 12000.0, 7000.0)
    option_ids = [o["track_id"] for o in options]
    assert 25 in option_ids
    assert 26 not in option_ids


def test_extract_enriched_moments_classifies_close_duel():
    _, meaningful, analytics = _build_synthetic_match()
    # Inject a deterministic turnover event matching #23 -> #27 close duel
    analytics["advanced"]["events"]["candidate_turnovers"] = [
        {
            "type": "candidate_turnover",
            "timestamp_seconds": 1.2,
            "from_team": 0,
            "to_team": 1,
            "from_track_id": 23,
            "to_track_id": 27,
            "ball_displacement_units": 480.0,
            "confidence": "low",
            "confirmed": False,
        }
    ]
    moments = extract_enriched_key_moments(analytics, meaningful, max_moments=10)
    to_moment = next(m for m in moments if m["category"] == "Turnover")
    assert to_moment["mechanism"] == "close_contact_dispossession"
    assert to_moment["open_passing_options"]
    assert to_moment["open_passing_options"][0]["track_id"] == 25
    assert "#25" in to_moment["explanation"]
    assert len(select_report_players(analytics, meaningful)) >= 4


def test_generate_match_report_docx_offline_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "DATABASE_PATH", tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path / "jobs")
    jobs.init_database()
    jobs.create_job("deadbeef", "synth.mp4", "input_clip.mp4")
    jobs.update_job("deadbeef", status="completed", progress=100, video_info={"width": 1280, "height": 720, "fps": 25})

    raw, meaningful, analytics = _build_synthetic_match()
    analytics["advanced"]["events"]["candidate_turnovers"] = [
        {
            "type": "candidate_turnover",
            "timestamp_seconds": 1.2,
            "from_team": 0,
            "to_team": 1,
            "from_track_id": 23,
            "to_track_id": 27,
            "ball_displacement_units": 480.0,
            "confidence": "low",
            "confirmed": False,
        }
    ]
    out_dir = tmp_path / "jobs" / "deadbeef" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meaningful_match.json").write_text(json.dumps(meaningful), encoding="utf-8")
    (out_dir / "analytics.json").write_text(json.dumps(analytics), encoding="utf-8")

    # Monkeypatch job_directory inside report_generator too
    import app.report_generator as rg
    monkeypatch.setattr(rg, "job_directory", jobs.job_directory)
    monkeypatch.setattr(rg, "get_job", jobs.get_job)
    monkeypatch.setattr(rg, "GROQ_API_KEY", "")

    result = generate_match_report("deadbeef", refresh=True, use_llm=True)
    docx_path = out_dir / "match_report.docx"
    assert docx_path.is_file()
    assert result["narrative_mode"] == "metrics_fallback"
    assert result["moments_included"] >= 1
    assert result["players_included"] >= 4

    doc = Document(str(docx_path))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                full_text += "\n" + c.text
    assert "Executive Tactical Summary" in full_text
    assert "Key Tactical Moments" in full_text
    assert "#25" in full_text

    with zipfile.ZipFile(docx_path) as z:
        media = [n for n in z.namelist() if n.startswith("word/media/")]
    assert len(media) >= 2


def test_jetson_font_fallback_and_main_report_endpoints(tmp_path, monkeypatch):
    import app.main as main_mod
    import app.report_generator as rg

    # Simulate Linux/Jetson container without installed TrueType fonts
    rg._load_font.cache_clear()
    monkeypatch.setattr(rg.os.path, "isfile", lambda _path: False)
    font_regular = rg._load_font(20, bold=False)
    font_bold = rg._load_font(20, bold=True)
    assert font_regular is not None
    assert font_bold is not None
    rg._load_font.cache_clear()

    # Set up a completed synthetic job and verify FastAPI route handlers directly
    monkeypatch.setattr(jobs, "DATABASE_PATH", tmp_path / "jobs.sqlite3")
    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path / "jobs")
    jobs.init_database()
    jobs.create_job("cafebabe", "jetson_clip.mp4", "input_clip.mp4")
    jobs.update_job("cafebabe", status="completed", progress=100, video_info={"width": 1280, "height": 720, "fps": 25})

    _, meaningful, analytics = _build_synthetic_match()
    analytics["advanced"]["events"]["candidate_turnovers"] = [
        {
            "type": "candidate_turnover",
            "timestamp_seconds": 1.2,
            "from_team": 0,
            "to_team": 1,
            "from_track_id": 23,
            "to_track_id": 27,
            "ball_displacement_units": 480.0,
            "confidence": "low",
            "confirmed": False,
        }
    ]
    out_dir = tmp_path / "jobs" / "cafebabe" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meaningful_match.json").write_text(json.dumps(meaningful), encoding="utf-8")
    (out_dir / "analytics.json").write_text(json.dumps(analytics), encoding="utf-8")

    monkeypatch.setattr(rg, "job_directory", jobs.job_directory)
    monkeypatch.setattr(rg, "get_job", jobs.get_job)
    monkeypatch.setattr(rg, "GROQ_API_KEY", "")
    monkeypatch.setattr(main_mod, "get_job", jobs.get_job)
    monkeypatch.setattr(main_mod, "job_directory", jobs.job_directory)

    km_res = main_mod.get_key_moments("cafebabe", refresh=True)
    assert km_res["moments_count"] >= 1
    assert isinstance(km_res["key_moments"], list)

    rep_res = main_mod.build_match_report("cafebabe", refresh=True, use_llm=False)
    assert rep_res["filename"] == "match_report.docx"
    assert rep_res["download_url"] == "/api/jobs/cafebabe/files/match_report.docx"

    file_resp = main_mod.download_job_file("cafebabe", "match_report.docx")
    assert file_resp.media_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    assert Path(file_resp.path).is_file()
