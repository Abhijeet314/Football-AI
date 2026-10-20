import json
from pathlib import Path
from app.analytics.engine import build_analytics
from app.analytics.postprocess import build_meaningful_match_json

def test_analytics_shape_and_sanity():
    raw = {
        "metadata": {"video":"sample.mp4", "original_fps":25, "processed_fps":5,
                     "total_frames":5,"sampled_frames_expected":1,"frames_processed":1,
                     "pitch_coordinate_system":{"width":12000,"height":7000}},
        "frames":[{"frame":0,"timestamp":0.0,
                    "players":[{"track_id":1,"team":0,"x":3000,"y":2000},
                               {"track_id":2,"team":1,"x":8000,"y":4000}],
                    "referees":[],"ball":{"x":5000,"y":3000,"confidence":0.8}}],
        "ball_trajectory":[{"frame":0,"timestamp":0.0,"x":5000,"y":3000,"confidence":0.8}],
        "diagnostics":{}
    }
    meaningful = build_meaningful_match_json(raw)
    analytics = build_analytics(meaningful)
    assert analytics["overview"]["unique_player_tracks"] == 2
    assert analytics["overview"]["player_observations"] == 2
    assert analytics["teams"]["team_0"]["player_tracks"] == 1
    assert analytics["teams"]["team_1"]["player_tracks"] == 1
    assert analytics["ball_analytics"]["coordinate_scale_validated"] is False
    # A single sampled timestamp cannot establish duration/coverage for possession.
    assert analytics["advanced"]["possession"]["status"] == "insufficient_coverage"
    assert analytics["advanced"]["possession"]["team_0_possession_pct_of_assigned_time"] is None
    assert analytics["advanced"]["possession"]["team_1_possession_pct_of_assigned_time"] is None
    assert analytics["advanced"]["physical_movement"]["pitch_scale_validated"] is False
    assert analytics["advanced"]["events"]["confirmed_goals"] is None
    assert analytics["advanced"]["events"]["xg_model"]["status"] == "not_configured"
    assert analytics["advanced"]["status_manifest"]
