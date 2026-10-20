from app.analytics.engine import build_analytics
from app.analytics.postprocess import build_meaningful_match_json


def _sample_meaningful():
    raw = {
        "metadata": {
            "video": "sample.mp4", "original_fps": 25, "processed_fps": 5,
            "total_frames": 15, "sampled_frames_expected": 3, "frames_processed": 3,
            "pitch_coordinate_system": {"width": 12000, "height": 7000},
        },
        "frames": [], "ball_trajectory": [], "diagnostics": {},
    }
    for i, t in enumerate((0.0, 0.2, 0.4)):
        raw["frames"].append({
            "frame": i * 5, "timestamp": t,
            "players": [
                {"track_id": 1, "team": 0, "x": 3000 + i * 450, "y": 2000},
                {"track_id": 2, "team": 1, "x": 8000, "y": 4000},
            ],
            "referees": [],
            "ball": {"x": 3000 + i * 450, "y": 2000, "confidence": 0.9},
        })
        raw["ball_trajectory"].append({
            "frame": i * 5, "timestamp": t,
            "x": 3000 + i * 450, "y": 2000, "confidence": 0.9,
        })
    return build_meaningful_match_json(raw)


def test_advanced_metric_catalog_and_caveats_present():
    analytics = build_analytics(_sample_meaningful())
    advanced = analytics["advanced"]
    assert advanced["schema_version"] == "2.0"
    assert advanced["status_manifest"]
    assert "ball_carries" in advanced
    assert "ball_zone_occupancy" in advanced
    assert "player_zone_transitions" in advanced
    assert advanced["events"]["confirmed_goals"] is None
    assert advanced["events"]["xg_model"]["status"] == "not_configured"
    assert advanced["physical_movement"]["pitch_scale_validated"] is False


def test_ball_and_player_zone_data_use_observed_points():
    analytics = build_analytics(_sample_meaningful())
    advanced = analytics["advanced"]
    assert advanced["ball_zone_occupancy"]["observed_ball_points"] == 3
    assert sum(z["observations"] for z in advanced["ball_zone_occupancy"]["zones"]) == 3
    assert "team_0" in advanced["player_zone_transitions"]["teams"]
    assert "team_1" in advanced["player_zone_transitions"]["teams"]
