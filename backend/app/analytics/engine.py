"""Analytics engine for the Intelligent Sports Analytics Assistant.

Input: the normalized/meaningful JSON emitted by football_postprocessing.py.
Output: dashboard-ready analytics JSON.

Important: the current pitch coordinates are in source coordinate units, not verified
metres. This module therefore does not label movement as metres, metres/second,
physical distance, possession, passes, shots, or xG.

Uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable
from .advanced import build_advanced_analytics


def _num(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _safe_div(a: float, b: float) -> float | None:
    return a / b if b else None


def _round(value: float | None, digits: int = 2) -> float | None:
    return round(value, digits) if value is not None and math.isfinite(value) else None


def _valid_xy(point: dict, width: float, height: float) -> bool:
    x, y = _num(point.get("x")), _num(point.get("y"))
    return x is not None and y is not None and 0 <= x <= width and 0 <= y <= height


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _mean_xy(points: Iterable[tuple[float, float]]) -> tuple[float, float] | None:
    pts = list(points)
    if not pts:
        return None
    return (mean(p[0] for p in pts), mean(p[1] for p in pts))


def _heatmap(points: list[tuple[float, float]], width: float, height: float,
             cols: int = 12, rows: int = 7) -> dict:
    """Count observed points in a rows x columns grid, row 0 being top of pitch."""
    cells = [[0 for _ in range(cols)] for _ in range(rows)]
    for x, y in points:
        col = min(cols - 1, max(0, int((x / width) * cols)))
        row = min(rows - 1, max(0, int((y / height) * rows)))
        cells[row][col] += 1
    return {"rows": rows, "columns": cols, "counts": cells,
            "unit": "player observations; not time-normalized"}


def _zone(x: float, y: float, width: float, height: float) -> str:
    # Names are spatial only. The attacking direction is not known.
    x_third = min(2, max(0, int((x / width) * 3)))
    y_lane = min(2, max(0, int((y / height) * 3)))
    horizontal = ["left_third", "middle_third", "right_third"][x_third]
    vertical = ["top_lane", "middle_lane", "bottom_lane"][y_lane]
    return f"{horizontal}_{vertical}"


def _movement_for_track(trajectory: list[dict], max_gap_seconds: float) -> dict:
    """Calculate only observed-coordinate displacement over short sampling gaps."""
    valid = []
    for item in trajectory:
        t, x, y = _num(item.get("timestamp")), _num(item.get("x")), _num(item.get("y"))
        if t is not None and x is not None and y is not None:
            valid.append((t, x, y))
    valid.sort(key=lambda p: p[0])
    path_units = 0.0
    accepted_segments = 0
    skipped_segments = 0
    speeds_units_s = []
    for a, b in zip(valid, valid[1:]):
        dt = b[0] - a[0]
        if dt <= 0:
            skipped_segments += 1
            continue
        if dt > max_gap_seconds:
            skipped_segments += 1
            continue
        d = _dist((a[1], a[2]), (b[1], b[2]))
        path_units += d
        accepted_segments += 1
        speeds_units_s.append(d / dt)
    covered_seconds = (valid[-1][0] - valid[0][0]) if len(valid) > 1 else 0.0
    return {
        "observed_path_length_coordinate_units": _round(path_units),
        "accepted_short_segments": accepted_segments,
        "skipped_segments": skipped_segments,
        "mean_segment_rate_coordinate_units_per_second": _round(mean(speeds_units_s)) if speeds_units_s else None,
        "median_segment_rate_coordinate_units_per_second": _round(median(speeds_units_s)) if speeds_units_s else None,
        "coordinate_scale_validated": False,
        "interpretation": "Experimental relative movement proxy only; not metres or a validated physical speed. It can be affected by tracking jitter and missed detections."
    }


def build_analytics(meaningful: dict, heatmap_cols: int = 12, heatmap_rows: int = 7,
                    timeline_window_seconds: float = 5.0,
                    max_movement_gap_seconds: float = 0.41) -> dict:
    """Build analytics summary for a meaningful-match JSON dictionary."""
    if not isinstance(meaningful, dict) or not isinstance(meaningful.get("players"), list):
        raise ValueError("Input must be meaningful match JSON with a 'players' list.")
    if heatmap_cols < 1 or heatmap_rows < 1:
        raise ValueError("Heatmap dimensions must be positive integers.")
    if timeline_window_seconds <= 0 or max_movement_gap_seconds <= 0:
        raise ValueError("Time-window settings must be greater than zero.")

    source = meaningful.get("source") or {}
    summary = meaningful.get("match_summary") or {}
    pitch = source.get("pitch_coordinate_system") or {}
    width = _num(pitch.get("width")) or 12000.0
    height = _num(pitch.get("height")) or 7000.0
    duration = _num(summary.get("duration_seconds")) or 0.0
    players = meaningful.get("players") or []
    frame_summary = meaningful.get("frame_summary") or []
    ball = meaningful.get("ball_summary") or {}

    # Prepare valid observations and enrich player-level statistics.
    processed_players = []
    valid_player_points_by_team: dict[int, list[tuple[float, float]]] = {0: [], 1: []}
    observations_by_team: Counter = Counter()
    zone_counts_by_team: dict[int, Counter] = {0: Counter(), 1: Counter()}
    for player in players:
        pid = player.get("track_id")
        team = player.get("team") if player.get("team") in (0, 1) else None
        trajectory = player.get("trajectory") or []
        valid_points = []
        valid_ts = []
        for point in trajectory:
            if _valid_xy(point, width, height):
                x, y = float(point["x"]), float(point["y"])
                valid_points.append((x, y))
                timestamp = _num(point.get("timestamp"))
                if timestamp is not None:
                    valid_ts.append(timestamp)
                if team in (0, 1):
                    valid_player_points_by_team[team].append((x, y))
                    zone_counts_by_team[team][_zone(x, y, width, height)] += 1
                    observations_by_team[team] += 1
        centre = _mean_xy(valid_points)
        xs, ys = [p[0] for p in valid_points], [p[1] for p in valid_points]
        movement = _movement_for_track(trajectory, max_movement_gap_seconds)
        processed_players.append({
            "track_id": pid,
            "team": team,
            "observations": len(trajectory),
            "valid_coordinate_observations": len(valid_points),
            "frames_visible": player.get("frames_visible", len(trajectory)),
            "first_seen_seconds": player.get("first_seen_seconds"),
            "last_seen_seconds": player.get("last_seen_seconds"),
            "track_span_seconds": player.get("track_span_seconds"),
            "average_position": ({"x": _round(centre[0]), "y": _round(centre[1]),
                                  "x_percent_of_pitch": _round(centre[0] / width * 100, 2),
                                  "y_percent_of_pitch": _round(centre[1] / height * 100, 2)} if centre else None),
            "observed_coordinate_range": ({"x_min": _round(min(xs)), "x_max": _round(max(xs)),
                                           "y_min": _round(min(ys)), "y_max": _round(max(ys))} if valid_points else None),
            "movement_proxy": movement,
        })

    team_results = {}
    for team in (0, 1):
        team_players = [p for p in processed_players if p["team"] == team]
        player_centres = [(p["average_position"]["x"], p["average_position"]["y"])
                          for p in team_players if p["average_position"]]
        team_centre = _mean_xy(player_centres)
        all_points = valid_player_points_by_team[team]
        xs, ys = [p[0] for p in all_points], [p[1] for p in all_points]
        compactness = mean(_dist(pt, team_centre) for pt in player_centres) if team_centre and player_centres else None
        top_zones = zone_counts_by_team[team].most_common(5)
        team_results[f"team_{team}"] = {
            "player_tracks": len(team_players),
            "player_observations": observations_by_team[team],
            "average_team_position": ({"x": _round(team_centre[0]), "y": _round(team_centre[1]),
                                       "x_percent_of_pitch": _round(team_centre[0] / width * 100, 2),
                                       "y_percent_of_pitch": _round(team_centre[1] / height * 100, 2)} if team_centre else None),
            "observed_spread_coordinate_units": ({"x_range": _round(max(xs) - min(xs)),
                                                   "y_range": _round(max(ys) - min(ys))} if xs and ys else None),
            "mean_player_centre_distance_coordinate_units": _round(compactness),
            "most_occupied_zones": [{"zone": z, "observations": n} for z, n in top_zones],
            "heatmap": _heatmap(all_points, width, height, heatmap_cols, heatmap_rows),
            "interpretation_note": "Averages and spread describe observed positions in the clip; they do not establish formation, attacking direction, or dominance."
        }

    # Build per-player ranking from the relative movement proxy (not physical distance).
    movement_rank = [p for p in processed_players if p["team"] in (0, 1)]
    movement_rank.sort(key=lambda p: p["movement_proxy"]["observed_path_length_coordinate_units"] or 0,
                       reverse=True)
    most_movement = [{"track_id": p["track_id"], "team": p["team"],
                      "observed_path_length_coordinate_units": p["movement_proxy"]["observed_path_length_coordinate_units"],
                      "accepted_short_segments": p["movement_proxy"]["accepted_short_segments"]}
                     for p in movement_rank[:5]]

    # Tracklet lifetime is a useful fragmentation proxy, but not a measured ID-switch count.
    track_spans = [_num(p.get("track_span_seconds")) for p in processed_players]
    track_spans = [v for v in track_spans if v is not None and v >= 0]
    observation_counts = [int(_num(p.get("observations")) or 0) for p in processed_players]
    tracks_under_1s = sum(1 for v in track_spans if v < 1.0)
    tracking_quality = {
        "distinct_track_ids": len(processed_players),
        "tracks_under_1_second": tracks_under_1s,
        "tracks_under_1_second_pct": _round(tracks_under_1s / max(len(track_spans), 1) * 100, 2) if track_spans else None,
        "tracks_under_2_seconds": sum(1 for v in track_spans if v < 2.0),
        "median_track_span_seconds": _round(median(track_spans), 3) if track_spans else None,
        "median_observations_per_track": _round(median(observation_counts), 1) if observation_counts else None,
        "identity_switch_count": None,
        "interpretation": "Short-lived track IDs may indicate fragmentation, but also reflect brief appearances and missed detections. True ID-switch metrics require labelled tracking ground truth.",
    }

    # Ball movement is also kept in uncalibrated coordinate units and only over short gaps.
    ball_points = []
    for p in ball.get("trajectory") or []:
        if _valid_xy(p, width, height):
            t = _num(p.get("timestamp"))
            if t is not None:
                ball_points.append((t, float(p["x"]), float(p["y"]), _num(p.get("confidence"))))
    ball_points.sort(key=lambda p: p[0])
    ball_path_units = 0.0
    ball_segments = 0
    ball_skipped = 0
    ball_segment_rates = []
    for a, b in zip(ball_points, ball_points[1:]):
        dt = b[0] - a[0]
        if dt <= 0 or dt > max_movement_gap_seconds:
            ball_skipped += 1
            continue
        d = _dist((a[1], a[2]), (b[1], b[2]))
        ball_path_units += d
        ball_segments += 1
        ball_segment_rates.append(d / dt)
    expected_frames = _num(summary.get("expected_sampled_frames")) or len(frame_summary)
    detections = _num(ball.get("detected_frames")) or len(ball_points)
    detection_rate = _num(ball.get("detection_rate"))
    if detection_rate is None:
        detection_rate = _safe_div(detections, expected_frames)
    confidence_values = [p[3] for p in ball_points if p[3] is not None]

    # Time-window trend of team centroids; labels do not presume attack direction.
    timeline = []
    if duration > 0:
        start = 0.0
        while start < duration:
            end = min(duration, start + timeline_window_seconds)
            entries = {0: [], 1: []}
            for p in players:
                team = p.get("team") if p.get("team") in (0, 1) else None
                if team not in entries:
                    continue
                for point in p.get("trajectory") or []:
                    t, x, y = _num(point.get("timestamp")), _num(point.get("x")), _num(point.get("y"))
                    if t is not None and x is not None and y is not None and start <= t < end and 0 <= x <= width and 0 <= y <= height:
                        entries[team].append((x, y))
            segment = {"start_seconds": _round(start), "end_seconds": _round(end)}
            for team in (0, 1):
                centre = _mean_xy(entries[team])
                segment[f"team_{team}"] = {
                    "player_observations": len(entries[team]),
                    "average_position": ({"x": _round(centre[0]), "y": _round(centre[1]),
                                           "x_percent_of_pitch": _round(centre[0] / width * 100, 2),
                                           "y_percent_of_pitch": _round(centre[1] / height * 100, 2)} if centre else None)
                }
            timeline.append(segment)
            start = end

    # Generic overview statistics.
    per_frame_player_counts = [int(_num(f.get("players_total")) or 0) for f in frame_summary]
    per_frame_ball_count = sum(1 for f in frame_summary if f.get("ball_detected") is True)
    tracking = (meaningful.get("data_quality") or {}).get("tracking") or {}
    team_assignment = (meaningful.get("data_quality") or {}).get("team_assignment") or {}
    sampled_fps = _num(source.get("processing_fps")) or 5.0
    warnings = [
        "Pitch dimensions are declared in source coordinate units; physical scale/homography has not been validated.",
        f"Sampling is approximately {sampled_fps:.2f} FPS; rapid touches and events can occur between sampled frames, so event counts remain candidates.",
        "Movement proxies may be affected by detector jitter, tracking switches, camera/pitch transform errors, and missed observations.",
    ]

    if detection_rate is not None and detection_rate < 0.9:
        warnings.append("Ball is missing in some sampled frames; possession and event attribution should not be reported as reliable.")
    if tracking_quality.get("tracks_under_1_second_pct") is not None and tracking_quality["tracks_under_1_second_pct"] >= 35:
        warnings.append(f"{tracking_quality['tracks_under_1_second_pct']:.1f}% of exported track IDs last under 1 second; this is a fragmentation warning, not a measured ID-switch rate.")
    if team_assignment.get("unique_tracks_unresolved", 0):
        warnings.append(f"{team_assignment.get('unique_tracks_unresolved')} player track(s) have unresolved team assignment.")

    result = {
        "analytics_schema_version": "1.0",
        "source": {
            "video": source.get("video"),
            "duration_seconds": _round(duration, 3),
            "frames_processed": summary.get("frames_processed"),
            "processing_fps": source.get("processing_fps"),
            "pitch_coordinate_system": {"width": width, "height": height, "units": "unverified source coordinate units"},
        },
        "overview": {
            "duration_seconds": _round(duration, 3),
            "frames_processed": summary.get("frames_processed"),
            "frame_coverage_complete": summary.get("frame_coverage_complete"),
            "unique_player_tracks": len(players),
            "team_0_player_tracks": sum(1 for p in players if p.get("team") == 0),
            "team_1_player_tracks": sum(1 for p in players if p.get("team") == 1),
            "unassigned_player_tracks": sum(1 for p in players if p.get("team") not in (0, 1)),
            "player_observations": sum(int(_num(p.get("observations")) or 0) for p in players),
            "mean_players_per_sampled_frame": _round(mean(per_frame_player_counts)) if per_frame_player_counts else None,
            "ball_detection_rate_percent": _round((detection_rate or 0) * 100, 2),
            "mean_ball_detection_confidence": _round(_num(ball.get("mean_detection_confidence")), 4),
        },
        "teams": team_results,
        "players": processed_players,
        "movement_leaders_coordinate_units": most_movement,
        "ball_analytics": {
            "detected_frames": int(detections),
            "missing_frames": int(_num(ball.get("missing_frames")) or max(0, expected_frames - detections)),
            "detection_rate_percent": _round((detection_rate or 0) * 100, 2),
            "mean_confidence": _round(_num(ball.get("mean_detection_confidence")), 4),
            "trajectory_points": len(ball_points),
            "observed_path_length_coordinate_units_over_short_gaps": _round(ball_path_units),
            "accepted_short_segments": ball_segments,
            "skipped_segments_due_to_gap_or_time": ball_skipped,
            "mean_segment_rate_coordinate_units_per_second": _round(mean(ball_segment_rates)) if ball_segment_rates else None,
            "coordinate_scale_validated": False,
            "confidence_mean_from_points": _round(mean(confidence_values), 4) if confidence_values else None,
            "trajectory": [{"timestamp": _round(t, 3), "x": _round(x), "y": _round(y), "confidence": _round(c, 4)}
                           for t, x, y, c in ball_points],
        },
        "timeline": timeline,
        "tracking_quality": tracking_quality,
        "data_quality": {
            "all_exported_coordinates_within_declared_bounds": (meaningful.get("data_quality") or {}).get("coordinate_bounds", {}).get("all_exported_coordinates_within_declared_bounds"),
            "duplicate_player_track_ids_within_frame": tracking.get("duplicate_player_track_ids_within_frame"),
            "player_observations_without_track_id": tracking.get("player_observations_without_track_id"),
            "unresolved_player_tracks": team_assignment.get("unique_tracks_unresolved"),
            "raw_unassigned_player_observations": team_assignment.get("unassigned_raw_player_observations"),
            "ball_detected_frames_from_frame_summary": per_frame_ball_count,
            "warnings": warnings,
        },
        "limitations": {
            "physical_speed_and_distance": "Disabled unless the operator validates pitch scale via PITCH_SCALE_VALIDATED=true and supplies pitch dimensions.",
            "possession": "An experimental nearest-player estimate is available; it is not ground-truth possession.",
            "passes_shots_xg": "Candidate pass/turnover/shot-like events are heuristic only; confirmed events and xG need labelled event data and a trained model.",
            "formation": "Team-shape descriptors are available; standard formation labels are intentionally not inferred without validated roles and direction.",
            "team_attack_direction": "Unknown; spatial thirds are not named attacking/defending thirds.",
        },
    }
    result["advanced"] = build_advanced_analytics(meaningful)
    result["data_quality"]["warnings"].extend(result["advanced"]["quality"]["caveats"])
    return result


def analyze_file(input_path: str | Path, output_path: str | Path | None = None) -> dict:
    input_path = Path(input_path)
    with input_path.open("r", encoding="utf-8") as file:
        meaningful = json.load(file)
    analytics = build_analytics(meaningful)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as file:
            json.dump(analytics, file, indent=2, ensure_ascii=False)
    return analytics


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dashboard-ready football analytics JSON")
    parser.add_argument("input", help="Path to meaningful_match.json")
    parser.add_argument("output", help="Path to write analytics.json")
    args = parser.parse_args()
    result = analyze_file(args.input, args.output)
    print(json.dumps(result["overview"], indent=2))
    print(f"\nAnalytics written to: {args.output}")


if __name__ == "__main__":
    main()
