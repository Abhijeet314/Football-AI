"""Advanced football metrics with explicit provenance and confidence labels.

This module operates on tracked coordinates only. Event-level outputs such as possession,
passes and shots are *heuristic candidates*, not ground-truth events. Physical units are
produced only if the operator explicitly marks pitch calibration as validated.
"""
from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from statistics import median
from typing import Any

import numpy as np


def _f(value: Any, default: float | None = None) -> float | None:
    try:
        x = float(value)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _r(value: float | None, n: int = 3) -> float | None:
    return float(round(float(value), n)) if value is not None and math.isfinite(float(value)) else None


def _d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _convex_hull_area(points: list[tuple[float, float]]) -> float:
    """2-D convex hull area using monotone chain; no SciPy dependency."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return 0.0

    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return abs(sum(hull[i][0]*hull[(i+1)%len(hull)][1] - hull[(i+1)%len(hull)][0]*hull[i][1]
                   for i in range(len(hull))) / 2.0)


def _shape(points: list[tuple[float, float]], width: float, height: float) -> dict:
    if not points:
        return {"player_count": 0, "centroid_pct": None, "longitudinal_span_pct": None,
                "lateral_span_pct": None, "mean_radius_units": None, "convex_hull_area_pct": None,
                "players_by_longitudinal_third": [0, 0, 0]}
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    cx, cy = sum(xs)/len(xs), sum(ys)/len(ys)
    radii = [_d((x, y), (cx, cy)) for x, y in points]
    bins = [0, 0, 0]
    for x in xs:
        bins[min(2, max(0, int((x / width) * 3)))] += 1
    hull = _convex_hull_area(points)
    pitch_area = max(width * height, 1.0)
    mean_radius = sum(radii)/len(radii)
    pitch_diag = math.hypot(width, height)
    return {
        "player_count": len(points),
        "centroid_pct": {"x": _r(cx / width * 100, 2), "y": _r(cy / height * 100, 2)},
        "longitudinal_span_pct": _r((max(xs)-min(xs))/width*100, 2),
        "lateral_span_pct": _r((max(ys)-min(ys))/height*100, 2),
        "mean_radius_units": _r(mean_radius),
        "compactness_index_0_100": _r(max(0.0, min(100.0, (1.0 - mean_radius / max(pitch_diag, 1.0))*100)), 2),
        "convex_hull_area_pct": _r(hull / pitch_area * 100, 3),
        "players_by_longitudinal_third": bins,
        "formation_label": None,
        "formation_note": "No standard formation label: player roles and attacking direction are not validated.",
    }


def _aggregate_window_shape(sample_rows: list[list[dict]], width: float, height: float) -> dict:
    """Aggregate each sampled frame's shape before summarizing a time window."""
    frame_shapes = []
    per_sample_counts = []
    unique_tracks = set()
    observation_count = 0
    for player_rows in sample_rows:
        points = []
        seen = set()
        for player in player_rows:
            track_id = player.get("track_id")
            key = str(track_id) if track_id is not None else None
            if key is not None and key in seen:
                continue
            if key is not None:
                seen.add(key)
                unique_tracks.add(key)
            points.append((float(player["x"]), float(player["y"])))
            observation_count += 1
        per_sample_counts.append(len(points))
        if points:
            frame_shapes.append(_shape(points, width, height))

    if not frame_shapes:
        return {**_shape([], width, height), "distinct_track_ids_observed": len(unique_tracks),
                "player_observations": observation_count, "mean_players_per_sample": None,
                "samples_with_team_positions": 0,
                "geometry_aggregation": "median of per-sampled-frame shape metrics"}

    def median_field(field):
        values = [_f(item.get(field)) for item in frame_shapes]
        values = [v for v in values if v is not None]
        return _r(median(values), 2) if values else None

    cx = [_f((item.get("centroid_pct") or {}).get("x")) for item in frame_shapes]
    cy = [_f((item.get("centroid_pct") or {}).get("y")) for item in frame_shapes]
    cx = [v for v in cx if v is not None]
    cy = [v for v in cy if v is not None]
    bins = [[(item.get("players_by_longitudinal_third") or [0, 0, 0])[col] for item in frame_shapes]
            for col in range(3)]
    return {
        "player_count": int(round(sum(per_sample_counts) / max(len(per_sample_counts), 1))),
        "distinct_track_ids_observed": len(unique_tracks),
        "player_observations": observation_count,
        "mean_players_per_sample": _r(sum(per_sample_counts) / max(len(per_sample_counts), 1), 2),
        "samples_with_team_positions": len(frame_shapes),
        "centroid_pct": {"x": _r(median(cx), 2) if cx else None, "y": _r(median(cy), 2) if cy else None},
        "longitudinal_span_pct": median_field("longitudinal_span_pct"),
        "lateral_span_pct": median_field("lateral_span_pct"),
        "mean_radius_units": median_field("mean_radius_units"),
        "compactness_index_0_100": median_field("compactness_index_0_100"),
        "convex_hull_area_pct": median_field("convex_hull_area_pct"),
        "players_by_longitudinal_third": [int(round(sum(col) / len(col))) if col else 0 for col in bins],
        "formation_label": None,
        "formation_note": "No standard formation label: player roles and attacking direction are not validated.",
        "geometry_aggregation": "median of per-sampled-frame geometry; count columns distinguish IDs from observations",
    }

def _make_sample_rows(meaningful: dict, width: float, height: float):
    players_by_time: dict[float, list[dict]] = defaultdict(list)
    all_times = set()
    for player in meaningful.get("players", []) or []:
        team = player.get("team") if player.get("team") in (0, 1) else None
        tid = player.get("track_id")
        for obs in player.get("trajectory", []) or []:
            t, x, y = _f(obs.get("timestamp")), _f(obs.get("x")), _f(obs.get("y"))
            if t is None or x is None or y is None or not (0 <= x <= width and 0 <= y <= height):
                continue
            t = round(t, 3)
            all_times.add(t)
            players_by_time[t].append({"track_id": tid, "team": team, "x": x, "y": y})
    ball_by_time = {}
    for ball in (meaningful.get("ball_summary") or {}).get("trajectory", []) or []:
        t, x, y = _f(ball.get("timestamp")), _f(ball.get("x")), _f(ball.get("y"))
        if t is None or x is None or y is None or not (0 <= x <= width and 0 <= y <= height):
            continue
        t = round(t, 3)
        all_times.add(t)
        ball_by_time[t] = {"x": x, "y": y, "confidence": _f(ball.get("confidence"))}
    return sorted(all_times), players_by_time, ball_by_time


def _control_grid_share(rows: list[dict], width: float, height: float, cols: int = 18, rows_n: int = 10) -> dict:
    """Approximate geometric Voronoi area by grid sampling, on at most one frame/second."""
    if not rows:
        return {"team_0_area_share_pct": None, "team_1_area_share_pct": None, "sampled_frames": 0}
    gx = np.linspace(width/(2*cols), width-width/(2*cols), cols)
    gy = np.linspace(height/(2*rows_n), height-height/(2*rows_n), rows_n)
    grid = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
    votes = np.zeros(2, dtype=float)
    used = 0
    for row in rows:
        p0 = [(p["x"], p["y"]) for p in row["players"] if p["team"] == 0]
        p1 = [(p["x"], p["y"]) for p in row["players"] if p["team"] == 1]
        if not p0 or not p1:
            continue
        a, b = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
        da = np.sum((grid[:, None, :] - a[None, :, :])**2, axis=2).min(axis=1)
        db = np.sum((grid[:, None, :] - b[None, :, :])**2, axis=2).min(axis=1)
        votes[0] += int(np.sum(da < db))
        votes[1] += int(np.sum(db < da))
        used += 1
    total = float(votes.sum())
    return {
        "team_0_area_share_pct": _r(votes[0]/total*100, 2) if total else None,
        "team_1_area_share_pct": _r(votes[1]/total*100, 2) if total else None,
        "sampled_frames": used,
        "method": "nearest-player Voronoi grid; geometric reach only, not possession or control of the ball",
    }


def _smooth_owner(states: list[dict]) -> list[dict]:
    """Remove a one-sample owner flicker when both surrounding owners agree."""
    out = [dict(s) for s in states]
    for i in range(1, len(out)-1):
        prev, cur, nxt = out[i-1], out[i], out[i+1]
        if (cur.get("owner_track_id") != prev.get("owner_track_id")
                and cur.get("owner_track_id") != nxt.get("owner_track_id")
                and prev.get("owner_track_id") == nxt.get("owner_track_id")
                and prev.get("owner_track_id") is not None
                and cur.get("timestamp", 0) - prev.get("timestamp", 0) <= 0.6
                and nxt.get("timestamp", 0) - cur.get("timestamp", 0) <= 0.6):
            out[i] = dict(prev)
            out[i]["timestamp"] = cur["timestamp"]
            out[i]["smoothed_single_sample_flicker"] = True
    return out


def _possession_and_events(times, players_by_time, ball_by_time, width, height, sample_interval):
    # A moderate increase helps account for sparse 10 FPS sampling and imperfect
    # ball/player localization. This remains an experimental proximity estimate.
    possession_radius = float(os.getenv("POSSESSION_DISTANCE_UNITS", "750"))
    minimum_ball_confidence = float(os.getenv("POSSESSION_MIN_BALL_CONFIDENCE", "0.25"))
    pass_min_displacement = float(os.getenv("PASS_MIN_DISPLACEMENT_UNITS", "300"))
    max_event_gap = float(os.getenv("EVENT_MAX_GAP_SECONDS", "1.0"))
    states = []
    for t in times:
        ball = ball_by_time.get(t)
        owner = None
        owner_distance = None
        owner_team = None
        confidence = ball.get("confidence") if ball else None
        ps = players_by_time.get(t, [])
        if ball is not None and (confidence is None or confidence >= minimum_ball_confidence):
            candidates = []
            for p in ps:
                if p["team"] not in (0, 1):
                    continue
                dist = _d((ball["x"], ball["y"]), (p["x"], p["y"]))
                candidates.append((dist, str(p.get("track_id")), p))
            if candidates:
                dist, _, player = min(candidates, key=lambda item: item[0])
                if dist <= possession_radius:
                    owner = player.get("track_id")
                    owner_team = player.get("team")
                    owner_distance = dist
        states.append({"timestamp": t, "owner_track_id": owner, "team": owner_team,
                       "distance_to_ball_units": _r(owner_distance), "ball_detected": ball is not None,
                       "ball_confidence": confidence})
    states = _smooth_owner(states)

    team_seconds = Counter()
    player_seconds = Counter()
    unknown_seconds = 0.0
    total_seconds = 0.0
    for i, state in enumerate(states):
        if i + 1 < len(states):
            dt = states[i+1]["timestamp"] - state["timestamp"]
        else:
            dt = sample_interval
        if dt <= 0 or dt > max(sample_interval*2.2, 1.0):
            continue
        dt = min(dt, sample_interval*1.2 if sample_interval else dt)
        total_seconds += dt
        if state.get("team") in (0, 1) and state.get("owner_track_id") is not None:
            team_seconds[int(state["team"])] += dt
            player_seconds[str(state["owner_track_id"])] += dt
        else:
            unknown_seconds += dt
    confirmed_seconds = team_seconds[0] + team_seconds[1]
    denom = max(confirmed_seconds, 1e-9)
    ball_detected_samples = sum(1 for state in states if state.get("ball_detected"))
    ball_coverage_pct = ball_detected_samples / max(len(states), 1) * 100.0
    assigned_coverage_pct = confirmed_seconds / max(total_seconds, 1e-9) * 100.0 if total_seconds > 0 else 0.0
    minimum_ball_coverage_pct = float(os.getenv("POSSESSION_MIN_BALL_COVERAGE", "75"))
    minimum_assigned_coverage_pct = float(os.getenv("POSSESSION_MIN_ASSIGNED_COVERAGE", "60"))
    minimum_assigned_seconds = float(os.getenv("POSSESSION_MIN_ASSIGNED_SECONDS", "5"))
    possession_supported = (
        confirmed_seconds >= minimum_assigned_seconds
        and ball_coverage_pct >= minimum_ball_coverage_pct
        and assigned_coverage_pct >= minimum_assigned_coverage_pct
    )
    poss = {
        "status": "experimental_estimate" if possession_supported else "insufficient_coverage",
        # Suppress a deceptively extreme percentage when most of the clip is unknown.
        "team_0_possession_pct_of_assigned_time": _r(team_seconds[0] / denom * 100, 2) if possession_supported else None,
        "team_1_possession_pct_of_assigned_time": _r(team_seconds[1] / denom * 100, 2) if possession_supported else None,
        "team_0_controlled_seconds_estimate": _r(team_seconds[0]),
        "team_1_controlled_seconds_estimate": _r(team_seconds[1]),
        "unknown_or_unassigned_seconds_estimate": _r(unknown_seconds),
        "sampled_clip_seconds_accounted": _r(total_seconds),
        "assigned_control_seconds": _r(confirmed_seconds),
        "assigned_control_coverage_pct": _r(assigned_coverage_pct, 2),
        "ball_detection_coverage_pct": _r(ball_coverage_pct, 2),
        "minimum_required_ball_detection_coverage_pct": _r(minimum_ball_coverage_pct, 2),
        "minimum_required_assigned_control_coverage_pct": _r(minimum_assigned_coverage_pct, 2),
        "observations_with_ball_detected": ball_detected_samples,
        "candidate_possession_samples": sum(1 for state in states if state.get("owner_track_id") is not None),
        "winner_prediction_supported": False,
        "method": "nearest classified player within a configurable source-coordinate radius, then one-sample flicker smoothing",
        "caveat": (
            "Estimated ball control only; not ground-truth possession. No match winner prediction is supported."
            if possession_supported else
            "Percentage withheld because ball-detection or assigned-control coverage is too low. "
            "Controlled seconds remain experimental estimates; this does not support a winner prediction."
        ),
        "threshold_distance_units": possession_radius,
    }

    candidate_passes = []
    candidate_turnovers = []
    pass_edges = Counter()
    # Bridge short periods where the ball is missed, but never bridge a long gap.
    event_states = [state for state in states if state.get("owner_track_id") is not None]
    for prev, cur in zip(event_states, event_states[1:]):
        t0, t1 = prev["timestamp"], cur["timestamp"]
        dt = t1 - t0
        a, b = prev.get("owner_track_id"), cur.get("owner_track_id")
        if a is None or b is None or str(a) == str(b) or dt <= 0 or dt > max_event_gap:
            continue
        ball_a, ball_b = ball_by_time.get(round(t0, 3)), ball_by_time.get(round(t1, 3))
        if not ball_a or not ball_b:
            continue
        displacement = _d((ball_a["x"], ball_a["y"]), (ball_b["x"], ball_b["y"]))
        if displacement < pass_min_displacement:
            continue
        if prev.get("team") == cur.get("team") and cur.get("team") in (0, 1):
            event = {"type": "candidate_pass", "timestamp_seconds": _r(t1), "from_track_id": a,
                     "to_track_id": b, "team": cur.get("team"),
                     "ball_displacement_units": _r(displacement), "gap_seconds": _r(dt),
                     "confidence": "low", "confirmed": False}
            candidate_passes.append(event)
            pass_edges[(str(a), str(b), int(cur["team"]))] += 1
        elif prev.get("team") in (0, 1) and cur.get("team") in (0, 1):
            candidate_turnovers.append({"type": "candidate_turnover", "timestamp_seconds": _r(t1),
                                        "from_team": prev.get("team"), "to_team": cur.get("team"),
                                        "from_track_id": a, "to_track_id": b,
                                        "ball_displacement_units": _r(displacement), "confidence": "low",
                                        "confirmed": False})

    network = [{"from_track_id": a, "to_track_id": b, "team": team, "candidate_pass_count": count}
               for (a, b, team), count in pass_edges.most_common()]

    pressure_radius = float(os.getenv("PRESSURE_DISTANCE_UNITS", "1000"))
    pressure_samples = 0
    pressured_samples = 0
    nearest_opponent_distances = []
    for state in states:
        ball = ball_by_time.get(round(state["timestamp"], 3))
        team = state.get("team")
        if not ball or team not in (0, 1):
            continue
        opponents = [p for p in players_by_time.get(round(state["timestamp"], 3), []) if p["team"] == 1-team]
        if not opponents:
            continue
        nearest = min(_d((ball["x"], ball["y"]), (p["x"], p["y"])) for p in opponents)
        nearest_opponent_distances.append(nearest)
        pressure_samples += 1
        if nearest <= pressure_radius:
            pressured_samples += 1
    pressure = {
        "status": "experimental_spatial_proxy",
        "valid_ball_and_owner_samples": pressure_samples,
        "samples_with_opponent_within_threshold": pressured_samples,
        "near_opponent_sample_pct": _r(pressured_samples/pressure_samples*100, 2) if pressure_samples else None,
        "mean_nearest_opponent_distance_units": _r(sum(nearest_opponent_distances)/len(nearest_opponent_distances)) if nearest_opponent_distances else None,
        "threshold_distance_units": pressure_radius,
        "caveat": "Spatial proximity is not proof of pressing, pressure intensity or defensive action.",
    }
    return states, poss, candidate_passes, candidate_turnovers, network, pressure, player_seconds


def _candidate_shots(ball_trajectory: list[dict], width: float, height: float) -> dict:
    points = []
    for p in ball_trajectory:
        t, x, y = _f(p.get("timestamp")), _f(p.get("x")), _f(p.get("y"))
        if t is None or x is None or y is None or not (0 <= x <= width and 0 <= y <= height):
            continue
        points.append((t, x, y, _f(p.get("confidence"))))
    points.sort()
    candidates = []
    normalized_speed_threshold = float(os.getenv("SHOT_CANDIDATE_NORMALIZED_SPEED_THRESHOLD", "0.055"))
    end_zone_fraction = float(os.getenv("SHOT_END_ZONE_FRACTION", "0.15"))
    goal_y_low, goal_y_high = 0.34, 0.66
    for a, b in zip(points, points[1:]):
        dt = b[0] - a[0]
        if dt <= 0 or dt > 1.0:
            continue
        norm_speed = math.hypot((b[1]-a[1])/width, (b[2]-a[2])/height) / dt
        near_end = min(a[1], b[1]) / width <= end_zone_fraction or max(a[1], b[1]) / width >= (1-end_zone_fraction)
        central = goal_y_low <= ((a[2]+b[2])/(2*height)) <= goal_y_high
        if near_end and central and norm_speed >= normalized_speed_threshold:
            if candidates and b[0] - candidates[-1]["timestamp_seconds"] <= 1.5:
                continue
            candidates.append({"type": "candidate_shot_like_ball_motion", "timestamp_seconds": _r(b[0]),
                               "normalized_pitch_rate_per_second": _r(norm_speed, 4),
                               "confidence": "low", "confirmed": False,
                               "reason": "fast ball movement near a pitch end; shot intent and goal outcome are not observed"})
    return {
        "status": "heuristic_candidates_only",
        "candidate_shots": candidates,
        "candidate_shot_count": len(candidates),
        "confirmed_shots": None,
        "goals_detected": None,
        "xg": None,
        "xg_status": "unavailable_requires_validated_shot_events_and_a_trained_xG_model",
        "caveat": "No event labels/goal detector/xG training model is included; never interpret candidates as confirmed shots or goals.",
    }


def _ball_motion_metrics(ball_trajectory: list[dict], width: float, height: float) -> dict:
    """Coordinate-space motion metrics; rates stay uncalibrated until scale validation."""
    points = []
    for p in ball_trajectory or []:
        t, x, y = _f(p.get("timestamp")), _f(p.get("x")), _f(p.get("y"))
        conf = _f(p.get("confidence"))
        if t is None or x is None or y is None or not (0 <= x <= width and 0 <= y <= height):
            continue
        points.append((t, x, y, conf))
    points.sort(key=lambda r: r[0])
    max_gap = float(os.getenv("BALL_METRIC_MAX_GAP_SECONDS", "0.6"))
    segments = []
    skipped = 0
    for a, b in zip(points, points[1:]):
        dt = b[0] - a[0]
        if dt <= 0 or dt > max_gap:
            skipped += 1
            continue
        dx, dy = b[1] - a[1], b[2] - a[2]
        distance = math.hypot(dx, dy)
        normalized_rate = math.hypot(dx / width, dy / height) / dt
        segments.append({"t0": a[0], "t1": b[0], "dt": dt, "dx": dx, "dy": dy,
                         "distance": distance, "normalized_rate": normalized_rate,
                         "confidence": b[3]})
    turns = 0
    for a, b in zip(segments, segments[1:]):
        if a["t1"] != b["t0"] or a["dt"] > max_gap or b["dt"] > max_gap:
            continue
        v1 = (a["dx"], a["dy"])
        v2 = (b["dx"], b["dy"])
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 > 0 and n2 > 0:
            cosine = max(-1.0, min(1.0, (v1[0]*v2[0] + v1[1]*v2[1])/(n1*n2)))
            if math.degrees(math.acos(cosine)) >= 45:
                turns += 1
    positive_x = sum(1 for s in segments if s["dx"] / width >= 0.02)
    negative_x = sum(1 for s in segments if s["dx"] / width <= -0.02)
    positive_y = sum(1 for s in segments if s["dy"] / height >= 0.02)
    negative_y = sum(1 for s in segments if s["dy"] / height <= -0.02)
    mean_rate = sum(s["normalized_rate"] for s in segments) / len(segments) if segments else None
    return {
        "status": "coordinate_space_proxy",
        "trajectory_points": len(points),
        "accepted_segments": len(segments),
        "skipped_segments_due_to_gap_or_time": skipped,
        "path_length_coordinate_units": _r(sum(s["distance"] for s in segments)),
        "mean_normalized_pitch_rate_per_second": _r(mean_rate, 5),
        "max_normalized_pitch_rate_per_second": _r(max((s["normalized_rate"] for s in segments), default=None), 5),
        "direction_change_candidates_45deg": turns,
        "positive_x_displacement_segments": positive_x,
        "negative_x_displacement_segments": negative_x,
        "positive_y_displacement_segments": positive_y,
        "negative_y_displacement_segments": negative_y,
        "coordinate_third_crossings": sum(1 for a, b in zip(points, points[1:])
                                           if int(a[1] / width * 3) != int(b[1] / width * 3)),
        "physical_speed_available": False,
        "caveat": "These are source-coordinate motion proxies. They are not metres, ball speed, a pass, or proof of attacking direction.",
    }


def _team_zone_occupancy(times, players_by_time, width: float, height: float) -> dict:
    """Observation-level zone counts with no claim of control or attack direction."""
    result = {}
    for team in (0, 1):
        counts = Counter()
        per_time = defaultdict(set)
        for t in times:
            for p in players_by_time.get(t, []):
                if p["team"] != team:
                    continue
                xthird = min(2, max(0, int((p["x"] / width) * 3)))
                ylane = min(2, max(0, int((p["y"] / height) * 3)))
                key = f"x_third_{xthird+1}_y_lane_{ylane+1}"
                counts[key] += 1
                per_time[key].add(t)
        total = sum(counts.values())
        result[f"team_{team}"] = {
            "player_observations": total,
            "zones": [{"zone": zone, "observations": n,
                       "observation_share_pct": _r(n / total * 100, 2) if total else None,
                       "distinct_sample_timestamps": len(per_time[zone])}
                      for zone, n in counts.most_common()],
            "interpretation": "Counts of player observations and distinct sampled timestamps; not possession or attacking territory.",
        }
    return result



def _candidate_carries(states: list[dict], ball_by_time: dict, max_gap_seconds: float) -> dict:
    """Estimate sustained same-player ball movement; this is not a trained dribble detector."""
    min_displacement = float(os.getenv("CARRY_MIN_DISPLACEMENT_UNITS", "350"))
    carries = []
    for a, b in zip(states, states[1:]):
        t0, t1 = _f(a.get("timestamp")), _f(b.get("timestamp"))
        owner0, owner1 = a.get("owner_track_id"), b.get("owner_track_id")
        if t0 is None or t1 is None or t1 <= t0 or t1-t0 > max_gap_seconds:
            continue
        if owner0 is None or str(owner0) != str(owner1) or a.get("team") not in (0, 1):
            continue
        ba = ball_by_time.get(round(t0, 3))
        bb = ball_by_time.get(round(t1, 3))
        if not ba or not bb:
            continue
        distance = _d((ba["x"], ba["y"]), (bb["x"], bb["y"]))
        if distance < min_displacement:
            continue
        carries.append({
            "type": "candidate_ball_carry",
            "timestamp_start_seconds": _r(t0),
            "timestamp_end_seconds": _r(t1),
            "track_id": owner0,
            "team": a.get("team"),
            "ball_displacement_units": _r(distance),
            "duration_seconds": _r(t1-t0),
            "confidence": "low",
            "confirmed": False,
        })
    return {
        "status": "heuristic_candidate_only",
        "candidate_carry_count": len(carries),
        "candidate_carries": carries,
        "candidate_dribble_count": None,
        "candidate_dribble_status": "not_separately_classified",
        "caveat": "Same-player nearest-ball continuity does not prove ball contact or a dribble; sparse sampling may miss touches and direction changes.",
    }


def _ball_zone_occupancy(ball_trajectory: list[dict], width: float, height: float) -> dict:
    """Count observed ball samples in a 3x3 pitch grid and ball-coordinate third changes."""
    points = []
    for item in ball_trajectory or []:
        t, x, y = _f(item.get("timestamp")), _f(item.get("x")), _f(item.get("y"))
        if t is None or x is None or y is None or not (0 <= x <= width and 0 <= y <= height):
            continue
        points.append((t, x, y))
    points.sort()
    counts = Counter()
    timestamps = defaultdict(set)
    for t, x, y in points:
        xi = min(2, max(0, int(x / width * 3)))
        yi = min(2, max(0, int(y / height * 3)))
        key = f"x_third_{xi+1}_y_lane_{yi+1}"
        counts[key] += 1
        timestamps[key].add(t)
    transitions = Counter()
    for a, b in zip(points, points[1:]):
        if b[0] <= a[0] or b[0]-a[0] > 1.0:
            continue
        ax = min(2, max(0, int(a[1]/width*3)))
        bx = min(2, max(0, int(b[1]/width*3)))
        ay = min(2, max(0, int(a[2]/height*3)))
        by = min(2, max(0, int(b[2]/height*3)))
        if (ax, ay) != (bx, by):
            transitions[(ax, ay, bx, by)] += 1
    return {
        "status": "observed_coordinate_occupancy",
        "observed_ball_points": len(points),
        "zones": [{"zone": k, "observations": n,
                   "share_of_observed_ball_points_pct": _r(n/max(len(points), 1)*100, 2),
                   "distinct_sample_timestamps": len(timestamps[k])}
                  for k, n in counts.most_common()],
        "zone_transition_candidates": [
            {"from_zone": f"x_third_{a+1}_y_lane_{b+1}",
             "to_zone": f"x_third_{c+1}_y_lane_{d+1}", "count": n}
            for (a, b, c, d), n in transitions.most_common(12)
        ],
        "x_third_crossing_candidates": sum(1 for a, b in zip(points, points[1:])
                                            if int(a[1]/width*3) != int(b[1]/width*3)),
        "caveat": "Only detected ball samples are counted; missing ball frames bias occupancy and transition counts. X thirds do not imply attacking direction.",
    }


def _player_zone_transitions(players: list[dict], width: float, height: float) -> dict:
    """Count observed player track transitions between 3x3 spatial cells."""
    by_team = {0: Counter(), 1: Counter()}
    skipped = 0
    for player in players or []:
        team = player.get("team")
        if team not in (0, 1):
            continue
        points = []
        for obs in player.get("trajectory", []) or []:
            t, x, y = _f(obs.get("timestamp")), _f(obs.get("x")), _f(obs.get("y"))
            if t is not None and x is not None and y is not None and 0 <= x <= width and 0 <= y <= height:
                points.append((t, x, y))
        points.sort()
        for a, b in zip(points, points[1:]):
            dt = b[0]-a[0]
            if dt <= 0 or dt > 1.0:
                skipped += 1
                continue
            af = (min(2, max(0, int(a[1]/width*3))), min(2, max(0, int(a[2]/height*3))))
            bf = (min(2, max(0, int(b[1]/width*3))), min(2, max(0, int(b[2]/height*3))))
            if af != bf:
                by_team[team][(af[0], af[1], bf[0], bf[1])] += 1
    return {
        "status": "observed_track_zone_transition_proxy",
        "teams": {
            f"team_{team}": {
                "total_zone_transition_candidates": sum(counts.values()),
                "top_transitions": [
                    {"from_zone": f"x_third_{a+1}_y_lane_{b+1}",
                     "to_zone": f"x_third_{c+1}_y_lane_{d+1}", "count": n}
                    for (a, b, c, d), n in counts.most_common(10)
                ],
            } for team, counts in by_team.items()
        },
        "skipped_track_segments_due_to_time_gap": skipped,
        "caveat": "Derived from tracked positions and unverified pitch coordinates; not tactical intent or ball progress.",
    }

def _candidate_transitions(turnovers: list[dict]) -> dict:
    by_direction = Counter()
    displacement = []
    for event in turnovers:
        source, target = event.get("from_team"), event.get("to_team")
        if source in (0, 1) and target in (0, 1):
            by_direction[f"team_{source}_to_team_{target}"] += 1
        d = _f(event.get("ball_displacement_units"))
        if d is not None:
            displacement.append(d)
    return {
        "status": "heuristic_candidate_transitions",
        "candidate_transition_count": len(turnovers),
        "by_team_change": dict(by_direction),
        "mean_ball_displacement_units": _r(sum(displacement)/len(displacement)) if displacement else None,
        "caveat": "Derived from nearest-player ownership changes; not verified counter-attacks or true turnovers.",
    }


def _physical_movement(players: list[dict], width: float, height: float) -> dict:
    calibrated = os.getenv("PITCH_SCALE_VALIDATED", "false").strip().lower() in {"1", "true", "yes"}
    length_m = _f(os.getenv("PITCH_LENGTH_METERS"), 105.0)
    width_m = _f(os.getenv("PITCH_WIDTH_METERS"), 68.0)
    if not calibrated or not length_m or not width_m or length_m <= 0 or width_m <= 0:
        return {
            "status": "disabled_until_calibrated",
            "pitch_scale_validated": False,
            "distance_and_speed_units": "source coordinate units only",
            "reason": "Set PITCH_SCALE_VALIDATED=true only after validating the homography against known pitch dimensions; then set PITCH_LENGTH_METERS and PITCH_WIDTH_METERS.",
            "players": [],
        }
    scale_x, scale_y = length_m/width, width_m/height
    sprint_threshold = float(os.getenv("SPRINT_SPEED_THRESHOLD_MPS", "7.0"))
    max_gap = float(os.getenv("MOVEMENT_MAX_GAP_SECONDS", "0.41"))
    result = []
    for player in players:
        points = []
        for p in player.get("trajectory", []) or []:
            t, x, y = _f(p.get("timestamp")), _f(p.get("x")), _f(p.get("y"))
            if t is not None and x is not None and y is not None and 0 <= x <= width and 0 <= y <= height:
                points.append((t, x, y))
        points.sort()
        distance = 0.0
        speeds, sprint_distance, sprint_time = [], 0.0, 0.0
        for a, b in zip(points, points[1:]):
            dt = b[0]-a[0]
            if dt <= 0 or dt > max_gap:
                continue
            d_m = math.hypot((b[1]-a[1])*scale_x, (b[2]-a[2])*scale_y)
            speed = d_m/dt
            distance += d_m
            speeds.append(speed)
            if speed >= sprint_threshold:
                sprint_distance += d_m
                sprint_time += dt
        result.append({"track_id": player.get("track_id"), "team": player.get("team"),
                       "observed_distance_m": _r(distance),
                       "mean_segment_speed_mps": _r(sum(speeds)/len(speeds)) if speeds else None,
                       "max_segment_speed_mps": _r(max(speeds)) if speeds else None,
                       "sprint_distance_m_proxy": _r(sprint_distance), "sprint_time_seconds_proxy": _r(sprint_time),
                       "valid_segments": len(speeds), "note": "Derived from operator-validated pitch scale; still sensitive to tracking jitter and missed samples."})
    return {"status": "enabled_by_operator_calibration", "pitch_scale_validated": True,
            "pitch_length_meters": length_m, "pitch_width_meters": width_m,
            "sprint_threshold_mps": sprint_threshold, "players": result,
            "warning": "Calibration flag is an operator assertion, not an independent validation by this software."}


def build_advanced_analytics(meaningful: dict) -> dict:
    source = meaningful.get("source") or {}
    summary = meaningful.get("match_summary") or {}
    pitch = source.get("pitch_coordinate_system") or {}
    width, height = _f(pitch.get("width"), 12000.0), _f(pitch.get("height"), 7000.0)
    width, height = width or 12000.0, height or 7000.0
    duration = _f(summary.get("duration_seconds"), 0.0) or 0.0
    times, players_by_time, ball_by_time = _make_sample_rows(meaningful, width, height)
    diffs = [b-a for a, b in zip(times, times[1:]) if b > a]
    sample_interval = median(diffs) if diffs else (1.0 / max(_f(source.get("processing_fps"), 5.0) or 5.0, 0.1))

    states, possession, passes, turnovers, network, pressure, player_control_seconds = _possession_and_events(
        times, players_by_time, ball_by_time, width, height, sample_interval)

    # Compute shape per sampled timestamp before aggregating windows. Pooling positions from
    # multiple timestamps makes the header's "Players" count mean observations and distorts shape.
    window_seconds = float(os.getenv("ANALYTICS_WINDOW_SECONDS", "5"))
    tactical_timeline = []
    window_samples: dict[int, list[list[dict]]] = defaultdict(list)
    for timestamp in times:
        window_samples[max(0, int(timestamp // window_seconds))].append(players_by_time.get(timestamp, []))
    window_count = max(1, int(math.ceil(duration / window_seconds)))
    for index in range(window_count):
        start = index * window_seconds
        end = min(duration, start + window_seconds)
        samples = window_samples.get(index, [])
        team_samples = {team_id: [[p for p in sample if p.get("team") == team_id] for sample in samples]
                        for team_id in (0, 1)}
        tactical_timeline.append({
            "start_seconds": _r(start), "end_seconds": _r(end),
            "team_0": _aggregate_window_shape(team_samples[0], width, height),
            "team_1": _aggregate_window_shape(team_samples[1], width, height),
        })

    # Geometric area-share proxy: sample at ~1 Hz to keep cost bounded for long video.
    control_rows = []
    next_sample = -1.0
    for timestamp in times:
        if timestamp - next_sample >= 0.95:
            control_rows.append({"timestamp": timestamp, "players": players_by_time.get(timestamp, [])})
            next_sample = timestamp
    spatial_control = _control_grid_share(control_rows, width, height)

    ball_trajectory = (meaningful.get("ball_summary") or {}).get("trajectory", []) or []
    shots = _candidate_shots(ball_trajectory, width, height)
    ball_motion = _ball_motion_metrics(ball_trajectory, width, height)
    zone_occupancy = _team_zone_occupancy(times, players_by_time, width, height)
    ball_zones = _ball_zone_occupancy(ball_trajectory, width, height)
    player_zone_transitions = _player_zone_transitions(meaningful.get("players", []) or [], width, height)
    carries = _candidate_carries(states, ball_by_time, max(float(os.getenv("EVENT_MAX_GAP_SECONDS", "1.0")), sample_interval * 1.5))
    transitions = _candidate_transitions(turnovers)
    assigned_control_seconds = sum(player_control_seconds.values())
    player_possession = []
    for player in (meaningful.get("players", []) or []):
        tid = player.get("track_id")
        seconds = player_control_seconds.get(str(tid), 0.0)
        if seconds > 0:
            player_possession.append({"track_id": tid, "team": player.get("team"),
                                      "estimated_control_seconds": _r(seconds),
                                      "share_of_assigned_control_pct": _r(seconds / assigned_control_seconds * 100, 2) if assigned_control_seconds else None,
                                      "status": "experimental_nearest_player_estimate"})
    player_possession.sort(key=lambda x: x["estimated_control_seconds"] or 0, reverse=True)
    physical = _physical_movement(meaningful.get("players", []) or [], width, height)

    return {
        "schema_version": "2.0",
        "metrics_catalog": {
            "available_measured": ["player_tracks", "team_tracks", "team_centroids", "observed_heatmaps", "ball_detection_rate", "ball_confidence", "track_visibility", "referee_tracks"],
            "experimental_estimates": ["possession", "player_control_time", "candidate_passes", "candidate_carries", "candidate_turnovers", "candidate_transitions", "passing_network", "team_shape", "zone_occupancy", "player_zone_transitions", "ball_zone_occupancy", "spatial_control_proxy", "pressure_proximity_proxy", "candidate_shot_like_events", "ball_motion_proxies"],
            "conditionally_available": ["distance_covered", "mean_speed", "maximum_segment_speed", "sprint_distance_proxy (only after operator enables calibration)"],
            "not_available_without_more_data": ["confirmed_passes", "confirmed_shots", "confirmed_goals", "trained_xG", "validated_standard_formation_labels", "validated_pressing_events"],
        },
        "status_manifest": [
            {"key": "possession", "label": "Possession estimate", "status": possession.get("status", "experimental"), "note": "Nearest-player-to-ball heuristic; percentages are withheld when observation coverage is insufficient and cannot predict a winner."},
            {"key": "passes", "label": "Passes and passing network", "status": "candidate_only", "note": "Team-preserving ownership changes with ball movement; needs labelled event validation."},
            {"key": "turnovers", "label": "Turnover / transition candidates", "status": "candidate_only", "note": "Ownership change heuristic, not verified turnovers/counter-attacks."},
            {"key": "shots_xg", "label": "Shots, goals, xG", "status": "requires_trained_event_model", "note": "Candidate shot-like motion only; confirmed shots/goals/xG are unavailable."},
            {"key": "player_movement", "label": "Distance, speed, sprint metrics", "status": "disabled_until_calibrated", "note": "Enable only after validating the pitch homography against known dimensions."},
            {"key": "team_shape", "label": "Team shape and compactness", "status": "descriptive_estimate", "note": "Centroid, spread, convex hull area and per-window shape; no formation labels."},
            {"key": "spatial_control", "label": "Geometric space control", "status": "geometric_proxy", "note": "Voronoi area share, not possession or tactical dominance."},
            {"key": "pressure", "label": "Pressure proximity", "status": "proximity_proxy", "note": "Opponent distance, not confirmed pressing or defensive action."},
            {"key": "ball_zones", "label": "Ball occupancy and zone entries", "status": "observed_coordinate_proxy", "note": "Counts detected ball samples in a 3x3 grid. Missing detections and unknown attack direction limit interpretation."},
            {"key": "player_zone_transitions", "label": "Player zone transitions", "status": "observed_track_proxy", "note": "Counts movement between observed 3x3 pitch cells; not tactical intent."},
            {"key": "ball_carries", "label": "Ball-carry candidates", "status": "candidate_only", "note": "Same nearest-player estimate over short consecutive time steps; not proof of ball contact or a completed dribble."},
            {"key": "event_model", "label": "Confirmed passes, shots, goals and xG", "status": "requires_trained_event_model", "note": "Needs event-labelled training data and a trained/evaluated model. Candidate events are not confirmations."},
            {"key": "gpu", "label": "GPU acceleration", "status": "runtime_dependent", "note": "Depends on CUDA PyTorch and the inference backend/provider; verify per-job timing and device diagnostics."},
        ],
        "possession": possession,
        "player_control_time": player_possession,
        "events": {
            "candidate_passes": passes,
            "candidate_pass_count": len(passes),
            "candidate_turnovers": turnovers,
            "candidate_turnover_count": len(turnovers),
            "passing_network_edges": network,
            "transitions": transitions,
            "shots_and_xg": shots,
            "confirmed_passes": None,
            "confirmed_shots": None,
            "confirmed_goals": None,
            "xg_model": {"status": "not_configured", "value": None,
                         "reason": "A validated shot-event dataset and a trained xG model are required; none is bundled in the current system."},
        },
        "team_shape_timeline": tactical_timeline,
        "team_zone_occupancy": zone_occupancy,
        "player_zone_transitions": player_zone_transitions,
        "ball_zone_occupancy": ball_zones,
        "ball_carries": carries,
        "ball_motion": ball_motion,
        "spatial_control_proxy": spatial_control,
        "pressure_proximity_proxy": pressure,
        "physical_movement": physical,
        "movement_proxy_leaders_note": "Current default is relative coordinate units; physical speed/distance appears only when pitch calibration is explicitly enabled.",
        "quality": {
            "sampled_timestamps": len(times),
            "timestamps_with_ball_detection": sum(1 for t in times if t in ball_by_time),
            "ball_detection_coverage_pct": _r(len(ball_by_time)/max(len(times), 1)*100, 2),
            "possession_estimate_coverage_pct": _r(sum(1 for s in states if s.get("owner_track_id") is not None)/max(len(states), 1)*100, 2),
            "sampling_interval_seconds": _r(sample_interval, 3),
            "caveats": [
                "Possession and event outputs are unvalidated heuristics, not labelled ground truth.",
                "Ball/player proximity uses configurable unverified pitch-coordinate units.",
                "xG, goals and confirmed shots are intentionally not generated without a trained/validated event model.",
                "Ball carries and spatial transition events are low-confidence proxies based on sparse observed tracks.",
                "Formation labels are intentionally not inferred from short partial clips; shape descriptors are reported instead.",
            ],
        },
    }
