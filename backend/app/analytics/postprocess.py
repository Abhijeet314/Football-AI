"""Post-process raw football tracking JSON into analytics-ready match data.

This script does not rerun detection/tracking and intentionally does not calculate
player speed or distance until pitch-coordinate calibration has been validated.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _number(value: Any) -> float | None:
    """Return a finite float or None for missing/invalid values."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _valid_pitch_xy(obj: dict, width: float, height: float) -> bool:
    x, y = _number(obj.get("x")), _number(obj.get("y"))
    return x is not None and y is not None and 0 <= x <= width and 0 <= y <= height


def build_meaningful_match_json(raw: dict) -> dict:
    """Build match, player, team, ball, frame, and data-quality summaries."""
    if not isinstance(raw, dict) or not isinstance(raw.get("frames"), list):
        raise ValueError("Input JSON must contain a 'frames' list.")

    metadata = raw.get("metadata") or {}
    frames = sorted(
        raw["frames"],
        key=lambda f: (_number(f.get("timestamp")) or 0.0, int(f.get("frame", 0) or 0)),
    )
    pitch = metadata.get("pitch_coordinate_system") or {}
    pitch_width = _number(pitch.get("width")) or 12000.0
    pitch_height = _number(pitch.get("height")) or 7000.0
    processed_fps = _number(metadata.get("processed_fps"))
    original_fps = _number(metadata.get("original_fps"))
    total_source_frames = int(metadata.get("total_frames") or 0)
    duration_seconds = (
        total_source_frames / original_fps
        if original_fps and original_fps > 0 and total_source_frames > 0
        else ((frames[-1].get("timestamp", 0) or 0) if frames else 0.0)
    )

    # Gather player observations by persistent tracker ID.
    tracks: dict[str, dict] = {}
    team_observation_counts = Counter()
    null_track_observations = 0
    invalid_player_coordinates = 0
    duplicate_player_track_ids = 0
    total_player_observations = 0
    per_frame_players = []
    per_frame_refs = []
    per_frame_balls = []
    invalid_referee_coordinates = 0
    duplicate_referee_track_ids = 0
    null_referee_track_observations = 0
    invalid_ball_coordinates = 0
    ball_trajectory = []
    ball_confidences = []
    frame_numbers = []
    timestamps = []

    for frame in frames:
        frame_no = frame.get("frame")
        timestamp = _number(frame.get("timestamp"))
        if isinstance(frame_no, (int, float)):
            frame_numbers.append(int(frame_no))
        if timestamp is not None:
            timestamps.append(timestamp)

        players = frame.get("players") or []
        referees = frame.get("referees") or []
        total_player_observations += len(players)
        seen_ids_this_frame = set()

        for player in players:
            track_id = player.get("track_id")
            if track_id is None:
                null_track_observations += 1
            else:
                track_key = str(track_id)
                if track_key in seen_ids_this_frame:
                    duplicate_player_track_ids += 1
                seen_ids_this_frame.add(track_key)

            if not _valid_pitch_xy(player, pitch_width, pitch_height):
                invalid_player_coordinates += 1

            team = player.get("team")
            if team in (0, 1):
                team_observation_counts[int(team)] += 1

            if track_id is None:
                continue

            track_key = str(track_id)
            if track_key not in tracks:
                tracks[track_key] = {
                    "track_id": track_id,
                    "observations": [],
                    "team_votes": Counter(),
                    "raw_team_observations": Counter(),
                    "invalid_coordinate_observations": 0,
                }
            track = tracks[track_key]
            if team in (0, 1):
                track["team_votes"][int(team)] += 1
                track["raw_team_observations"][int(team)] += 1
            else:
                track["raw_team_observations"]["unassigned"] += 1

            x, y = _number(player.get("x")), _number(player.get("y"))
            if x is None or y is None or not (0 <= x <= pitch_width and 0 <= y <= pitch_height):
                track["invalid_coordinate_observations"] += 1
            track["observations"].append({
                "frame": frame_no,
                "timestamp": timestamp,
                "x": x,
                "y": y,
                "observed_team": team if team in (0, 1) else None,
            })

        # Referee quality checks.
        seen_ref_ids = set()
        for referee in referees:
            ref_id = referee.get("track_id")
            if ref_id is None:
                null_referee_track_observations += 1
            elif str(ref_id) in seen_ref_ids:
                duplicate_referee_track_ids += 1
            else:
                seen_ref_ids.add(str(ref_id))
            if not _valid_pitch_xy(referee, pitch_width, pitch_height):
                invalid_referee_coordinates += 1

        # Use the frame record as source of truth for ball detections.
        ball = frame.get("ball")
        if ball is None:
            per_frame_balls.append(False)
        elif not _valid_pitch_xy(ball, pitch_width, pitch_height):
            invalid_ball_coordinates += 1
            per_frame_balls.append(False)
        else:
            per_frame_balls.append(True)
            conf = _number(ball.get("confidence"))
            if conf is not None:
                ball_confidences.append(conf)
            ball_trajectory.append({
                "frame": frame_no,
                "timestamp": timestamp,
                "x": round(_number(ball["x"]), 2),
                "y": round(_number(ball["y"]), 2),
                "confidence": round(conf, 4) if conf is not None else None,
            })

        per_frame_players.append(players)
        per_frame_refs.append(referees)

    # Resolve a track's team by majority of the team labels already present in
    # that track's observations. Ties remain unresolved; this does not retrain
    # or alter the underlying classifier.
    player_summaries = []
    resolved_team_by_track = {}
    team_track_counts = Counter()
    team_player_observations = Counter()
    unresolved_tracks = 0
    conflicting_tracks = 0

    for track_key, track in tracks.items():
        observations = track["observations"]
        votes = track["team_votes"]
        resolved_team = None
        if votes:
            ranked = votes.most_common()
            if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
                resolved_team = int(ranked[0][0])
        if resolved_team is None:
            unresolved_tracks += 1
        else:
            resolved_team_by_track[track_key] = resolved_team
            team_track_counts[resolved_team] += 1
            team_player_observations[resolved_team] += len(observations)
        if len([team for team, count in votes.items() if count > 0]) > 1:
            conflicting_tracks += 1

        observations.sort(key=lambda o: (
            _number(o.get("timestamp")) if _number(o.get("timestamp")) is not None else -1,
            int(o.get("frame") or 0),
        ))
        valid_observations = [o for o in observations if o["x"] is not None and o["y"] is not None]
        seen_times = [o["timestamp"] for o in observations if o["timestamp"] is not None]
        first_seen = min(seen_times) if seen_times else None
        last_seen = max(seen_times) if seen_times else None
        raw_votes = {
            str(k): int(v) for k, v in track["raw_team_observations"].items()
        }

        trajectory = []
        for obs in observations:
            trajectory.append({
                "frame": obs["frame"],
                "timestamp": obs["timestamp"],
                "x": round(obs["x"], 2) if obs["x"] is not None else None,
                "y": round(obs["y"], 2) if obs["y"] is not None else None,
                # Team resolved across the full track, plus original frame label
                "team": resolved_team,
                "observed_team": obs["observed_team"],
            })

        player_summaries.append({
            "track_id": track["track_id"],
            "team": resolved_team,
            "frames_visible": len({o["frame"] for o in observations}),
            "observations": len(observations),
            "first_seen_seconds": round(first_seen, 3) if first_seen is not None else None,
            "last_seen_seconds": round(last_seen, 3) if last_seen is not None else None,
            "track_span_seconds": round(last_seen - first_seen, 3) if first_seen is not None and last_seen is not None else None,
            "observed_team_counts": raw_votes,
            "team_label_conflict": len([k for k in track["team_votes"] if k in (0, 1)]) > 1,
            "invalid_coordinate_observations": track["invalid_coordinate_observations"],
            "trajectory": trajectory,
        })

    player_summaries.sort(key=lambda p: (
        p["team"] is None,
        p["team"] if p["team"] is not None else 99,
        str(p["track_id"]),
    ))

    # Frame-by-frame output uses the track-level resolved team, while preserving
    # raw per-frame labels in each player trajectory above.
    frame_summaries = []
    per_frame_team_observations = Counter()
    total_referee_observations = 0
    for index, frame in enumerate(frames):
        players = frame.get("players") or []
        referees = frame.get("referees") or []
        counts = Counter()
        for player in players:
            track_id = player.get("track_id")
            team = resolved_team_by_track.get(str(track_id)) if track_id is not None else None
            if team in (0, 1):
                counts[team] += 1
                per_frame_team_observations[team] += 1
            else:
                counts["unassigned"] += 1
        total_referee_observations += len(referees)
        ball_visible = per_frame_balls[index]
        frame_summaries.append({
            "frame": frame.get("frame"),
            "timestamp": frame.get("timestamp"),
            "players_total": len(players),
            "team_0_players": counts[0],
            "team_1_players": counts[1],
            "players_unassigned": counts["unassigned"],
            "referees": len(referees),
            "ball_detected": ball_visible,
        })

    frame_count = len(frames)
    ball_detected_frames = sum(per_frame_balls)
    expected_frames = metadata.get("sampled_frames_expected")
    if expected_frames is None:
        expected_frames = frame_count
    timestamps_sorted = sorted(timestamps)
    intervals = [b - a for a, b in zip(timestamps_sorted, timestamps_sorted[1:]) if b > a]
    observed_sample_interval = (sum(intervals) / len(intervals)) if intervals else None

    team_summary = {}
    for team_id in (0, 1):
        team_summary[f"team_{team_id}"] = {
            "unique_player_tracks": int(team_track_counts[team_id]),
            "player_observations_after_track_level_resolution": int(team_player_observations[team_id]),
            "raw_labeled_observations": int(team_observation_counts[team_id]),
        }

    return {
        "schema_version": "1.0",
        "source": {
            "video": metadata.get("video"),
            "raw_frames_processed": frame_count,
            "processing_fps": processed_fps,
            "pitch_coordinate_system": {
                "width": pitch_width,
                "height": pitch_height,
                "units": "source pitch coordinate units; physical calibration not yet verified",
            },
        },
        "match_summary": {
            "duration_seconds": round(duration_seconds, 3),
            "frames_processed": frame_count,
            "expected_sampled_frames": int(expected_frames),
            "frame_coverage_complete": frame_count == int(expected_frames),
            "unique_player_tracks": len(tracks),
            "player_observations": total_player_observations,
            "unique_referee_tracks": len({
                str(r.get("track_id"))
                for f in frames for r in (f.get("referees") or [])
                if r.get("track_id") is not None
            }),
            "referee_observations": total_referee_observations,
        },
        "players": player_summaries,
        "team_summary": team_summary,
        "ball_summary": {
            "detected_frames": int(ball_detected_frames),
            "missing_frames": int(frame_count - ball_detected_frames),
            "detection_rate": round(ball_detected_frames / frame_count, 4) if frame_count else 0.0,
            "mean_detection_confidence": round(sum(ball_confidences) / len(ball_confidences), 4) if ball_confidences else None,
            "trajectory": ball_trajectory,
        },
        "frame_summary": frame_summaries,
        "data_quality": {
            "coordinate_bounds": {
                "pitch_width": pitch_width,
                "pitch_height": pitch_height,
                "invalid_player_observations": invalid_player_coordinates,
                "invalid_referee_observations": invalid_referee_coordinates,
                "invalid_ball_observations": invalid_ball_coordinates,
                "all_exported_coordinates_within_declared_bounds": (
                    invalid_player_coordinates == 0
                    and invalid_referee_coordinates == 0
                    and invalid_ball_coordinates == 0
                ),
                "warning": "Bounds checks do not prove homography or real-world coordinate accuracy.",
            },
            "tracking": {
                "player_observations_without_track_id": null_track_observations,
                "duplicate_player_track_ids_within_frame": duplicate_player_track_ids,
                "referee_observations_without_track_id": null_referee_track_observations,
                "duplicate_referee_track_ids_within_frame": duplicate_referee_track_ids,
            },
            "team_assignment": {
                "method": "majority vote over labels observed for each track; ties stay unresolved",
                "unique_tracks_resolved": len(tracks) - unresolved_tracks,
                "unique_tracks_unresolved": unresolved_tracks,
                "tracks_with_conflicting_raw_team_labels": conflicting_tracks,
                "unassigned_raw_player_observations": sum(
                    1 for f in frames for p in (f.get("players") or [])
                    if p.get("team") not in (0, 1)
                ),
            },
            "sampling": {
                "expected_interval_seconds": round(1 / processed_fps, 4) if processed_fps and processed_fps > 0 else None,
                "mean_observed_interval_seconds": round(observed_sample_interval, 4) if observed_sample_interval is not None else None,
                "frame_numbers_strictly_increasing": all(b > a for a, b in zip(frame_numbers, frame_numbers[1:])),
                "timestamps_strictly_increasing": all(b > a for a, b in zip(timestamps_sorted, timestamps_sorted[1:])),
            },
            "movement_metrics": {
                "speed_and_distance_calculated": False,
                "reason": "Wait until pitch homography and physical scale are validated against the video.",
            },
            "source_diagnostics": raw.get("diagnostics", {}),
        },
    }


def postprocess_match_json(input_path: str | Path, output_path: str | Path) -> dict:
    """Read raw JSON, build analytics-ready JSON, save it, and return it."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    with input_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    processed = build_meaningful_match_json(raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(processed, f, indent=2, ensure_ascii=False)
    return processed



