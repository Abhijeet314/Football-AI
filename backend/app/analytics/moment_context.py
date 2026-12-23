"""Spatial snapshot extraction and counterfactual tactical context for key match moments.

Operates on `meaningful_match.json` and `analytics.json` without re-running computer vision.
All mechanism labels and alternative passing options are evidence-backed geometric proxies
derived from observed player and ball coordinates (not confirmed referee/tackle event feeds).
"""
from __future__ import annotations

import bisect
import math
from collections import Counter, defaultdict
from statistics import median
from typing import Any


def _f(value: Any, default: float | None = None) -> float | None:
    try:
        num = float(value)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _r(value: float | None, digits: int = 1) -> float | None:
    return round(float(value), digits) if value is not None and math.isfinite(float(value)) else None


def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(bx - ax, by - ay)


def _point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
    """Return (perpendicular_distance, clamped_projection_t) from point P to segment A->B."""
    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-9:
        return math.hypot(px - ax, py - ay), 0.0
    t = ((px - ax) * dx + (py - ay) * dy) / seg_len_sq
    t_clamped = max(0.0, min(1.0, t))
    proj_x = ax + t_clamped * dx
    proj_y = ay + t_clamped * dy
    return math.hypot(px - proj_x, py - proj_y), t_clamped


def _zone_label(x: float, y: float, width: float, height: float) -> str:
    """Human-readable spatial 3x3 pitch zone (attacking direction is unknown)."""
    xi = min(2, max(0, int((x / max(width, 1.0)) * 3)))
    yi = min(2, max(0, int((y / max(height, 1.0)) * 3)))
    third = ("Left Third", "Middle Third", "Right Third")[xi]
    lane = ("Top Lane", "Middle Lane", "Bottom Lane")[yi]
    return f"{third}, {lane}"


def _build_frame_index(meaningful: dict[str, Any], width: float, height: float) -> tuple[list[float], dict[float, list[dict[str, Any]]], dict[float, dict[str, Any]]]:
    """Index valid player and ball observations by rounded timestamp."""
    players_by_time: dict[float, list[dict[str, Any]]] = defaultdict(list)
    ball_by_time: dict[float, dict[str, Any]] = {}
    all_times: set[float] = set()

    for player in meaningful.get("players") or []:
        if not isinstance(player, dict):
            continue
        tid = player.get("track_id")
        team = player.get("team")
        if team not in (0, 1):
            team = None
        for obs in player.get("trajectory") or []:
            t = _f(obs.get("timestamp"))
            x = _f(obs.get("x"))
            y = _f(obs.get("y"))
            if t is None or x is None or y is None:
                continue
            if not (0.0 <= x <= width and 0.0 <= y <= height):
                continue
            key = round(t, 3)
            all_times.add(key)
            players_by_time[key].append({
                "track_id": tid,
                "team": team,
                "x": x,
                "y": y,
            })

    for ball in (meaningful.get("ball_summary") or {}).get("trajectory") or []:
        t = _f(ball.get("timestamp"))
        x = _f(ball.get("x"))
        y = _f(ball.get("y"))
        if t is None or x is None or y is None:
            continue
        if not (0.0 <= x <= width and 0.0 <= y <= height):
            continue
        key = round(t, 3)
        all_times.add(key)
        ball_by_time[key] = {
            "x": x,
            "y": y,
            "confidence": _f(ball.get("confidence")),
        }

    return sorted(all_times), players_by_time, ball_by_time


def _nearest_timestamp(sorted_times: list[float], target: float, tolerance: float = 0.6) -> float | None:
    if not sorted_times:
        return None
    idx = bisect.bisect_left(sorted_times, target)
    candidates = []
    if idx < len(sorted_times):
        candidates.append(sorted_times[idx])
    if idx > 0:
        candidates.append(sorted_times[idx - 1])
    best = min(candidates, key=lambda ts: abs(ts - target))
    return best if abs(best - target) <= tolerance else None


def _find_player_in_window(
    sorted_times: list[float],
    players_by_time: dict[float, list[dict[str, Any]]],
    track_id: Any,
    t_end: float,
    lookback_seconds: float = 1.0,
) -> tuple[float | None, dict[str, Any] | None]:
    """Find the latest frame in [t_end - lookback_seconds, t_end] where track_id is visible.

    Prefers frames in [t_end - 0.25, t_end] when present; otherwise returns the most recent
    visible frame within the lookback window.
    """
    if track_id is None or not sorted_times:
        return None, None
    tid_str = str(track_id)
    hi = bisect.bisect_right(sorted_times, t_end + 0.001) - 1
    lo_bound = t_end - lookback_seconds
    for idx in range(hi, -1, -1):
        ts = sorted_times[idx]
        if ts < lo_bound:
            break
        for p in players_by_time.get(ts, []):
            if str(p.get("track_id")) == tid_str:
                return ts, p
    return None, None


def _find_open_teammates(
    carrier: dict[str, Any],
    players_in_frame: list[dict[str, Any]],
    width: float,
    height: float,
    *,
    min_pass_dist: float = 350.0,
    max_pass_dist: float = 7500.0,
    min_open_defender_dist: float = 1000.0,
    min_lane_clearance: float = 450.0,
    top_k: int = 2,
) -> list[dict[str, Any]]:
    """Identify unmarked teammates with an unobstructed passing lane from the ball carrier."""
    team = carrier.get("team")
    if team not in (0, 1):
        return []
    cid = str(carrier.get("track_id"))
    cx, cy = float(carrier["x"]), float(carrier["y"])
    opponents = [p for p in players_in_frame if p.get("team") == 1 - team]
    teammates = [
        p for p in players_in_frame
        if p.get("team") == team and str(p.get("track_id")) != cid
    ]
    if not teammates:
        return []

    options: list[dict[str, Any]] = []
    for mate in teammates:
        tx, ty = float(mate["x"]), float(mate["y"])
        pass_dist = _dist(cx, cy, tx, ty)
        if pass_dist < min_pass_dist or pass_dist > max_pass_dist:
            continue

        if opponents:
            nearest_opp_dist = min(_dist(tx, ty, float(o["x"]), float(o["y"])) for o in opponents)
            lane_clearances = []
            for o in opponents:
                perp_dist, proj_t = _point_to_segment_distance(
                    float(o["x"]), float(o["y"]), cx, cy, tx, ty
                )
                if 0.05 <= proj_t <= 0.95:
                    lane_clearances.append(perp_dist)
            lane_clearance = min(lane_clearances) if lane_clearances else pass_dist
        else:
            nearest_opp_dist = 9999.0
            lane_clearance = 9999.0

        is_open = nearest_opp_dist >= min_open_defender_dist and lane_clearance >= min_lane_clearance
        if not is_open:
            continue

        # Composite score rewarding openness, clean lane, and practical passing distance
        range_bonus = 1.0 if 700.0 <= pass_dist <= 4000.0 else 0.7
        score = (min(nearest_opp_dist, 3000.0) * 0.55 + min(lane_clearance, 2000.0) * 0.45) * range_bonus
        options.append({
            "track_id": mate.get("track_id"),
            "team": team,
            "x": _r(tx),
            "y": _r(ty),
            "zone": _zone_label(tx, ty, width, height),
            "pass_distance_units": _r(pass_dist, 0),
            "nearest_opponent_dist_units": _r(nearest_opp_dist, 0),
            "lane_clearance_units": _r(lane_clearance, 0),
            "option_score": _r(score, 1),
        })

    options.sort(key=lambda item: item["option_score"] or 0.0, reverse=True)
    return options[:top_k]


def _classify_turnover_context(
    ev: dict[str, Any],
    sorted_times: list[float],
    players_by_time: dict[float, list[dict[str, Any]]],
    ball_by_time: dict[float, dict[str, Any]],
    width: float,
    height: float,
) -> dict[str, Any]:
    """Build geometric duel context & counterfactual passing options for a candidate turnover."""
    t_loss = _f(ev.get("timestamp_seconds"), 0.0) or 0.0
    from_id = ev.get("from_track_id")
    to_id = ev.get("to_track_id")
    from_team = ev.get("from_team")
    to_team = ev.get("to_team")
    ball_disp = _f(ev.get("ball_displacement_units"), 0.0) or 0.0

    # Carrier context: prefer latest frame in [t_loss - 1.0, t_loss] where carrier is visible
    t_carrier, carrier = _find_player_in_window(sorted_times, players_by_time, from_id, t_loss, lookback_seconds=1.0)
    t_rec = _nearest_timestamp(sorted_times, t_loss, tolerance=0.5)
    rec_players = players_by_time.get(t_rec, []) if t_rec is not None else []
    recoverer = next((p for p in rec_players if str(p.get("track_id")) == str(to_id)), None)

    carrier_players = players_by_time.get(t_carrier, []) if t_carrier is not None else rec_players
    carrier_opps = [p for p in carrier_players if from_team in (0, 1) and p.get("team") == 1 - from_team]

    carrier_to_recoverer_dist = None
    nearest_defender_at_loss = None
    defenders_within_1000 = 0
    defenders_within_1200 = 0
    closing_speed = None

    if carrier is not None:
        cx, cy = float(carrier["x"]), float(carrier["y"])
        if carrier_opps:
            opp_dists = [_dist(cx, cy, float(o["x"]), float(o["y"])) for o in carrier_opps]
            nearest_defender_at_loss = min(opp_dists)
            defenders_within_1000 = sum(1 for d in opp_dists if d <= 1000.0)
            defenders_within_1200 = sum(1 for d in opp_dists if d <= 1200.0)
        if recoverer is not None:
            carrier_to_recoverer_dist = _dist(cx, cy, float(recoverer["x"]), float(recoverer["y"]))
        # Check closing speed from ~0.5s prior if recoverer & carrier both visible
        t_prev, prev_carrier = _find_player_in_window(sorted_times, players_by_time, from_id, (t_carrier or t_loss) - 0.3, lookback_seconds=0.7)
        if prev_carrier is not None and t_prev is not None and t_carrier is not None and t_carrier > t_prev:
            prev_rec = next((p for p in players_by_time.get(t_prev, []) if str(p.get("track_id")) == str(to_id)), None)
            if prev_rec is not None and carrier_to_recoverer_dist is not None:
                prev_dist = _dist(float(prev_carrier["x"]), float(prev_carrier["y"]), float(prev_rec["x"]), float(prev_rec["y"]))
                closing_speed = (prev_dist - carrier_to_recoverer_dist) / (t_carrier - t_prev)

    # Classify probable turnover mechanism
    if carrier is None:
        mechanism = "contested_transition"
        mechanism_label = "Contested Transition"
    elif (
        ((carrier_to_recoverer_dist is not None and carrier_to_recoverer_dist <= 650.0)
         or (nearest_defender_at_loss is not None and nearest_defender_at_loss <= 650.0))
        and ball_disp <= 1200.0
    ):
        mechanism = "close_contact_dispossession"
        mechanism_label = "Probable Tackle / Close Duel"
    elif (
        (nearest_defender_at_loss is not None and nearest_defender_at_loss <= 1100.0)
        or defenders_within_1200 >= 2
    ) and ball_disp > 1200.0:
        mechanism = "pressured_turnover_or_interception"
        mechanism_label = "Pressured Turnover / Interception"
    elif nearest_defender_at_loss is None or nearest_defender_at_loss > 1100.0:
        mechanism = "interception_or_loose_ball"
        mechanism_label = "Interception / Misplaced Pass"
    else:
        mechanism = "contested_transition"
        mechanism_label = "Contested Transition"

    open_options = _find_open_teammates(carrier, carrier_players, width, height) if carrier is not None else []

    # Reference coordinates & pitch snapshot
    ball_pos = ball_by_time.get(t_rec) if t_rec is not None else None
    ref_x = carrier["x"] if carrier else (recoverer["x"] if recoverer else (ball_pos["x"] if ball_pos else width / 2))
    ref_y = carrier["y"] if carrier else (recoverer["y"] if recoverer else (ball_pos["y"] if ball_pos else height / 2))
    zone = _zone_label(float(ref_x), float(ref_y), width, height)

    # Build human-readable deterministic explanation
    if mechanism == "close_contact_dispossession":
        dist_str = f"{round(carrier_to_recoverer_dist)} units apart" if carrier_to_recoverer_dist is not None else "at close range"
        close_str = f", closing at {round(closing_speed)} units/s" if (closing_speed is not None and closing_speed > 50) else ""
        why = (
            f"At {t_loss:.1f}s ({zone}), Team {from_team} Track #{from_id} likely lost possession in a "
            f"close-contact duel or tackle to Team {to_team} Track #{to_id} ({dist_str}{close_str}; "
            f"{defenders_within_1000} opponent(s) within 1,000 units, ball displacement {round(ball_disp)} units)."
        )
        suggestion = (
            "Shield the ball earlier or release a one-touch pass before the defender closes into tackling range."
        )
    elif mechanism == "pressured_turnover_or_interception":
        nd_str = f"{round(nearest_defender_at_loss)} units" if nearest_defender_at_loss is not None else "close proximity"
        why = (
            f"At {t_loss:.1f}s ({zone}), Team {from_team} Track #{from_id} appears to have turned the ball over "
            f"under defensive pressure ({nd_str} to nearest opponent, {defenders_within_1200} within 1,200 units), "
            f"with Team {to_team} Track #{to_id} recovering after {round(ball_disp)} units of ball travel."
        )
        suggestion = (
            "Offer faster diagonal support angles around the ball carrier to relieve pressure and avoid hurried long balls."
        )
    elif mechanism == "interception_or_loose_ball":
        nd_str = f"{round(nearest_defender_at_loss)} units" if nearest_defender_at_loss is not None else "open space"
        why = (
            f"At {t_loss:.1f}s ({zone}), Team {from_team} Track #{from_id} had relative space (nearest opponent {nd_str}), "
            f"yet possession flipped to Team {to_team} Track #{to_id} after {round(ball_disp)} units of ball travel—suggesting "
            f"a likely interception, misplaced pass, or loose ball."
        )
        suggestion = (
            "Review pass weight, body orientation, and target selection on the video clip at this timestamp."
        )
    else:
        why = (
            f"At {t_loss:.1f}s ({zone}), possession changed from Team {from_team} Track #{from_id} to "
            f"Team {to_team} Track #{to_id} (ball displacement {round(ball_disp)} units). Carrier position was briefly "
            f"occluded prior to recovery, limiting duel-distance certainty."
        )
        suggestion = (
            "Inspect the video sequence around this timestamp to verify whether occlusion or a contested second ball drove the switch."
        )

    if open_options:
        best = open_options[0]
        alt_text = (
            f" Before the loss, teammate Track #{best['track_id']} appeared unmarked "
            f"(nearest opponent {int(best['nearest_opponent_dist_units'])} units away, "
            f"passing-lane clearance {int(best['lane_clearance_units'])} units, pass distance {int(best['pass_distance_units'])} units) "
            f"in the {best['zone']}."
        )
        why += alt_text
        suggestion = f"Consider releasing the ball earlier toward unmarked Track #{best['track_id']} ({best['zone']}). " + suggestion

    # Snapshot players for mini-pitch rendering (use carrier frame if available, else recovery frame)
    snap_players = [
        {"track_id": p["track_id"], "team": p["team"], "x": _r(p["x"]), "y": _r(p["y"])}
        for p in carrier_players
    ]
    # Ensure recoverer is represented in snapshot if missing from carrier frame
    if recoverer is not None and not any(str(p["track_id"]) == str(to_id) for p in snap_players):
        snap_players.append({
            "track_id": recoverer["track_id"],
            "team": recoverer["team"],
            "x": _r(recoverer["x"]),
            "y": _r(recoverer["y"]),
        })

    # Ranking score prioritizes richer geometric evidence & open alternatives
    score = 1.0
    if carrier is not None:
        score += 2.0
    if recoverer is not None:
        score += 1.5
    if mechanism == "close_contact_dispossession":
        score += 2.5
    elif mechanism == "pressured_turnover_or_interception":
        score += 1.8
    if open_options:
        score += 2.0
    if len(snap_players) >= 10:
        score += 1.0

    return {
        "id": f"turnover-{t_loss:.2f}-{from_id}-{to_id}",
        "category": "Turnover",
        "mechanism": mechanism,
        "mechanism_label": mechanism_label,
        "badge": "info" if mechanism != "close_contact_dispossession" else "warning",
        "timestamp_seconds": _r(t_loss, 2),
        "title": f"{mechanism_label} · T{from_team} #{from_id} → T{to_team} #{to_id}",
        "zone": zone,
        "team": from_team,
        "from_track_id": from_id,
        "to_track_id": to_id,
        "from_team": from_team,
        "to_team": to_team,
        "metrics": {
            "Mechanism": mechanism_label,
            "Carrier–Recoverer Dist": f"{round(carrier_to_recoverer_dist)} u" if carrier_to_recoverer_dist is not None else "Occluded",
            "Nearest Defender": f"{round(nearest_defender_at_loss)} u" if nearest_defender_at_loss is not None else "—",
            "Ball Travel": f"{round(ball_disp)} u",
        },
        "evidence": {
            "t_carrier": _r(t_carrier, 2) if t_carrier is not None else None,
            "carrier_to_recoverer_dist_units": _r(carrier_to_recoverer_dist, 1),
            "nearest_defender_dist_units": _r(nearest_defender_at_loss, 1),
            "defenders_within_1000_units": defenders_within_1000,
            "closing_speed_units_per_s": _r(closing_speed, 1),
            "ball_displacement_units": _r(ball_disp, 1),
            "open_passing_options": open_options,
        },
        "open_passing_options": open_options,
        "rule_explanation": why,
        "coaching_suggestion": suggestion,
        "explanation": why,
        "pitch_snapshot": {
            "players": snap_players,
            "ball": {"x": _r(ball_pos["x"]), "y": _r(ball_pos["y"])} if ball_pos else None,
            "carrier_id": from_id,
            "recoverer_id": to_id,
            "open_option_id": open_options[0]["track_id"] if open_options else None,
            "team": from_team,
        },
        "_score": score,
    }


def _enrich_carry(
    carry: dict[str, Any],
    sorted_times: list[float],
    players_by_time: dict[float, list[dict[str, Any]]],
    ball_by_time: dict[float, dict[str, Any]],
    width: float,
    height: float,
) -> dict[str, Any]:
    t_start = _f(carry.get("timestamp_start_seconds"), 0.0) or 0.0
    t_end = _f(carry.get("timestamp_end_seconds"), t_start) or t_start
    tid = carry.get("track_id")
    team = carry.get("team")
    disp = _f(carry.get("ball_displacement_units"), 0.0) or 0.0
    dur = _f(carry.get("duration_seconds"), max(0.0, t_end - t_start)) or 0.0

    t_snap, carrier = _find_player_in_window(sorted_times, players_by_time, tid, t_end, lookback_seconds=0.8)
    players = players_by_time.get(t_snap, []) if t_snap is not None else []
    ball_pos = ball_by_time.get(t_snap) if t_snap is not None else None
    t_init, start_carrier = _find_player_in_window(sorted_times, players_by_time, tid, t_start, lookback_seconds=0.5)

    start_zone = _zone_label(start_carrier["x"], start_carrier["y"], width, height) if start_carrier else "Pitch"
    end_zone = _zone_label(carrier["x"], carrier["y"], width, height) if carrier else start_zone

    nearest_opp_dist = None
    if carrier is not None and team in (0, 1):
        opps = [p for p in players if p.get("team") == 1 - team]
        if opps:
            nearest_opp_dist = min(_dist(carrier["x"], carrier["y"], o["x"], o["y"]) for o in opps)

    open_options = _find_open_teammates(carrier, players, width, height) if carrier is not None else []
    opp_str = f" (nearest defender {round(nearest_opp_dist)} units away)" if nearest_opp_dist is not None else ""
    why = (
        f"Between {t_start:.1f}s and {t_end:.1f}s, Team {team} Track #{tid} carried the ball for approximately "
        f"{round(disp)} coordinate units over {dur:.2f}s (from {start_zone} to {end_zone}){opp_str}."
    )
    if open_options:
        best = open_options[0]
        why += (
            f" At the end of the drive, teammate Track #{best['track_id']} was unmarked in the {best['zone']} "
            f"(nearest opponent {int(best['nearest_opponent_dist_units'])} units, lane clearance {int(best['lane_clearance_units'])} units)."
        )
        suggestion = f"Look to link the progressive carry with open teammate Track #{best['track_id']} before defenders recover."
    else:
        suggestion = "Reward ball carriers driving into open space; ensure forward runners stretch the back line simultaneously."

    score = disp / 500.0 + (1.5 if carrier is not None else 0.0) + (1.0 if open_options else 0.0)
    return {
        "id": f"carry-{t_start:.2f}-{tid}",
        "category": "Progression",
        "mechanism": "progressive_carry",
        "mechanism_label": "Breakout Carry",
        "badge": "positive",
        "timestamp_seconds": _r(t_start, 2),
        "title": f"Breakout Carry · Team {team} Track #{tid}",
        "zone": end_zone,
        "team": team,
        "from_track_id": tid,
        "to_track_id": open_options[0]["track_id"] if open_options else None,
        "metrics": {
            "Duration": f"{dur:.2f}s",
            "Displacement": f"{round(disp)} u",
            "Nearest Defender": f"{round(nearest_opp_dist)} u" if nearest_opp_dist is not None else "—",
        },
        "evidence": {
            "start_zone": start_zone,
            "end_zone": end_zone,
            "displacement_units": _r(disp, 1),
            "duration_seconds": _r(dur, 2),
            "nearest_defender_dist_units": _r(nearest_opp_dist, 1),
            "open_passing_options": open_options,
        },
        "open_passing_options": open_options,
        "rule_explanation": why,
        "coaching_suggestion": suggestion,
        "explanation": why,
        "pitch_snapshot": {
            "players": [
                {"track_id": p["track_id"], "team": p["team"], "x": _r(p["x"]), "y": _r(p["y"])}
                for p in players
            ],
            "ball": {"x": _r(ball_pos["x"]), "y": _r(ball_pos["y"])} if ball_pos else None,
            "carrier_id": tid,
            "recoverer_id": None,
            "open_option_id": open_options[0]["track_id"] if open_options else None,
            "team": team,
        },
        "_score": score,
    }


def _enrich_shot(
    shot: dict[str, Any],
    sorted_times: list[float],
    players_by_time: dict[float, list[dict[str, Any]]],
    ball_by_time: dict[float, dict[str, Any]],
    width: float,
    height: float,
) -> dict[str, Any]:
    ts = _f(shot.get("timestamp_seconds"), 0.0) or 0.0
    norm_rate = _f(shot.get("normalized_pitch_rate_per_second"), 0.0) or 0.0
    t_snap = _nearest_timestamp(sorted_times, ts, tolerance=0.5)
    players = players_by_time.get(t_snap, []) if t_snap is not None else []
    ball_pos = ball_by_time.get(t_snap) if t_snap is not None else None

    shooter = None
    nearest_def_dist = None
    if ball_pos is not None and players:
        shooter = min(players, key=lambda p: _dist(ball_pos["x"], ball_pos["y"], p["x"], p["y"]))
        if shooter.get("team") in (0, 1):
            opps = [p for p in players if p.get("team") == 1 - shooter["team"]]
            if opps:
                nearest_def_dist = min(_dist(shooter["x"], shooter["y"], o["x"], o["y"]) for o in opps)

    open_options = _find_open_teammates(shooter, players, width, height) if shooter is not None else []
    ref_x = ball_pos["x"] if ball_pos else (shooter["x"] if shooter else width / 2)
    ref_y = ball_pos["y"] if ball_pos else (shooter["y"] if shooter else height / 2)
    zone = _zone_label(ref_x, ref_y, width, height)
    team = shooter.get("team") if shooter else None

    shooter_str = f"closest to Team {team} Track #{shooter['track_id']}" if shooter else "near the central goal corridor"
    why = (
        f"At {ts:.1f}s ({zone}), rapid goal-directed ball motion was flagged (normalized pitch rate {norm_rate:.3f}/s), "
        f"{shooter_str}."
    )
    if nearest_def_dist is not None:
        why += f" Nearest opposing defender was {round(nearest_def_dist)} units away."
    if open_options:
        best = open_options[0]
        why += (
            f" Support option Track #{best['track_id']} was unmarked in the {best['zone']} "
            f"(nearest defender {int(best['nearest_opponent_dist_units'])} units away) as a potential cutback/square pass."
        )
        suggestion = f"Review shot selection vs. squaring the ball to unmarked Track #{best['track_id']}."
    else:
        suggestion = "Verify on video whether this was a genuine shot attempt, clearance, or goalkeeper distribution."

    score = min(norm_rate, 3.0) + (1.5 if shooter is not None else 0.0) + (1.0 if ball_pos is not None else 0.0)
    return {
        "id": f"shot-{ts:.2f}",
        "category": "Shot Candidate",
        "mechanism": "candidate_shot_motion",
        "mechanism_label": "Shot / Goal-Threat Motion",
        "badge": "danger",
        "timestamp_seconds": _r(ts, 2),
        "title": f"Candidate Shot Motion · {zone}",
        "zone": zone,
        "team": team,
        "from_track_id": shooter["track_id"] if shooter else None,
        "to_track_id": open_options[0]["track_id"] if open_options else None,
        "metrics": {
            "Ball Rate": f"{norm_rate:.2f} pitch/s",
            "Closest Player": f"T{team} #{shooter['track_id']}" if shooter else "Unknown",
            "Nearest Defender": f"{round(nearest_def_dist)} u" if nearest_def_dist is not None else "—",
        },
        "evidence": {
            "normalized_pitch_rate_per_second": _r(norm_rate, 4),
            "closest_player_track_id": shooter["track_id"] if shooter else None,
            "nearest_defender_dist_units": _r(nearest_def_dist, 1),
            "open_passing_options": open_options,
        },
        "open_passing_options": open_options,
        "rule_explanation": why,
        "coaching_suggestion": suggestion,
        "explanation": why,
        "pitch_snapshot": {
            "players": [
                {"track_id": p["track_id"], "team": p["team"], "x": _r(p["x"]), "y": _r(p["y"])}
                for p in players
            ],
            "ball": {"x": _r(ball_pos["x"]), "y": _r(ball_pos["y"])} if ball_pos else None,
            "carrier_id": shooter["track_id"] if shooter else None,
            "recoverer_id": None,
            "open_option_id": open_options[0]["track_id"] if open_options else None,
            "team": team,
        },
        "_score": score,
    }


def _enrich_shape_breakdowns(
    analytics: dict[str, Any],
    sorted_times: list[float],
    players_by_time: dict[float, list[dict[str, Any]]],
    ball_by_time: dict[float, dict[str, Any]],
    width: float,
    height: float,
) -> list[dict[str, Any]]:
    timeline = (analytics.get("advanced") or {}).get("team_shape_timeline") or []
    if not timeline:
        return []

    moments: list[dict[str, Any]] = []
    for team_id in (0, 1):
        key = f"team_{team_id}"
        valid_values = [
            _f((w.get(key) or {}).get("compactness_index_0_100"))
            for w in timeline
            if ((w.get(key) or {}).get("player_count") or 0) >= 5
            and _f((w.get(key) or {}).get("compactness_index_0_100")) is not None
        ]
        if not valid_values:
            continue
        team_med = median(valid_values)
        # Dynamic threshold handles both absolute collapse (<35) and relative stretches on real clips
        rel_threshold = min(78.0, team_med - 6.0)

        for w in timeline:
            s = w.get(key) or {}
            comp = _f(s.get("compactness_index_0_100"))
            p_count = int(s.get("player_count") or 0)
            if comp is None or p_count < 5:
                continue
            if comp >= 35.0 and comp > rel_threshold:
                continue

            t_start = _f(w.get("start_seconds"), 0.0) or 0.0
            t_end = _f(w.get("end_seconds"), t_start + 5.0) or (t_start + 5.0)
            t_mid = (t_start + t_end) * 0.5
            t_snap = _nearest_timestamp(sorted_times, t_mid, tolerance=2.5)
            players = players_by_time.get(t_snap, []) if t_snap is not None else []
            ball_pos = ball_by_time.get(t_snap) if t_snap is not None else None
            lat = _f(s.get("lateral_span_pct"))
            lon = _f(s.get("longitudinal_span_pct"))
            bins = s.get("players_by_longitudinal_third") or [0, 0, 0]
            severity = "Severe Shape Breakdown" if comp < 35.0 else "Stretched Team Shape"
            drop = team_med - comp

            why = (
                f"During {t_start:.0f}–{t_end:.0f}s, Team {team_id}'s compactness dropped to {comp:.1f}/100 "
                f"({drop:.1f} points below its median of {team_med:.1f}), with lateral width {lat:.1f}% and "
                f"longitudinal depth {lon:.1f}%. Distribution across pitch thirds was [{bins[0]} / {bins[1]} / {bins[2]}]."
            )
            suggestion = (
                "Squeeze the vertical gap between defensive and midfield lines to deny central line-breaking passes."
            )
            moments.append({
                "id": f"shape-t{team_id}-{t_start:.0f}",
                "category": "Shape Stretch",
                "mechanism": "shape_breakdown" if comp < 35.0 else "relative_shape_stretch",
                "mechanism_label": severity,
                "badge": "warning",
                "timestamp_seconds": _r(t_start, 2),
                "title": f"{severity} · Team {team_id} ({t_start:.0f}–{t_end:.0f}s)",
                "zone": "Team Block",
                "team": team_id,
                "from_track_id": None,
                "to_track_id": None,
                "metrics": {
                    "Compactness": f"{comp:.1f} (med {team_med:.1f})",
                    "Width Spread": f"{lat:.1f}%" if lat is not None else "—",
                    "Depth / Thirds": f"{bins[0]}/{bins[1]}/{bins[2]}",
                },
                "evidence": {
                    "compactness_index_0_100": _r(comp, 2),
                    "team_median_compactness": _r(team_med, 2),
                    "lateral_span_pct": _r(lat, 2),
                    "longitudinal_span_pct": _r(lon, 2),
                    "players_by_longitudinal_third": bins,
                    "open_passing_options": [],
                },
                "open_passing_options": [],
                "rule_explanation": why,
                "coaching_suggestion": suggestion,
                "explanation": why,
                "pitch_snapshot": {
                    "players": [
                        {"track_id": p["track_id"], "team": p["team"], "x": _r(p["x"]), "y": _r(p["y"])}
                        for p in players
                    ],
                    "ball": {"x": _r(ball_pos["x"]), "y": _r(ball_pos["y"])} if ball_pos else None,
                    "carrier_id": None,
                    "recoverer_id": None,
                    "open_option_id": None,
                    "team": team_id,
                },
                "_score": drop + (5.0 if comp < 35.0 else 0.0),
            })

    return moments


def extract_enriched_key_moments(
    analytics: dict[str, Any],
    meaningful: dict[str, Any],
    max_moments: int = 16,
) -> list[dict[str, Any]]:
    """Extract, enrich, rank, and chronologically return the top key tactical moments."""
    pitch = (meaningful.get("source") or {}).get("pitch_coordinate_system") or {}
    width = _f(pitch.get("width"), 12000.0) or 12000.0
    height = _f(pitch.get("height"), 7000.0) or 7000.0
    sorted_times, players_by_time, ball_by_time = _build_frame_index(meaningful, width, height)

    advanced = analytics.get("advanced") or {}
    events = advanced.get("events") or {}

    turnovers = [
        _classify_turnover_context(ev, sorted_times, players_by_time, ball_by_time, width, height)
        for ev in (events.get("candidate_turnovers") or [])
    ]
    carries = [
        _enrich_carry(c, sorted_times, players_by_time, ball_by_time, width, height)
        for c in ((advanced.get("ball_carries") or {}).get("candidate_carries") or [])
    ]
    shots = [
        _enrich_shot(s, sorted_times, players_by_time, ball_by_time, width, height)
        for s in ((events.get("shots_and_xg") or {}).get("candidate_shots") or [])
    ]
    shapes = _enrich_shape_breakdowns(analytics, sorted_times, players_by_time, ball_by_time, width, height)

    for bucket in (turnovers, carries, shots, shapes):
        bucket.sort(key=lambda item: item.get("_score", 0.0), reverse=True)

    # Quota-balanced selection so every tactical dimension appears in the report
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    quotas = [(turnovers, 7), (carries, 3), (shots, 3), (shapes, 3)]
    for bucket, limit in quotas:
        for item in bucket[:limit]:
            if item["id"] not in used_ids and len(selected) < max_moments:
                selected.append(item)
                used_ids.add(item["id"])

    # Backfill if any category had fewer than its quota
    if len(selected) < max_moments:
        leftovers = [m for m in (turnovers + carries + shots + shapes) if m["id"] not in used_ids]
        leftovers.sort(key=lambda item: item.get("_score", 0.0), reverse=True)
        for item in leftovers:
            if len(selected) >= max_moments:
                break
            selected.append(item)
            used_ids.add(item["id"])

    # Sort chronologically and strip internal scoring field
    selected.sort(key=lambda item: float(item.get("timestamp_seconds") or 0.0))
    for item in selected:
        item.pop("_score", None)
    return selected


def select_report_players(
    analytics: dict[str, Any],
    meaningful: dict[str, Any],
    max_players: int = 16,
) -> list[dict[str, Any]]:
    """Rank and return substantive player tracks (filtering out short micro-fragments)."""
    control_map = {
        str(p.get("track_id")): p
        for p in ((analytics.get("advanced") or {}).get("player_control_time") or [])
        if p.get("track_id") is not None
    }
    pitch = (meaningful.get("source") or {}).get("pitch_coordinate_system") or {}
    width = _f(pitch.get("width"), 12000.0) or 12000.0
    height = _f(pitch.get("height"), 7000.0) or 7000.0

    # Precompute top zone per track
    top_zone_by_track: dict[str, str] = {}
    for mp in meaningful.get("players") or []:
        tid = mp.get("track_id")
        if tid is None:
            continue
        zc = Counter()
        for pt in mp.get("trajectory") or []:
            x, y = _f(pt.get("x")), _f(pt.get("y"))
            if x is not None and y is not None and 0 <= x <= width and 0 <= y <= height:
                zc[_zone_label(x, y, width, height)] += 1
        if zc:
            top_zone_by_track[str(tid)] = zc.most_common(1)[0][0]

    candidates = [p for p in (analytics.get("players") or []) if p.get("team") in (0, 1)]
    substantive = [p for p in candidates if int(p.get("observations") or 0) >= 10]
    pool = substantive if len(substantive) >= min(6, len(candidates)) else candidates
    pool.sort(key=lambda p: (int(p.get("observations") or 0), float(p.get("track_span_seconds") or 0.0)), reverse=True)

    result: list[dict[str, Any]] = []
    for p in pool[:max_players]:
        tid = p.get("track_id")
        move = p.get("movement_proxy") or {}
        path_len = _f(move.get("observed_path_length_coordinate_units"), 0.0) or 0.0
        span = _f(p.get("track_span_seconds"), 0.0) or 0.0
        avg_pos = p.get("average_position") or {}
        ctrl = control_map.get(str(tid)) or {}
        result.append({
            "track_id": tid,
            "team": p.get("team"),
            "observations": int(p.get("observations") or 0),
            "track_span_seconds": _r(span, 1),
            "first_seen_seconds": p.get("first_seen_seconds"),
            "last_seen_seconds": p.get("last_seen_seconds"),
            "avg_x_pct": avg_pos.get("x_percent_of_pitch"),
            "avg_y_pct": avg_pos.get("y_percent_of_pitch"),
            "top_zone": top_zone_by_track.get(str(tid), "—"),
            "movement_units": _r(path_len, 0),
            "estimated_speed_units_per_s": _r(path_len / span, 1) if span > 0 else None,
            "control_seconds": _r(_f(ctrl.get("estimated_control_seconds"), 0.0), 2),
            "control_share_pct": _r(_f(ctrl.get("share_of_assigned_control_pct"), 0.0), 2),
        })
    return result
