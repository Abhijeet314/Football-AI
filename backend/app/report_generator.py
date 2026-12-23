"""Automated Match Tactical Report Generator (.docx) with 2D visual snapshots
and grounded Groq LLM / deterministic coaching narratives.
"""
from __future__ import annotations

import io
import json
import math
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

from .analytics.moment_context import extract_enriched_key_moments, select_report_players
from .config import GROQ_API_KEY, GROQ_MODEL
from .jobs import get_job, job_directory

PITCH_W = 12000.0
PITCH_H = 7000.0


_RESAMPLE_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")


@lru_cache(maxsize=32)
def _load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
    )
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _to_png_bytes(img: Image.Image, target_w: int, target_h: int) -> io.BytesIO:
    resized = img.resize((target_w, target_h), _RESAMPLE_LANCZOS)
    buf = io.BytesIO()
    resized.save(buf, format="PNG", dpi=(240, 240))
    buf.seek(0)
    return buf


def _draw_pitch_lines(d: ImageDraw.ImageDraw, x1: float, y1: float, x2: float, y2: float,
                      line_color=(64, 128, 102), bg_color=(12, 38, 30), width: int = 3):
    w = x2 - x1
    h = y2 - y1
    d.rectangle([x1, y1, x2, y2], fill=bg_color, outline=line_color, width=width)
    # Halfway line & center circle
    mx = x1 + w / 2
    my = y1 + h / 2
    d.line([mx, y1, mx, y2], fill=line_color, width=width)
    cr = h * 0.18
    d.ellipse([mx - cr, my - cr, mx + cr, my + cr], outline=line_color, width=width)
    d.ellipse([mx - 5, my - 5, mx + 5, my + 5], fill=line_color)
    # Left & right penalty boxes and 6-yard areas
    d.rectangle([x1, y1 + h * 0.23, x1 + w * 0.15, y1 + h * 0.77], outline=line_color, width=width)
    d.rectangle([x1, y1 + h * 0.36, x1 + w * 0.055, y1 + h * 0.64], outline=line_color, width=width)
    d.rectangle([x2 - w * 0.15, y1 + h * 0.23, x2, y1 + h * 0.77], outline=line_color, width=width)
    d.rectangle([x2 - w * 0.055, y1 + h * 0.36, x2, y1 + h * 0.64], outline=line_color, width=width)


def _draw_arrow(d: ImageDraw.ImageDraw, x1: float, y1: float, x2: float, y2: float,
                color, width: int = 5, head: float = 18.0, dashed: bool = False):
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 12:
        return
    ang = math.atan2(y2 - y1, x2 - x1)
    # Pull back slightly so arrow doesn't bury the target dot
    tx = x2 - math.cos(ang) * 18
    ty = y2 - math.sin(ang) * 18
    sx = x1 + math.cos(ang) * 18
    sy = y1 + math.sin(ang) * 18
    if dashed:
        dash_len, gap_len = 16.0, 10.0
        total = math.hypot(tx - sx, ty - sy)
        pos = 0.0
        while pos < total:
            end = min(total, pos + dash_len)
            px1 = sx + (tx - sx) * (pos / total)
            py1 = sy + (ty - sy) * (pos / total)
            px2 = sx + (tx - sx) * (end / total)
            py2 = sy + (ty - sy) * (end / total)
            d.line([px1, py1, px2, py2], fill=color, width=width)
            pos += dash_len + gap_len
    else:
        d.line([sx, sy, tx, ty], fill=color, width=width)
    p1 = (tx - head * math.cos(ang - 0.45), ty - head * math.sin(ang - 0.45))
    p2 = (tx - head * math.cos(ang + 0.45), ty - head * math.sin(ang + 0.45))
    d.polygon([(tx, ty), p1, p2], fill=color)


# ---------------------------------------------------------------------------
# Visual Renderers (2x Supersampled Pillow)
# ---------------------------------------------------------------------------
def _render_moment_snapshot_png(moment: dict[str, Any]) -> io.BytesIO:
    """Render a 2D tactical pitch diagram highlighting players, ball, duel & open passing option."""
    W, H = 900, 500
    s = 2
    img = Image.new("RGB", (W * s, H * s), (11, 20, 32))
    d = ImageDraw.Draw(img)

    pad_x, pad_top, pad_bot = 52, 92, 94
    px1, py1, px2, py2 = pad_x, pad_top, W * s - pad_x, H * s - pad_bot
    _draw_pitch_lines(d, px1, py1, px2, py2, line_color=(72, 134, 108), bg_color=(11, 35, 28), width=3)

    # Header bar
    hdr = f"{moment.get('title', 'Key Moment')}   |   t = {moment.get('timestamp_seconds', 0):.1f}s   |   {moment.get('zone', '')}"
    d.text((pad_x, 28), hdr[:96], font=_load_font(28, True), fill=(241, 245, 249))

    def sx(x: float) -> float:
        return px1 + (x / PITCH_W) * (px2 - px1)

    def sy(y: float) -> float:
        return py1 + (y / PITCH_H) * (py2 - py1)

    snap = moment.get("pitch_snapshot") or {}
    players = snap.get("players") or []
    carrier_id = snap.get("carrier_id")
    recoverer_id = snap.get("recoverer_id")
    open_id = snap.get("open_option_id")

    pmap = {str(p.get("track_id")): p for p in players if p.get("track_id") is not None}
    carrier = pmap.get(str(carrier_id)) if carrier_id is not None else None
    recoverer = pmap.get(str(recoverer_id)) if recoverer_id is not None else None
    open_opt = pmap.get(str(open_id)) if open_id is not None else None

    # Draw counterfactual open passing lane arrow (dashed green)
    if carrier and open_opt:
        _draw_arrow(
            d, sx(carrier["x"]), sy(carrier["y"]), sx(open_opt["x"]), sy(open_opt["y"]),
            color=(52, 211, 153), width=6, head=22, dashed=True,
        )

    # Draw turnover/dispossession arrow (solid coral red)
    if carrier and recoverer:
        _draw_arrow(
            d, sx(carrier["x"]), sy(carrier["y"]), sx(recoverer["x"]), sy(recoverer["y"]),
            color=(251, 113, 133), width=6, head=22, dashed=False,
        )

    # Draw player dots
    f_id = _load_font(19, True)
    for p in players:
        if p.get("x") is None or p.get("y") is None:
            continue
        cx, cy = sx(float(p["x"])), sy(float(p["y"]))
        tid = str(p.get("track_id"))
        team = p.get("team")
        fill = (56, 189, 248) if team == 0 else ((244, 114, 182) if team == 1 else (148, 163, 184))
        is_carrier = carrier_id is not None and tid == str(carrier_id)
        is_rec = recoverer_id is not None and tid == str(recoverer_id)
        is_open = open_id is not None and tid == str(open_id)

        if is_carrier:
            d.ellipse([cx - 32, cy - 32, cx + 32, cy + 32], outline=(251, 191, 36), width=5)
        elif is_rec:
            d.ellipse([cx - 32, cy - 32, cx + 32, cy + 32], outline=(251, 113, 133), width=5)
        elif is_open:
            d.ellipse([cx - 32, cy - 32, cx + 32, cy + 32], outline=(52, 211, 153), width=5)

        r = 22 if (is_carrier or is_rec or is_open) else 17
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=(8, 17, 29), width=3)
        lbl = f"{tid}"
        tb = d.textbbox((0, 0), lbl, font=f_id)
        d.text((cx - (tb[2] - tb[0]) / 2, cy - (tb[3] - tb[1]) / 2 - 2), lbl, font=f_id, fill=(10, 18, 28))

    # Draw ball
    ball = snap.get("ball")
    if ball and ball.get("x") is not None and ball.get("y") is not None:
        bx, by = sx(float(ball["x"])), sy(float(ball["y"]))
        d.ellipse([bx - 13, by - 13, bx + 13, by + 13], fill=(246, 201, 103), outline=(255, 255, 255), width=3)

    # Legend bar
    ly = H * s - 56
    lf = _load_font(20, False)
    legend_items = [
        ((56, 189, 248), "Team 0"),
        ((244, 114, 182), "Team 1"),
        ((246, 201, 103), "Ball / Carrier"),
        ((251, 113, 133), "Recoverer / Loss"),
        ((52, 211, 153), "Open Option (Dashed)"),
    ]
    lx = pad_x
    for col, text in legend_items:
        d.ellipse([lx, ly + 4, lx + 20, ly + 24], fill=col)
        d.text((lx + 28, ly + 1), text, font=lf, fill=(203, 213, 225))
        tb = d.textbbox((0, 0), text, font=lf)
        lx += (tb[2] - tb[0]) + 62

    return _to_png_bytes(img, W, H)


def _render_team_heatmaps_png(analytics: dict[str, Any]) -> io.BytesIO | None:
    teams = analytics.get("teams") or {}
    h0 = ((teams.get("team_0") or {}).get("heatmap") or {}).get("counts")
    h1 = ((teams.get("team_1") or {}).get("heatmap") or {}).get("counts")
    if not h0 or not h1:
        return None
    vmax = max(1, max(max(r) for r in h0), max(max(r) for r in h1))
    W, H = 960, 380
    s = 2
    img = Image.new("RGB", (W * s, H * s), (255, 255, 255))
    d = ImageDraw.Draw(img)

    d.text((40, 20), "Team Spatial Density Heatmaps (12 × 7 Pitch Grid)", font=_load_font(30, True), fill=(15, 23, 42))
    rows, cols = len(h0), len(h0[0])
    pw, ph = 880, 513
    cw, ch = pw / cols, ph / rows
    py = 135

    def cell_rgb(val, base):
        t = (max(0, val) / vmax) ** 0.72
        bg = (13, 38, 30)
        return tuple(int(bg[c] + t * (base[c] - bg[c])) for c in range(3))

    for title, mat, base_rgb, px in (
        (f"Team 0 — {(teams.get('team_0') or {}).get('player_observations', 0):,} obs", h0, (56, 189, 248), 40),
        (f"Team 1 — {(teams.get('team_1') or {}).get('player_observations', 0):,} obs", h1, (244, 114, 182), 1000),
    ):
        d.text((px, py - 44), title, font=_load_font(24, True), fill=(30, 41, 59))
        for r in range(rows):
            for c in range(cols):
                val = mat[r][c]
                x1, y1 = int(px + c * cw), int(py + r * ch)
                x2, y2 = int(px + (c + 1) * cw), int(py + (r + 1) * ch)
                d.rectangle([x1, y1, x2, y2], fill=cell_rgb(val, base_rgb), outline=(46, 90, 72), width=1)
        # Pitch lines underneath numbers
        lc = (226, 232, 240)
        d.rectangle([px, py, px + pw, py + ph], outline=lc, width=3)
        d.line([px + pw / 2, py, px + pw / 2, py + ph], fill=lc, width=2)
        cr = ph * 0.18
        d.ellipse([px + pw / 2 - cr, py + ph / 2 - cr, px + pw / 2 + cr, py + ph / 2 + cr], outline=lc, width=2)
        d.rectangle([px, py + ph * 0.23, px + pw * 0.15, py + ph * 0.77], outline=lc, width=2)
        d.rectangle([px + pw * 0.85, py + ph * 0.23, px + pw, py + ph * 0.77], outline=lc, width=2)

        nf = _load_font(17, True)
        for r in range(rows):
            for c in range(cols):
                val = mat[r][c]
                x1, y1 = int(px + c * cw), int(py + r * ch)
                txt = str(val)
                tb = d.textbbox((0, 0), txt, font=nf)
                fg = (15, 23, 42) if val >= vmax * 0.55 else (248, 250, 252)
                d.text((x1 + (cw - (tb[2] - tb[0])) / 2, y1 + (ch - (tb[3] - tb[1])) / 2), txt, font=nf, fill=fg)

    d.text((40, H * s - 56), f"Peak cell density: {vmax:,} observations. Coordinates reflect uncalibrated 12,000 × 7,000 pitch units.",
           font=_load_font(19, False), fill=(100, 116, 139))
    return _to_png_bytes(img, W, H)


def _render_shape_timeline_png(analytics: dict[str, Any]) -> io.BytesIO | None:
    tl = (analytics.get("advanced") or {}).get("team_shape_timeline") or []
    if len(tl) < 2:
        return None
    times = [float(w.get("start_seconds") or 0.0) for w in tl]
    max_t = max(times) or 1.0
    c0 = [(w.get("team_0") or {}).get("compactness_index_0_100") for w in tl]
    c1 = [(w.get("team_1") or {}).get("compactness_index_0_100") for w in tl]
    w0 = [(w.get("team_0") or {}).get("lateral_span_pct") for w in tl]
    w1 = [(w.get("team_1") or {}).get("lateral_span_pct") for w in tl]

    W, H = 960, 440
    s = 2
    img = Image.new("RGB", (W * s, H * s), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((44, 18), "5-Second Team Shape Evolution (Compactness & Lateral Width)", font=_load_font(28, True), fill=(15, 23, 42))
    d.rectangle([1480, 22, 1512, 46], fill=(14, 165, 233))
    d.text((1522, 18), "Team 0", font=_load_font(20, True), fill=(15, 23, 42))
    d.rectangle([1640, 22, 1672, 46], fill=(236, 72, 153))
    d.text((1682, 18), "Team 1", font=_load_font(20, True), fill=(15, 23, 42))

    def plot(rect, title, s0, s1, ymin, ymax):
        x1, y1, x2, y2 = rect
        d.rectangle([x1, y1, x2, y2], outline=(203, 213, 225), width=2)
        d.text((x1, y1 - 36), title, font=_load_font(22, True), fill=(30, 41, 59))
        for g in range(5):
            val = ymin + (ymax - ymin) * g / 4
            gy = int(y2 - (y2 - y1) * g / 4)
            d.line([x1, gy, x2, gy], fill=(226, 232, 240), width=2)
            lb = str(int(round(val)))
            tb = d.textbbox((0, 0), lb, font=_load_font(17))
            d.text((x1 - (tb[2] - tb[0]) - 10, gy - 11), lb, font=_load_font(17), fill=(100, 116, 139))
        for series, col in ((s0, (14, 165, 233)), (s1, (236, 72, 153))):
            pts = []
            for t, v in zip(times, series):
                if v is None:
                    if len(pts) >= 2:
                        d.line(pts, fill=col, width=4)
                    pts = []
                    continue
                vc = max(ymin, min(ymax, float(v)))
                px = x1 + (t / max_t) * (x2 - x1)
                py = y2 - ((vc - ymin) / (ymax - ymin)) * (y2 - y1)
                pts.append((px, py))
            if len(pts) >= 2:
                d.line(pts, fill=col, width=4)

    vals_c = [float(v) for v in (c0 + c1) if v is not None]
    c_min = max(0.0, min(vals_c) - 5.0) if vals_c else 0.0
    plot((105, 118, W * s - 44, 410), "Team Compactness Index (0–100, Higher = More Compact)", c0, c1, c_min, 100.0)
    plot((105, 505, W * s - 44, 795), "Lateral Pitch Width Spread (% of Pitch Height)", w0, w1, 0.0, 100.0)
    d.text((105, 815), f"Time: 0s to {int(round(max_t))}s across {len(tl)} five-second windows.", font=_load_font(18), fill=(100, 116, 139))
    return _to_png_bytes(img, W, H)


def _render_player_trajectories_png(top_players: list[dict[str, Any]], meaningful: dict[str, Any]) -> io.BytesIO | None:
    if not top_players:
        return None
    # Pick up to 4 players (prefer 2 from Team 0, 2 from Team 1)
    t0 = [p for p in top_players if p.get("team") == 0][:2]
    t1 = [p for p in top_players if p.get("team") == 1][:2]
    chosen = (t0 + t1)[:4]
    if len(chosen) < 4:
        used = {str(p["track_id"]) for p in chosen}
        for p in top_players:
            if len(chosen) >= 4:
                break
            if str(p["track_id"]) not in used:
                chosen.append(p)
                used.add(str(p["track_id"]))
    if not chosen:
        return None

    traj_map = {
        str(p.get("track_id")): p.get("trajectory") or []
        for p in (meaningful.get("players") or [])
        if p.get("track_id") is not None
    }
    W, H = 960, 560
    s = 2
    img = Image.new("RGB", (W * s, H * s), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((44, 20), "Top Tracked Player Movement Trajectories (Start ●  →  End ○)", font=_load_font(28, True), fill=(15, 23, 42))

    cols, pw, ph = 2, 880, 440
    gx0, gy0, gx_gap, gy_gap = 44, 110, 68, 92
    for idx, p in enumerate(chosen):
        r, c = divmod(idx, cols)
        x1 = gx0 + c * (pw + gx_gap)
        y1 = gy0 + r * (ph + gy_gap)
        x2, y2 = x1 + pw, y1 + ph
        team = p.get("team")
        col = (56, 189, 248) if team == 0 else (244, 114, 182)
        title = f"Team {team} · Track #{p['track_id']}  ({p['observations']} obs, {p['movement_units'] or 0:,.0f} units)"
        d.text((x1, y1 - 36), title, font=_load_font(22, True), fill=(30, 41, 59))
        _draw_pitch_lines(d, x1, y1, x2, y2, line_color=(64, 128, 102), bg_color=(11, 35, 28), width=2)

        pts = [
            (x1 + (float(pt["x"]) / PITCH_W) * pw, y1 + (float(pt["y"]) / PITCH_H) * ph)
            for pt in traj_map.get(str(p["track_id"]), [])
            if pt.get("x") is not None and pt.get("y") is not None
        ]
        if len(pts) > 1:
            d.line(pts, fill=col, width=4)
        for px, py in pts[::3]:
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
        if pts:
            sx0, sy0 = pts[0]
            ex0, ey0 = pts[-1]
            d.ellipse([sx0 - 11, sy0 - 11, sx0 + 11, sy0 + 11], fill=col, outline=(8, 17, 29), width=3)
            d.ellipse([ex0 - 11, ey0 - 11, ex0 + 11, ey0 + 11], fill=col, outline=(255, 255, 255), width=3)

    return _to_png_bytes(img, W, H)


# ---------------------------------------------------------------------------
# Grounded Groq LLM Narrative Enhancement (with Deterministic Fallback)
# ---------------------------------------------------------------------------
def _default_executive_summary(analytics: dict[str, Any], top_players: list[dict[str, Any]], moments: list[dict[str, Any]]) -> dict[str, Any]:
    ov = analytics.get("overview") or {}
    adv = analytics.get("advanced") or {}
    poss = adv.get("possession") or {}
    sp = adv.get("spatial_control_proxy") or {}
    ev = adv.get("events") or {}
    press = adv.get("pressure_proximity_proxy") or {}

    t0_s = poss.get("team_0_controlled_seconds_estimate")
    t1_s = poss.get("team_1_controlled_seconds_estimate")
    un_s = poss.get("unknown_or_unassigned_seconds_estimate")
    vor0 = sp.get("team_0_area_share_pct")
    vor1 = sp.get("team_1_area_share_pct")
    turn_count = (ev.get("transitions") or {}).get("candidate_transition_count", ev.get("candidate_turnover_count", 0))
    open_opt_count = sum(1 for m in moments if m.get("open_passing_options"))

    p1 = (
        f"This automated tactical report summarizes {ov.get('duration_seconds', 0):.1f}s of match footage "
        f"({ov.get('frames_processed', 0)} sampled frames at {analytics.get('source', {}).get('processing_fps', 0):.2f} FPS). "
        f"Estimated assigned ball control totaled {t0_s}s for Team 0 and {t1_s}s for Team 1 "
        f"(with {un_s}s unassigned/unobserved; possession percentages remain gated at {poss.get('minimum_required_ball_detection_coverage_pct', 75)}% ball coverage). "
        f"On geometric Voronoi pitch reach, Team 0 held {vor0}% and Team 1 held {vor1}%."
    )
    p2 = (
        f"The analytics engine flagged {ev.get('candidate_pass_count', 0)} candidate passes, {turn_count} candidate turnovers/transitions, "
        f"{(adv.get('ball_carries') or {}).get('candidate_carry_count', 0)} candidate carries, and "
        f"{(ev.get('shots_and_xg') or {}).get('candidate_shot_count', 0)} candidate shot-like motions. "
        f"Opponents applied close proximity (<=1,000 units) on {press.get('near_opponent_sample_pct')}% of valid ball-owner samples. "
        f"Across {len(moments)} selected key moments analyzed below, {open_opt_count} had at least one unmarked teammate with a clear passing lane."
    )
    priorities = [
        "Review close-contact and pressured turnovers in Section 4 alongside the dashed green alternative passing lanes.",
        "Evaluate the stretched shape windows where compactness dropped below the team median.",
        "Cross-check top Track IDs against match video, noting that broadcast camera cuts can split one player across multiple IDs.",
    ]
    if top_players:
        lead = top_players[0]
        priorities.append(
            f"Inspect Team {lead['team']} Track #{lead['track_id']} as the highest-observed track ({lead['observations']} frames, {lead['movement_units'] or 0:,.0f} coordinate units)."
        )
    return {"paragraphs": [p1, p2], "priorities": priorities}


def _enhance_narratives_with_groq(
    analytics: dict[str, Any],
    top_players: list[dict[str, Any]],
    moments: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    exec_summary = _default_executive_summary(analytics, top_players, moments)
    if not GROQ_API_KEY:
        return exec_summary, "metrics_fallback"

    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY, timeout=30.0, max_retries=1)
    except Exception:
        return exec_summary, "metrics_fallback"

    used_groq = False
    # 1. Executive Summary
    try:
        adv = analytics.get("advanced") or {}
        compact_stats = {
            "overview": analytics.get("overview"),
            "possession": {
                k: (adv.get("possession") or {}).get(k)
                for k in ("status", "team_0_controlled_seconds_estimate", "team_1_controlled_seconds_estimate", "unknown_or_unassigned_seconds_estimate", "ball_detection_coverage_pct")
            },
            "spatial_control": adv.get("spatial_control_proxy"),
            "pressure": adv.get("pressure_proximity_proxy"),
            "event_counts": {
                "candidate_passes": (adv.get("events") or {}).get("candidate_pass_count"),
                "candidate_turnovers": (adv.get("events") or {}).get("candidate_turnover_count"),
                "candidate_carries": (adv.get("ball_carries") or {}).get("candidate_carry_count"),
                "candidate_shots": ((adv.get("events") or {}).get("shots_and_xg") or {}).get("candidate_shot_count"),
            },
            "top_players": [
                {k: p[k] for k in ("track_id", "team", "observations", "movement_units", "control_seconds", "top_zone")}
                for p in top_players[:6]
            ],
        }
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            temperature=0.25,
            max_completion_tokens=600,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an elite football tactical analyst writing an executive summary for a coach. "
                        "Use ONLY the provided JSON stats. Never invent player names, goals, xG, or metres; coordinates are uncalibrated units. "
                        "Return JSON: {\"paragraphs\": [str, str], \"priorities\": [str, str, str]}."
                    ),
                },
                {"role": "user", "content": json.dumps(compact_stats, ensure_ascii=False, separators=(",", ":"))},
            ],
        )
        parsed = json.loads(resp.choices[0].message.content or "{}")
        if isinstance(parsed.get("paragraphs"), list) and parsed["paragraphs"]:
            exec_summary["paragraphs"] = [str(x).strip() for x in parsed["paragraphs"][:3] if str(x).strip()]
            used_groq = True
        if isinstance(parsed.get("priorities"), list) and parsed["priorities"]:
            exec_summary["priorities"] = [str(x).strip() for x in parsed["priorities"][:4] if str(x).strip()]
    except Exception:
        pass

    # 2. Batched Key Moments Commentary (max 6 moments per request, max 3 batches)
    for start in range(0, min(len(moments), 18), 6):
        batch = moments[start:start + 6]
        payload = [
            {
                "id": m["id"],
                "t": m["timestamp_seconds"],
                "category": m["category"],
                "mechanism": m["mechanism_label"],
                "zone": m["zone"],
                "from_track": m.get("from_track_id"),
                "to_track": m.get("to_track_id"),
                "evidence": m.get("evidence"),
            }
            for m in batch
        ]
        try:
            resp = client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=0.25,
                max_completion_tokens=850,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a football analyst narrating key tactical moments from tracking geometry. "
                            "For each moment id, write a concise 2-sentence 'explanation' of what PROBABLY happened "
                            "(use probabilistic language like 'likely', 'appears to', 'possible close duel/tackle') "
                            "and mention any open_passing_options if present (e.g., unmarked Track #ID with clear lane). "
                            "Also provide a 1-sentence 'suggestion'. Cite only exact Track IDs, timestamps, and units from the data. "
                            "Return JSON mapping each id to {\"explanation\": str, \"suggestion\": str}."
                        ),
                    },
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
                ],
            )
            parsed = json.loads(resp.choices[0].message.content or "{}")
            if isinstance(parsed, dict):
                for m in batch:
                    item = parsed.get(m["id"])
                    if isinstance(item, dict) and item.get("explanation"):
                        m["explanation"] = str(item["explanation"]).strip()
                        if item.get("suggestion"):
                            m["coaching_suggestion"] = str(item["suggestion"]).strip()
                        used_groq = True
        except Exception:
            continue

    return exec_summary, ("groq" if used_groq else "metrics_fallback")


# ---------------------------------------------------------------------------
# DOCX Formatting Helpers
# ---------------------------------------------------------------------------
def _style_table(tbl, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None):
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:color="334155"/>'
        '<w:left w:val="single" w:sz="4" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="6" w:color="334155"/>'
        '<w:right w:val="single" w:sz="4" w:color="CBD5E1"/>'
        '<w:insideH w:val="single" w:sz="4" w:color="E2E8F0"/>'
        '<w:insideV w:val="single" w:sz="4" w:color="E2E8F0"/>'
        '</w:tblBorders>'
    ))
    hdr_row = tbl.rows[0]
    hdr_row._tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for ci, h in enumerate(headers):
        c = hdr_row.cells[ci]
        if col_widths:
            c.width = Inches(col_widths[ci])
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="0F172A"/>'))
        p = c.paragraphs[0]
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.space_before = Pt(2)
        r = p.add_run(h)
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)
        r.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for ri, row in enumerate(rows):
        robj = tbl.rows[ri + 1]
        robj._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        fill = "F8FAFC" if ri % 2 == 1 else "FFFFFF"
        for ci, val in enumerate(row):
            c = robj.cells[ci]
            if col_widths:
                c.width = Inches(col_widths[ci])
            c.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill}"/>'))
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(9.0)


def _add_callout(doc: Document, title: str, text: str, border_hex: str = "0284C7", bg_hex: str = "F0F9FF"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = tbl.rows[0].cells[0]
    c.width = Inches(6.9)
    tcPr = c._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg_hex}"/>'))
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:color="CBD5E1"/>'
        f'<w:left w:val="single" w:sz="18" w:color="{border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:color="CBD5E1"/>'
        f'<w:right w:val="single" w:sz="4" w:color="CBD5E1"/>'
        '</w:tcBorders>'
    ))
    p = c.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.line_spacing = 1.25
    rt = p.add_run(title + "  ")
    rt.font.name = "Calibri"
    rt.font.size = Pt(9.5)
    rt.bold = True
    rt.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    rb = p.add_run(text)
    rb.font.name = "Calibri"
    rb.font.size = Pt(9.5)


def _add_page_number(run):
    for xml in (
        r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"),
        r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"),
        r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"),
        r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"),
    ):
        run._r.append(parse_xml(xml))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def get_or_build_key_moments(job_id: str, refresh: bool = False, max_moments: int = 16) -> dict[str, Any]:
    """Return enriched key moments and substantive top players for UI & report reuse."""
    outputs = job_directory(job_id) / "outputs"
    cache_path = outputs / "key_moments_report.json"
    if cache_path.is_file() and not refresh:
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

    analytics_path = outputs / "analytics.json"
    meaningful_path = outputs / "meaningful_match.json"
    if not analytics_path.is_file() or not meaningful_path.is_file():
        raise FileNotFoundError("Match analytics files are not ready yet.")

    analytics = json.loads(analytics_path.read_text(encoding="utf-8"))
    meaningful = json.loads(meaningful_path.read_text(encoding="utf-8"))
    moments = extract_enriched_key_moments(analytics, meaningful, max_moments=max_moments)
    top_players = select_report_players(analytics, meaningful, max_players=16)
    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "narrative_mode": "deterministic_rules",
        "moments_count": len(moments),
        "players_count": len(top_players),
        "key_moments": moments,
        "top_players": top_players,
    }
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def generate_match_report(
    job_id: str,
    *,
    refresh: bool = False,
    use_llm: bool = True,
    max_moments: int = 16,
    max_players: int = 16,
) -> dict[str, Any]:
    """Generate and persist a full visual Match Tactical Report (.docx)."""
    record = get_job(job_id) or {}
    outputs = job_directory(job_id) / "outputs"
    report_path = outputs / "match_report.docx"
    cache_path = outputs / "key_moments_report.json"

    if report_path.is_file() and cache_path.is_file() and not refresh:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            return {
                "job_id": job_id,
                "filename": report_path.name,
                "download_url": f"/api/jobs/{job_id}/files/{report_path.name}",
                "cached": True,
                "narrative_mode": cached.get("narrative_mode", "metrics_fallback"),
                "moments_included": cached.get("moments_count", len(cached.get("key_moments", []))),
                "players_included": cached.get("players_count", len(cached.get("top_players", []))),
                "file_size_bytes": report_path.stat().st_size,
            }
        except (OSError, json.JSONDecodeError):
            pass

    analytics_path = outputs / "analytics.json"
    meaningful_path = outputs / "meaningful_match.json"
    if not analytics_path.is_file() or not meaningful_path.is_file():
        raise FileNotFoundError("Match analytics files are not ready yet.")

    analytics = json.loads(analytics_path.read_text(encoding="utf-8"))
    meaningful = json.loads(meaningful_path.read_text(encoding="utf-8"))
    moments = extract_enriched_key_moments(analytics, meaningful, max_moments=max_moments)
    top_players = select_report_players(analytics, meaningful, max_players=max_players)

    if use_llm:
        exec_summary, narrative_mode = _enhance_narratives_with_groq(analytics, top_players, moments)
    else:
        exec_summary = _default_executive_summary(analytics, top_players, moments)
        narrative_mode = "metrics_fallback"

    # Persist enriched moments cache so the Key Moments UI shows the same explanations
    moments_payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "narrative_mode": narrative_mode,
        "moments_count": len(moments),
        "players_count": len(top_players),
        "key_moments": moments,
        "top_players": top_players,
    }
    cache_path.write_text(json.dumps(moments_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build DOCX Document
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.75)
    sec.bottom_margin = Inches(0.7)
    sec.left_margin = Inches(0.75)
    sec.right_margin = Inches(0.75)
    sec.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hdr.add_run(f"PitchIQ Pro Match Tactical Report  |  {record.get('original_filename') or 'Match'}")
    hrun.font.name = "Calibri"
    hrun.font.size = Pt(8.5)
    hrun.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    ftr = sec.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr1 = ftr.add_run("Intelligent Sports Analytics Assistant  ·  Page ")
    fr1.font.name = "Calibri"
    fr1.font.size = Pt(8.5)
    fr1.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    fr_pg = ftr.add_run()
    fr_pg.font.name = "Calibri"
    fr_pg.font.size = Pt(8.5)
    _add_page_number(fr_pg)

    def section_heading(num: str, title: str, page_break: bool = False):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12 if not page_break else 2)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        if page_break:
            p.paragraph_format.page_break_before = True
        rn = p.add_run(f"{num}  ")
        rn.font.name = "Calibri"
        rn.font.size = Pt(14)
        rn.bold = True
        rn.font.color.rgb = RGBColor(0x02, 0x84, 0xC7)
        rt = p.add_run(title)
        rt.font.name = "Calibri"
        rt.font.size = Pt(14)
        rt.bold = True
        rt.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        p._p.get_or_add_pPr().append(parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="4" w:color="0284C7"/></w:pBdr>'
        ))

    # --- TITLE BANNER ---
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    bc = banner.rows[0].cells[0]
    bc.width = Inches(7.0)
    bc._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="0F172A"/>'))
    bp = bc.paragraphs[0]
    bp.paragraph_format.space_before = Pt(16)
    bp.paragraph_format.space_after = Pt(4)
    bp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    k = bp.add_run("PITCHIQ PRO  ·  AUTOMATED MATCH TACTICAL REPORT\n")
    k.font.size = Pt(9.5)
    k.bold = True
    k.font.color.rgb = RGBColor(0x38, 0xBD, 0xF8)
    t_run = bp.add_run(record.get("original_filename") or (analytics.get("source") or {}).get("video") or "Match Analysis")
    t_run.font.size = Pt(22)
    t_run.bold = True
    t_run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    bp2 = bc.add_paragraph()
    bp2.paragraph_format.space_after = Pt(14)
    sub = bp2.add_run(
        f"Job {job_id[:8].upper()}  ·  Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  ·  "
        f"Narrative Engine: {'Groq AI (' + GROQ_MODEL + ')' if narrative_mode == 'groq' else 'Deterministic Evidence Engine'}"
    )
    sub.font.size = Pt(9.5)
    sub.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    ov = analytics.get("overview") or {}
    adv = analytics.get("advanced") or {}
    poss = adv.get("possession") or {}
    sp = adv.get("spatial_control_proxy") or {}
    ev = adv.get("events") or {}
    press = adv.get("pressure_proximity_proxy") or {}

    vinfo = record.get("video_info") or {}
    meta_rows = [
        ["Match Duration", f"{ov.get('duration_seconds', 0):.1f} seconds", "Sampled Frames", f"{ov.get('frames_processed', 0):,} @ {(analytics.get('source') or {}).get('processing_fps', 0):.2f} FPS"],
        ["Video Resolution", f"{vinfo.get('width', '—')} × {vinfo.get('height', '—')}", "Ball Detection Rate", f"{ov.get('ball_detection_rate_percent', 0):.1f}% (conf {ov.get('mean_ball_detection_confidence', '—')})"],
        ["Unique Track IDs", f"{ov.get('unique_player_tracks', 0):,} (T0: {ov.get('team_0_player_tracks', 0)} · T1: {ov.get('team_1_player_tracks', 0)})", "Moments Detailed", f"{len(moments)} selected key moments"],
    ]
    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(4)
    mtbl = doc.add_table(rows=len(meta_rows) + 1, cols=4)
    _style_table(mtbl, ["Parameter", "Value", "Parameter", "Value"], meta_rows, [1.45, 2.05, 1.45, 2.05])

    # --- SECTION 1: EXECUTIVE SUMMARY ---
    section_heading("01", "Executive Tactical Summary & Match KPIs")
    for para_text in exec_summary.get("paragraphs", []):
        p = doc.add_paragraph(para_text)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_after = Pt(6)

    if exec_summary.get("priorities"):
        pr_p = doc.add_paragraph()
        pr_p.paragraph_format.space_before = Pt(2)
        pr_p.paragraph_format.space_after = Pt(2)
        r = pr_p.add_run("Key Coaching Priorities:")
        r.bold = True
        r.font.size = Pt(10.5)
        for item in exec_summary["priorities"]:
            bp = doc.add_paragraph(item, style="List Bullet")
            bp.paragraph_format.space_after = Pt(2)
            bp.paragraph_format.line_spacing = 1.15

    kpi_rows = [
        ["Assigned Ball Control (Estimate)", f"T0: {poss.get('team_0_controlled_seconds_estimate', '—')}s  |  T1: {poss.get('team_1_controlled_seconds_estimate', '—')}s", f"Unassigned: {poss.get('unknown_or_unassigned_seconds_estimate', '—')}s ({poss.get('status', '—')})"],
        ["Voronoi Spatial Control Share", f"T0: {sp.get('team_0_area_share_pct', '—')}%  |  T1: {sp.get('team_1_area_share_pct', '—')}%", f"{sp.get('sampled_frames', 0)} frames @ ~1 Hz"],
        ["Pressure Proximity (<=1,000 u)", f"{press.get('near_opponent_sample_pct', '—')}% near opponent", f"Mean nearest defender: {press.get('mean_nearest_opponent_distance_units', '—')} u"],
        ["Candidate Passes / Network Links", f"{ev.get('candidate_pass_count', 0)} passes / {len(ev.get('passing_network_edges') or [])} links", "Same-team ownership transfer >=300 u"],
        ["Candidate Turnovers / Carries / Shots", f"{ev.get('candidate_turnover_count', 0)} TO / {(adv.get('ball_carries') or {}).get('candidate_carry_count', 0)} carries / {((ev.get('shots_and_xg') or {}).get('candidate_shot_count', 0))} shots", "Heuristic candidates (not confirmed events)"],
    ]
    p_kpi = doc.add_paragraph()
    p_kpi.paragraph_format.space_after = Pt(2)
    ktbl = doc.add_table(rows=len(kpi_rows) + 1, cols=3)
    _style_table(ktbl, ["Match KPI", "Measured / Estimated Value", "Context / Notes"], kpi_rows, [2.1, 2.5, 2.4])

    # --- SECTION 2: TEAM SPATIAL & TACTICAL ANALYSIS ---
    section_heading("02", "Team Spatial & Tactical Analysis", page_break=True)
    hm_buf = _render_team_heatmaps_png(analytics)
    if hm_buf:
        doc.add_paragraph().add_run().add_picture(hm_buf, width=Inches(6.95))
    sh_buf = _render_shape_timeline_png(analytics)
    if sh_buf:
        p_img = doc.add_paragraph()
        p_img.paragraph_format.space_before = Pt(8)
        p_img.add_run().add_picture(sh_buf, width=Inches(6.95))

    # 3x3 Top Zones Table
    t0_zones = ((adv.get("team_zone_occupancy") or {}).get("team_0") or {}).get("zones") or []
    t1_zones = ((adv.get("team_zone_occupancy") or {}).get("team_1") or {}).get("zones") or []
    z_rows = []
    for i in range(min(5, max(len(t0_zones), len(t1_zones)))):
        z0 = t0_zones[i] if i < len(t0_zones) else None
        z1 = t1_zones[i] if i < len(t1_zones) else None
        z_rows.append([
            f"#{i + 1}",
            f"{z0['zone']} ({z0['observation_share_pct']}% · {z0['observations']} obs)" if z0 else "—",
            f"{z1['zone']} ({z1['observation_share_pct']}% · {z1['observations']} obs)" if z1 else "—",
        ])
    if z_rows:
        p_z = doc.add_paragraph()
        p_z.paragraph_format.space_before = Pt(8)
        p_z.add_run("Top 5 Occupied 3×3 Territorial Zones").bold = True
        ztbl = doc.add_table(rows=len(z_rows) + 1, cols=3)
        _style_table(ztbl, ["Rank", "Team 0 (Cyan)", "Team 1 (Pink)"], z_rows, [0.7, 3.15, 3.15])

    # --- SECTION 3: PLAYER-BASED ANALYSIS ---
    section_heading("03", "Player-Based Analysis (Top Substantive Tracks)", page_break=True)
    p_note = doc.add_paragraph(
        f"Showing the top {len(top_players)} longest-observed player tracks (filtering out brief <10-observation micro-fragments "
        "caused by broadcast camera cuts or occlusion). Note: Track IDs represent tracker identities, not jersey numbers."
    )
    p_note.paragraph_format.space_after = Pt(6)

    p_rows = [
        [
            f"#{p['track_id']}",
            f"T{p['team']}",
            str(p["observations"]),
            f"{p['track_span_seconds']}s",
            f"{p['avg_x_pct']}%, {p['avg_y_pct']}%" if p.get("avg_x_pct") is not None else "—",
            f"{p['movement_units']:,.0f} u" if p.get("movement_units") is not None else "—",
            f"{p['estimated_speed_units_per_s']:.0f} u/s" if p.get("estimated_speed_units_per_s") is not None else "—",
            f"{p['control_seconds']:.1f}s ({p['control_share_pct']:.1f}%)" if p.get("control_seconds") else "0.0s",
        ]
        for p in top_players
    ]
    if p_rows:
        ptbl = doc.add_table(rows=len(p_rows) + 1, cols=8)
        _style_table(
            ptbl,
            ["Track", "Team", "Obs", "Active", "Avg (X, Y)", "Move Proxy", "Rate", "Control"],
            p_rows,
            [0.65, 0.55, 0.55, 0.7, 1.05, 1.1, 0.9, 1.5],
        )

    traj_buf = _render_player_trajectories_png(top_players, meaningful)
    if traj_buf:
        p_tr = doc.add_paragraph()
        p_tr.paragraph_format.space_before = Pt(10)
        p_tr.add_run().add_picture(traj_buf, width=Inches(6.95))

    # --- SECTION 4: KEY TACTICAL MOMENTS & COUNTERFACTUAL ANALYSIS ---
    section_heading("04", "Key Tactical Moments & Counterfactual Explanations", page_break=True)
    _add_callout(
        doc,
        "How to Read This Section:",
        "Each key moment reconstructs a 2D pitch snapshot from tracking data around the event timestamp. "
        "Solid red arrows show probable turnover/dispossession links; dashed green arrows highlight unmarked "
        "teammates with unobstructed passing lanes identified before the ball was lost. All event causes are "
        "probabilistic geometric interpretations—verify critical plays against match video.",
        border_hex="059669",
        bg_hex="ECFDF5",
    )

    for idx, moment in enumerate(moments, start=1):
        # Insert page break every 2 moments so diagrams + explanations never orphan
        p_mh = doc.add_paragraph()
        if idx > 1 and idx % 2 == 1:
            p_mh.paragraph_format.page_break_before = True
        p_mh.paragraph_format.space_before = Pt(10)
        p_mh.paragraph_format.space_after = Pt(3)
        p_mh.paragraph_format.keep_with_next = True
        rb_num = p_mh.add_run(f"Moment {idx}  ·  {moment.get('timestamp_seconds', 0):.1f}s  ·  ")
        rb_num.bold = True
        rb_num.font.size = Pt(11.5)
        rb_num.font.color.rgb = RGBColor(0x02, 0x84, 0xC7)
        rb_t = p_mh.add_run(moment.get("title", "Key Moment"))
        rb_t.bold = True
        rb_t.font.size = Pt(11.5)
        rb_t.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

        snap_buf = _render_moment_snapshot_png(moment)
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_after = Pt(3)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(snap_buf, width=Inches(6.65))

        _add_callout(
            doc,
            "What Probably Happened:",
            moment.get("explanation") or moment.get("rule_explanation") or "",
            border_hex="0284C7" if moment.get("category") != "Shot Candidate" else "DC2626",
            bg_hex="F8FAFC",
        )
        if moment.get("coaching_suggestion"):
            p_cs = doc.add_paragraph()
            p_cs.paragraph_format.space_before = Pt(2)
            p_cs.paragraph_format.space_after = Pt(4)
            rc1 = p_cs.add_run("Coaching Takeaway: ")
            rc1.bold = True
            rc1.font.size = Pt(9.5)
            rc1.font.color.rgb = RGBColor(0x06, 0x5F, 0x46)
            rc2 = p_cs.add_run(moment["coaching_suggestion"])
            rc2.font.size = Pt(9.5)

    # --- SECTION 5: DATA QUALITY & LIMITATIONS ---
    section_heading("05", "Data Quality, Tracking Reliability & Caveats", page_break=True)
    tq = analytics.get("tracking_quality") or {}
    dq_rows = [
        ["Ball Detection Coverage", f"{poss.get('ball_detection_coverage_pct', ov.get('ball_detection_rate_percent', '—'))}%", "Possession % requires >=75% ball coverage and >=60% assigned control."],
        ["Exported Unique Track IDs", f"{tq.get('distinct_track_ids', ov.get('unique_player_tracks', '—')):,}", "Broadcast camera-angle cuts cause ByteTrack ID resets; one player may have multiple IDs."],
        ["Short Tracks (< 1.0 s)", f"{tq.get('tracks_under_1_second', '—')} ({tq.get('tracks_under_1_second_pct', '—')}%)", "Fragmentation indicator; true ID-switch rates require labelled ground truth."],
        ["Median Track Span", f"{tq.get('median_track_span_seconds', '—')} s ({tq.get('median_observations_per_track', '—')} obs)", "Reflects shot duration, occlusion, and sampling cadence."],
        ["Coordinate Scale", "Uncalibrated 12,000 × 7,000 units", "Distances & speeds are relative proxies—not verified metres or km/h."],
    ]
    qtbl = doc.add_table(rows=len(dq_rows) + 1, cols=3)
    _style_table(qtbl, ["Quality Metric", "Observed Value", "Interpretation / Caveat"], dq_rows, [1.85, 1.85, 3.3])

    warnings = ((analytics.get("data_quality") or {}).get("warnings") or [])[:6]
    if warnings:
        wp = doc.add_paragraph()
        wp.paragraph_format.space_before = Pt(8)
        wp.paragraph_format.space_after = Pt(2)
        wp.add_run("Automated Pipeline Caveats:").bold = True
        for w in warnings:
            b = doc.add_paragraph(str(w), style="List Bullet")
            b.paragraph_format.space_after = Pt(2)

    doc.save(str(report_path))
    return {
        "job_id": job_id,
        "filename": report_path.name,
        "download_url": f"/api/jobs/{job_id}/files/{report_path.name}",
        "cached": False,
        "narrative_mode": narrative_mode,
        "moments_included": len(moments),
        "players_included": len(top_players),
        "file_size_bytes": report_path.stat().st_size,
    }
