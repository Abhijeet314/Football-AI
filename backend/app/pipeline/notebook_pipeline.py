"""Local inference/video pipeline for the bundled football ONNX models."""
from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm
from sports.common.view import ViewTransformer
from sports.common.team import TeamClassifier
from sports.configs.soccer import SoccerPitchConfiguration
from sports.annotators.soccer import (
    draw_pitch,
    draw_points_on_pitch,
    draw_pitch_voronoi_diagram,
    draw_paths_on_pitch,
)
from ..device import configure_vision_device
from .local_models import load_local_models

CONFIG = SoccerPitchConfiguration()
PLAYER_DETECTION_MODEL = None
FIELD_DETECTION_MODEL = None
team_classifier = None
TEAM_CLASSIFIER_SOURCE_VIDEO_PATH = None
LAST_PIPELINE_DIAGNOSTICS = {}
TRAINING_DETECTION_CACHE = {}


def get_last_pipeline_diagnostics() -> dict:
    return dict(LAST_PIPELINE_DIAGNOSTICS)


def _summarize_track_quality(frame_records: list[dict], processing_fps: float) -> dict:
    """Summarize short tracklets; this proxy is not a ground-truth ID-switch metric."""
    from statistics import median
    by_track: dict[str, list[float]] = defaultdict(list)
    counts_per_frame = []
    for frame in frame_records:
        seen = set()
        try:
            timestamp = float(frame.get("timestamp"))
        except (TypeError, ValueError):
            continue
        for item in frame.get("players", []) or []:
            track_id = item.get("track_id")
            if track_id is None or str(track_id) in seen:
                continue
            key = str(track_id)
            seen.add(key)
            by_track[key].append(timestamp)
        counts_per_frame.append(len(seen))

    spans, observations = [], []
    for timestamps in by_track.values():
        ordered = sorted(set(timestamps))
        if ordered:
            spans.append(max(0.0, ordered[-1] - ordered[0]))
            observations.append(len(ordered))
    under_1 = sum(span < 1.0 for span in spans)
    under_2 = sum(span < 2.0 for span in spans)
    return {
        "exported_track_ids": len(by_track),
        "tracks_with_fewer_than_3_observations": sum(n < 3 for n in observations),
        "tracks_with_span_under_1_second": under_1,
        "tracks_with_span_under_2_seconds": under_2,
        "tracks_under_1_second_pct": round(100.0 * under_1 / len(spans), 2) if spans else None,
        "median_observations_per_track": float(median(observations)) if observations else None,
        "median_track_span_seconds": round(float(median(spans)), 3) if spans else None,
        "max_distinct_track_ids_in_one_sample": max(counts_per_frame, default=0),
        "sampled_fps": round(float(processing_fps), 3),
        "identity_switch_count": None,
        "interpretation": "Short-lived track IDs can indicate fragmentation, but can also be brief appearances or missed detections. True identity-switch metrics require labelled tracking ground truth.",
    }

def _stitch_obvious_short_track_fragments(frame_records: list[dict], processing_fps: float) -> dict:
    """Conservatively merge sequential same-team micro-tracklets with close endpoints only.

    This is a small heuristic, not learned ReID: it requires same team, no time overlap,
    at least one fragment with <=2 observations, a short gap, and close pitch coordinates.
    """
    enabled = os.getenv("TRACKLET_STITCHING_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
    if not enabled or not frame_records:
        return {"enabled": enabled, "merged_track_ids": 0, "original_track_ids": 0, "final_track_ids": 0}
    max_gap = float(os.getenv("TRACKLET_STITCH_MAX_GAP_SECONDS", "0.75"))
    max_distance = float(os.getenv("TRACKLET_STITCH_MAX_DISTANCE_UNITS", "450"))
    max_short = max(1, int(os.getenv("TRACKLET_STITCH_MAX_SHORT_OBSERVATIONS", "2")))
    frame_interval = 1.0 / max(float(processing_fps), 0.1)
    tracks = {}
    original_ids = set()
    for frame in frame_records:
        ts = float(frame.get("timestamp", 0.0))
        for player in frame.get("players", []) or []:
            tid, team = player.get("track_id"), player.get("team")
            if tid is None:
                continue
            key = str(tid)
            original_ids.add(key)
            normalized_team = int(team) if team in (0, 1) else None
            tracks.setdefault(key, {"team": normalized_team, "obs": []})["obs"].append(
                (ts, float(player["x"]), float(player["y"]))
            )
    for value in tracks.values():
        value["obs"].sort(key=lambda row: row[0])
    ids = list(tracks)
    parent = {key: key for key in ids}
    members = {key: {key} for key in ids}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def rows_for(root):
        return sorted((row for member in members[root] for row in tracks[member]["obs"]), key=lambda row: row[0])

    # Index tracklet endpoints by team and short time buckets. A global O(N^2)
    # pairwise search becomes prohibitively expensive over full match halves.
    # Since valid candidates must be within `window` seconds and not overlap,
    # only the current and previous time buckets can contain eligible endpoints.
    window = max(max_gap, 1.25 * frame_interval)
    end_buckets = defaultdict(list)
    start_order = sorted(ids, key=lambda tid: tracks[tid]["obs"][0][0] if tracks[tid]["obs"] else float("inf"))
    for track_id in ids:
        obs = tracks[track_id]["obs"]
        if not obs or tracks[track_id]["team"] not in (0, 1):
            continue
        end_bucket = int(np.floor(obs[-1][0] / window))
        end_buckets[(tracks[track_id]["team"], end_bucket)].append(track_id)

    candidates = []
    for later_id in start_order:
        later = tracks[later_id]
        if not later["obs"] or later["team"] not in (0, 1):
            continue
        start_row = later["obs"][0]
        start_bucket = int(np.floor(start_row[0] / window))
        for bucket_id in (start_bucket, start_bucket - 1):
            for earlier_id in end_buckets.get((later["team"], bucket_id), []):
                if earlier_id == later_id:
                    continue
                earlier = tracks[earlier_id]
                end_row = earlier["obs"][-1]
                # At least one side must be a tiny fragment; overlapping tracks
                # are never candidates, even if their boxes are close.
                if min(len(earlier["obs"]), len(later["obs"])) > max_short:
                    continue
                # Two single-observation fragments provide too little evidence to
                # distinguish one interrupted player from two nearby teammates.
                if max(len(earlier["obs"]), len(later["obs"])) < 2:
                    continue
                gap = start_row[0] - end_row[0]
                if gap <= 0 or gap > window:
                    continue
                distance = float(np.hypot(start_row[1] - end_row[1], start_row[2] - end_row[2]))
                if distance <= max_distance:
                    candidates.append((distance + max(0.0, gap - frame_interval) * 250.0, earlier_id, later_id))

    merged = 0
    for _, a_id, b_id in sorted(candidates):
        ra, rb = find(a_id), find(b_id)
        if ra == rb or tracks[a_id]["team"] not in (0, 1) or tracks[a_id]["team"] != tracks[b_id]["team"]:
            continue
        rows_a, rows_b = rows_for(ra), rows_for(rb)
        # Groups must stay strictly sequential; even a one-frame overlap blocks a merge.
        if rows_a[-1][0] < rows_b[0][0]:
            earlier, later = ra, rb
        elif rows_b[-1][0] < rows_a[0][0]:
            earlier, later = rb, ra
        else:
            continue
        parent[later] = earlier
        members[earlier].update(members.pop(later))
        merged += 1

    mapping = {}
    for key in ids:
        root = find(key)
        representative = min(members[root], key=lambda member: (tracks[member]["obs"][0][0], member))
        mapping[key] = representative
    for frame in frame_records:
        for player in frame.get("players", []) or []:
            old_id = player.get("track_id")
            if old_id is not None:
                new_id = mapping.get(str(old_id), str(old_id))
                try:
                    player["track_id"] = int(new_id)
                except (TypeError, ValueError):
                    player["track_id"] = new_id
    final_ids = {str(player.get("track_id")) for frame in frame_records for player in (frame.get("players", []) or []) if player.get("track_id") is not None}
    return {"enabled": True, "merged_track_ids": int(merged), "original_track_ids": len(original_ids),
            "final_track_ids": len(final_ids), "max_gap_seconds": max_gap, "max_endpoint_distance_units": max_distance,
            "policy": "same-team, no-overlap, short-fragment-only; heuristic, not learned re-identification"}


def initialize_models() -> None:
    """Load bundled ONNX models once per process; no hosted inference API is used."""
    global PLAYER_DETECTION_MODEL, FIELD_DETECTION_MODEL
    if PLAYER_DETECTION_MODEL is not None and FIELD_DETECTION_MODEL is not None:
        return
    device_info = configure_vision_device()
    print(f"Vision device selected: {device_info.get('effective_device')} (requested={device_info.get('requested_device')})")
    for warning in device_info.get("warnings", []):
        print(f"GPU warning: {warning}")
    models_dir = Path(os.getenv("MODELS_DIR", str(Path(__file__).resolve().parents[2] / "models"))).resolve()
    PLAYER_DETECTION_MODEL, FIELD_DETECTION_MODEL = load_local_models(models_dir)
    print(f"Loaded player detector providers: {PLAYER_DETECTION_MODEL.providers}")
    print(f"Loaded pitch model providers: {FIELD_DETECTION_MODEL.providers}")



def _prepare_inference_frame(frame: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Optionally downscale big source frames before inference; return x/y scale factors."""
    max_dim = int(os.getenv("DETECTION_MAX_DIM", "1280"))
    h, w = frame.shape[:2]
    if max_dim <= 0 or max(h, w) <= max_dim:
        return frame, 1.0, 1.0
    scale = max_dim / float(max(h, w))
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, new_w / float(w), new_h / float(h)


def _infer_detections(model, frame: np.ndarray, confidence: float = 0.3) -> sv.Detections:
    """Run one local inference and map returned boxes back to original-frame pixels."""
    infer_frame, sx, sy = _prepare_inference_frame(frame)
    detections = model.detect(infer_frame, confidence=confidence)
    if (sx != 1.0 or sy != 1.0) and len(detections):
        boxes = detections.xyxy.copy()
        boxes[:, [0, 2]] /= sx
        boxes[:, [1, 3]] /= sy
        detections.xyxy = boxes
    return detections


def _infer_field_result(model, frame: np.ndarray, confidence: float = 0.3):
    """Run field-keypoint inference and return point scale factors to source pixels."""
    infer_frame, sx, sy = _prepare_inference_frame(frame)
    result = model.predict_keypoints(infer_frame, confidence=confidence)
    return result, sx, sy

def resolve_goalkeepers_team_id(players: sv.Detections, goalkeepers: sv.Detections) -> np.ndarray:
    """Assign goalkeeper team IDs by nearest classified-team player centroid."""
    if len(goalkeepers) == 0:
        return np.empty(0, dtype=int)
    unknown = np.full(len(goalkeepers), -1, dtype=int)
    if len(players) == 0 or players.class_id is None:
        return unknown
    player_xy = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    goalkeeper_xy = goalkeepers.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    labels = np.asarray(players.class_id).reshape(-1)
    centroids = {}
    for team_id in (0, 1):
        mask = labels == team_id
        if mask.any():
            points = player_xy[mask]
            points = points[np.isfinite(points).all(axis=1)]
            if len(points):
                centroids[team_id] = points.mean(axis=0)
    if 0 not in centroids or 1 not in centroids:
        return unknown
    output = []
    for point in goalkeeper_xy:
        if not np.isfinite(point).all():
            output.append(-1)
        else:
            output.append(0 if np.linalg.norm(point-centroids[0]) <= np.linalg.norm(point-centroids[1]) else 1)
    return np.asarray(output, dtype=int)

def draw_pitch_voronoi_diagram_2(
    config: SoccerPitchConfiguration,
    team_1_xy: np.ndarray,
    team_2_xy: np.ndarray,
    team_1_color: sv.Color = sv.Color.RED,
    team_2_color: sv.Color = sv.Color.WHITE,
    opacity: float = 0.5,
    padding: int = 50,
    scale: float = 0.1,
    pitch: Optional[np.ndarray] = None
) -> np.ndarray:
    """Fast approximate blended Voronoi visualization using a coarse grid.

    The original notebook computed a distance tensor for every pixel and every
    player for each sampled frame. A 4x downsampled distance grid reduces that
    allocation by roughly 16x, then bilinear resizing restores the output size.
    This affects visualization smoothness only, not the raw tracking analytics.
    """
    if pitch is None:
        pitch = draw_pitch(config=config, padding=padding, scale=scale)
    out_h, out_w = pitch.shape[:2]
    grid_step = max(2, int(os.getenv("VORONOI_GRID_STEP", "4")))
    grid_h = (out_h + grid_step - 1) // grid_step
    grid_w = (out_w + grid_step - 1) // grid_step
    row_indices = np.arange(grid_h, dtype=np.float32) * grid_step - padding
    col_indices = np.arange(grid_w, dtype=np.float32) * grid_step - padding
    y_coordinates, x_coordinates = np.meshgrid(row_indices, col_indices, indexing="ij")

    def calculate_min_distance(xy: np.ndarray) -> np.ndarray:
        arr = np.asarray(xy, dtype=np.float32)
        if arr.size == 0:
            return np.full((grid_h, grid_w), np.inf, dtype=np.float32)
        min_dist = np.full((grid_h, grid_w), np.inf, dtype=np.float32)
        # Loop per point so the temporary allocation is one coarse grid, not
        # [players, full-height, full-width]. There are usually only 10-11 players.
        for x, y in arr:
            d2 = (x * scale - x_coordinates) ** 2 + (y * scale - y_coordinates) ** 2
            np.minimum(min_dist, d2, out=min_dist)
        return np.sqrt(min_dist, out=min_dist)

    d1 = calculate_min_distance(team_1_xy)
    d2 = calculate_min_distance(team_2_xy)
    valid = np.isfinite(d1) & np.isfinite(d2)
    if not valid.any():
        return pitch.copy()
    denom = np.clip(d1 + d2, 1e-5, None)
    blend_small = np.tanh((d2 / denom - 0.5) * 10.0) * 0.5 + 0.5
    blend_small[~valid] = 0.5
    blend = cv2.resize(blend_small.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    c1 = np.asarray(team_1_color.as_bgr(), dtype=np.float32)
    c2 = np.asarray(team_2_color.as_bgr(), dtype=np.float32)
    voronoi = np.empty_like(pitch, dtype=np.uint8)
    for c in range(3):
        voronoi[:, :, c] = np.clip(blend * c1[c] + (1.0 - blend) * c2[c], 0, 255).astype(np.uint8)
    return cv2.addWeighted(voronoi, opacity, pitch, 1.0 - opacity, 0)

import hashlib
import time

import numpy as np
import supervision as sv
from tqdm import tqdm
from sports.common.team import TeamClassifier


class FastTeamClassifier(TeamClassifier):
    """SigLIP + UMAP + KMeans with small-batch AMP inference and crop-feature reuse."""

    def __init__(self, *args, progress_callback=None, **kwargs):
        self._fit_progress_callback = progress_callback
        self.last_embedding_seconds = 0.0
        self.total_embedding_seconds = 0.0
        self.last_reducer_fit_seconds = 0.0
        self.last_kmeans_fit_seconds = 0.0
        self.feature_cache_hits = 0
        self.feature_cache_misses = 0
        self._feature_cache = {}
        self._feature_cache_max = max(256, int(__import__("os").getenv("TEAM_EMBEDDING_CACHE_MAX_ITEMS", "1024")))

        requested_batch_size = int(kwargs.get("batch_size", 4))
        try:
            super().__init__(*args, **kwargs)
        except TypeError as exc:
            # Backward compatibility with sports package releases lacking batch_size.
            if "batch_size" not in kwargs or "batch_size" not in str(exc):
                raise
            fallback_kwargs = dict(kwargs)
            fallback_kwargs.pop("batch_size", None)
            super().__init__(*args, **fallback_kwargs)
        self.batch_size = max(1, requested_batch_size)
        reducer_mode = os.getenv("TEAM_REDUCER", "auto").strip().lower()
        platform_mod = __import__("platform")
        is_arm64 = platform_mod.machine().lower() in {"aarch64", "arm64"}
        is_windows = platform_mod.system() == "Windows"
        if reducer_mode == "pca" or (reducer_mode == "auto" and (is_arm64 or is_windows)):
            from sklearn.decomposition import PCA

            # Avoids Numba/llvmlite AArch64 relocation crashes on Jetson and heavy LLVM JIT commit spikes on Windows laptops.
            self.reducer = PCA(n_components=3, random_state=42)
        self.features_model.eval()
        self.features_model.requires_grad_(False)
        self._jersey_color_centroids = None
        self._jersey_color_radii = None
        self._jersey_color_enabled = False
        try:
            self.actual_model_device = str(next(self.features_model.parameters()).device)
        except (StopIteration, AttributeError):
            self.actual_model_device = str(getattr(self, "device", "unknown"))

    @staticmethod
    def _jersey_color_feature(crop):
        """Robust Lab color descriptor from the central upper-body area of a player crop."""
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0 or crop.ndim != 3:
            return None
        h, w = crop.shape[:2]
        if h < 12 or w < 8:
            return None
        # The central torso is less contaminated by grass than the entire detector box.
        y0, y1 = int(h * 0.12), max(int(h * 0.62), int(h * 0.12) + 1)
        x0, x1 = int(w * 0.22), max(int(w * 0.78), int(w * 0.22) + 1)
        torso = crop[y0:y1, x0:x1]
        if torso.size == 0:
            torso = crop
        lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        if len(lab) > 1200:
            lab = lab[np.linspace(0, len(lab) - 1, 1200).astype(int)]
        feature = np.median(lab, axis=0).astype(np.float32)
        return feature if np.isfinite(feature).all() else None

    def _fit_jersey_color_prototypes(self, crops, labels):
        """Enable color-first labels only when the SigLIP training clusters have separated colors."""
        self._jersey_color_centroids = None
        self._jersey_color_radii = None
        self._jersey_color_enabled = False
        features, valid_labels = [], []
        for crop, label in zip(crops, labels):
            feature = self._jersey_color_feature(crop)
            if feature is not None and int(label) in (0, 1):
                features.append(feature)
                valid_labels.append(int(label))
        if not features:
            return
        features = np.asarray(features, dtype=np.float32)
        valid_labels = np.asarray(valid_labels, dtype=int)
        centers, radii = {}, {}
        for team in (0, 1):
            team_features = features[valid_labels == team]
            if len(team_features) < 8:
                return
            center = np.median(team_features, axis=0)
            centers[team] = center
            radii[team] = float(np.percentile(np.linalg.norm(team_features - center, axis=1), 90))
        separation = float(np.linalg.norm(centers[0] - centers[1]))
        overlap_allowance = 0.65 * (radii[0] + radii[1])
        # If kits are similar or within-team color varies too much, use SigLIP for every track.
        if separation < max(18.0, overlap_allowance):
            return
        self._jersey_color_centroids = centers
        self._jersey_color_radii = radii
        self._jersey_color_enabled = True

    def predict_color_first(self, crops):
        """Predict easy jersey-color cases cheaply; return -1 for ambiguous crops needing SigLIP."""
        labels = np.full(len(crops), -1, dtype=int)
        if not self._jersey_color_enabled or self._jersey_color_centroids is None:
            return labels
        c0, c1 = self._jersey_color_centroids[0], self._jersey_color_centroids[1]
        separation = float(np.linalg.norm(c0 - c1))
        for index, crop in enumerate(crops):
            feature = self._jersey_color_feature(crop)
            if feature is None:
                continue
            d0, d1 = float(np.linalg.norm(feature - c0)), float(np.linalg.norm(feature - c1))
            nearest, other = (0, d1) if d0 <= d1 else (1, d0)
            nearest_distance = min(d0, d1)
            margin = abs(d0 - d1)
            radius = (self._jersey_color_radii or {}).get(nearest, 28.0)
            max_distance = max(24.0, min(58.0, radius + 18.0))
            required_margin = max(9.0, separation * 0.18)
            if nearest_distance <= max_distance and margin >= required_margin and nearest_distance < other * 0.82:
                labels[index] = nearest
        return labels

    def set_progress_callback(self, callback=None):
        self._fit_progress_callback = callback

    @staticmethod
    def _crop_key(crop):
        arr = np.ascontiguousarray(crop)
        digest = hashlib.blake2b(digest_size=16)
        digest.update(np.asarray(arr.shape, dtype=np.int32).tobytes())
        digest.update(arr.tobytes())
        return digest.digest()

    def _cache_put(self, key, vector):
        if key in self._feature_cache:
            self._feature_cache[key] = vector
            return
        if len(self._feature_cache) >= self._feature_cache_max:
            self._feature_cache.pop(next(iter(self._feature_cache)))
        self._feature_cache[key] = np.asarray(vector, dtype=np.float32).copy()

    def extract_features(self, crops):
        import os
        import torch

        started = time.perf_counter()
        crops = list(crops)
        if not crops:
            self.last_embedding_seconds = time.perf_counter() - started
            return np.empty((0, int(getattr(self.features_model.config, "hidden_size", 768))), dtype=np.float32)

        hidden_size = int(getattr(self.features_model.config, "hidden_size", 768))
        result = np.empty((len(crops), hidden_size), dtype=np.float32)
        keys = [self._crop_key(crop) for crop in crops]
        missing_indices = []
        for i, key in enumerate(keys):
            cached = self._feature_cache.get(key)
            if cached is None:
                missing_indices.append(i)
            else:
                result[i] = cached
                self.feature_cache_hits += 1

        use_cuda = torch.cuda.is_available() and str(self.actual_model_device).startswith("cuda")
        batch_size = max(1, int(self.batch_size))
        position = 0
        total_missing = len(missing_indices)
        self.features_model.eval()

        while position < total_missing:
            batch_indices = missing_indices[position:position + batch_size]
            pil_batch = [sv.cv2_to_pillow(crops[i]) for i in batch_indices]
            inputs = outputs = embeddings = None
            try:
                inputs = self.processor(images=pil_batch, return_tensors="pt").to(self.actual_model_device)
                with torch.inference_mode():
                    if use_cuda:
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            outputs = self.features_model(**inputs)
                    else:
                        outputs = self.features_model(**inputs)
                    embeddings = outputs.last_hidden_state.float().mean(dim=1)
                    vectors = embeddings.detach().cpu().numpy().astype(np.float32, copy=False)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or not use_cuda:
                    raise
                del inputs, outputs, embeddings
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if batch_size > 1:
                    batch_size = max(1, batch_size // 2)
                    self.batch_size = batch_size
                    print(f"SigLIP CUDA memory pressure; retrying embedding batch_size={batch_size}")
                    continue
                if os.getenv("VISION_DEVICE", "auto").strip().lower() in {"cuda", "cuda:0", "gpu"}:
                    raise RuntimeError(
                        "SigLIP ran out of CUDA memory at batch_size=1 while VISION_DEVICE=cuda. "
                        "Close other GPU workloads or use a GPU with more VRAM; strict GPU mode "
                        "will not move embeddings to CPU."
                    ) from exc
                # Keep the job alive if other models have consumed most of the 2 GB VRAM.
                print("SigLIP still out of CUDA memory at batch_size=1; falling back to CPU for embeddings.")
                self.features_model.to("cpu")
                self.actual_model_device = "cpu"
                self.device = "cpu"
                use_cuda = False
                continue

            for local_i, vector in enumerate(vectors):
                crop_i = batch_indices[local_i]
                result[crop_i] = vector
                self._cache_put(keys[crop_i], vector)
            self.feature_cache_misses += len(batch_indices)
            position += len(batch_indices)

            callback = self._fit_progress_callback
            if callback is not None and total_missing:
                done = position
                percent = 12 + int(10 * done / total_missing)
                callback(percent, "training_teams", f"Extracting SigLIP embeddings ({done}/{total_missing} new crops; {self.feature_cache_hits} reused)")

        self.last_embedding_seconds = time.perf_counter() - started
        self.total_embedding_seconds += self.last_embedding_seconds
        return result

    def fit(self, crops):
        # Matches Roboflow sports TeamClassifier.fit(), but reports reducer/KMeans timing.
        data = self.extract_features(crops)
        if type(self.reducer).__name__ == "PCA":
            self.reducer.n_components = max(1, min(3, len(data), data.shape[1] if data.ndim == 2 else 1))
        start = time.perf_counter()
        projections = self.reducer.fit_transform(data)
        self.last_reducer_fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        self.cluster_model.fit(projections)
        self.last_kmeans_fit_seconds = time.perf_counter() - start
        labels = np.asarray(getattr(self.cluster_model, "labels_", []), dtype=int)
        if len(labels) == len(crops):
            self._fit_jersey_color_prototypes(crops, labels)
        callback = self._fit_progress_callback
        if callback is not None:
            mode = "enabled" if self._jersey_color_enabled else "disabled; SigLIP used for all crops"
            callback(23, "training_teams", f"Team clusters ready; jersey-color fast path {mode}")


def fit_team_classifier(source_video_path: str, progress_callback=None, training_stride: int = 15, sample_fps: float | None = None) -> dict:
    """Fit SigLIP/UMAP/KMeans on a small, evenly distributed crop set and cache detections."""
    import math
    import os
    import time
    import cv2
    import torch

    global team_classifier, TEAM_CLASSIFIER_SOURCE_VIDEO_PATH, TRAINING_DETECTION_CACHE
    initialize_models()
    source_video_path = os.path.abspath(os.path.expanduser(str(source_video_path)))
    if not os.path.isfile(source_video_path):
        raise FileNotFoundError(f"Uploaded video not found: {source_video_path}")

    info = sv.VideoInfo.from_video_path(source_video_path)
    total_frames = int(info.total_frames)
    source_fps = float(info.fps)
    if total_frames <= 0 or source_fps <= 0:
        raise ValueError("The uploaded video has invalid frame count or FPS.")

    target_sample_frames = max(8, int(os.getenv("TEAM_TRAINING_SAMPLE_FRAMES", "16")))
    max_total_crops = max(64, int(os.getenv("TEAM_TRAINING_MAX_CROPS", "120")))
    max_crops_per_frame = max(4, int(os.getenv("TEAM_TRAINING_MAX_CROPS_PER_FRAME", "16")))
    analysis_fps = max(10.0, float(sample_fps if sample_fps is not None else os.getenv("SAMPLE_FPS", "10")))
    analysis_stride = max(1, int(math.floor(source_fps / analysis_fps)))
    nominal_stride = max(int(training_stride), int(math.ceil(total_frames / target_sample_frames)))
    # Align the crop pass with sampled-analysis frame indices so inference results can be reused.
    effective_stride = max(analysis_stride, int(math.ceil(nominal_stride / analysis_stride)) * analysis_stride)
    estimated_samples = max(1, int(math.ceil(total_frames / effective_stride)))
    per_frame_quota = min(max_crops_per_frame, max(1, int(math.ceil(max_total_crops / estimated_samples))))

    device_info = configure_vision_device()
    selected = str(device_info.get("effective_device", "cpu"))
    device = "cuda" if selected.startswith("cuda") and torch.cuda.is_available() else "cpu"
    default_batch_size = "4" if device == "cuda" else "8"
    embedding_batch_size = max(1, int(os.getenv("TEAM_EMBEDDING_BATCH_SIZE", default_batch_size)))

    cache_key = os.path.normcase(os.path.abspath(source_video_path))
    detection_cache = {}
    TRAINING_DETECTION_CACHE = {"source_path": cache_key, "detections_by_frame": {}, "analysis_stride": analysis_stride}

    prepass_started = time.perf_counter()
    detection_seconds = 0.0
    training_candidates = 0
    crop_candidates = []
    scanned = 0
    frames = sv.get_video_frames_generator(source_path=source_video_path, stride=effective_stride)
    for frame in tqdm(frames, total=estimated_samples, desc="Collecting team crops"):
        frame_idx = int(scanned * effective_stride)
        scanned += 1
        t_detect = time.perf_counter()
        inference_floor = float(os.getenv("DETECTION_CONFIDENCE_FLOOR", "0.04"))
        detections = _infer_detections(PLAYER_DETECTION_MODEL, frame, confidence=inference_floor)
        detections = _filter_detection_confidence_by_class(detections, ball_id=0)
        detection_seconds += time.perf_counter() - t_detect
        detection_cache[frame_idx] = detections

        if len(detections) and detections.class_id is not None:
            nms_detections = detections.with_nms(
                threshold=float(os.getenv("PLAYER_NMS_IOU_THRESHOLD", "0.5")),
                class_agnostic=False,
            )
            players = nms_detections[nms_detections.class_id == 2]
            if len(players):
                training_candidates += len(players)
                w, h = int(frame.shape[1]), int(frame.shape[0])
                indices = np.arange(len(players))
                if len(indices) > per_frame_quota:
                    centers = (players.xyxy[:, 0] + players.xyxy[:, 2]) * 0.5
                    ordered = np.argsort(centers)
                    select_positions = np.linspace(0, len(ordered) - 1, num=per_frame_quota).round().astype(int)
                    indices = ordered[select_positions]
                for idx in indices:
                    x1, y1, x2, y2 = players.xyxy[int(idx)]
                    x1 = max(0, min(w - 1, int(x1)))
                    y1 = max(0, min(h - 1, int(y1)))
                    x2 = max(0, min(w, int(x2)))
                    y2 = max(0, min(h, int(y2)))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    crop = frame[y1:y2, x1:x2]
                    if crop.size and crop.shape[0] >= 20 and crop.shape[1] >= 10:
                        crop_candidates.append(crop.copy())

        if progress_callback and (scanned == 1 or scanned % 2 == 0 or scanned >= estimated_samples):
            fraction = min(1.0, scanned / max(estimated_samples, 1))
            progress_callback(5 + int(7 * fraction), "training_teams",
                              f"Collecting team crops ({scanned}/{estimated_samples} frames; {len(crop_candidates)} candidates)")

    prepass_seconds = time.perf_counter() - prepass_started
    TRAINING_DETECTION_CACHE = {"source_path": cache_key, "detections_by_frame": detection_cache,
                                "analysis_stride": analysis_stride, "training_stride": effective_stride}

    if len(crop_candidates) < 20:
        raise RuntimeError(f"Only {len(crop_candidates)} valid player crops found across {scanned} sampled frames; at least 20 are needed.")

    crops_collected = len(crop_candidates)
    if len(crop_candidates) > max_total_crops:
        selected_indices = np.linspace(0, len(crop_candidates) - 1, num=max_total_crops).round().astype(int)
        crops = [crop_candidates[int(i)] for i in selected_indices]
    else:
        crops = crop_candidates

    model_init_started = time.perf_counter()
    team_classifier = FastTeamClassifier(device=device, batch_size=embedding_batch_size, progress_callback=progress_callback)
    classifier_initialization_seconds = time.perf_counter() - model_init_started
    fit_started = time.perf_counter()
    team_classifier.fit(crops)
    classifier_fit_seconds = time.perf_counter() - fit_started
    crops_used = len(crops)
    del crop_candidates, crops
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if progress_callback:
        progress_callback(23, "training_teams", "Team classifier trained; cached embeddings are ready for analysis")

    labels = getattr(getattr(team_classifier, "cluster_model", None), "labels_", None)
    distribution = Counter(np.asarray(labels, dtype=int).tolist()) if labels is not None else Counter()
    try:
        actual_model_device = str(next(team_classifier.features_model.parameters()).device)
    except (StopIteration, AttributeError):
        actual_model_device = str(getattr(team_classifier, "device", "unknown"))

    TEAM_CLASSIFIER_SOURCE_VIDEO_PATH = source_video_path
    return {
        "training_crops_collected": crops_collected,
        "training_crops_used": crops_used,
        "training_crop_cap": max_total_crops,
        "training_sampled_frames": scanned,
        "training_detection_calls": scanned,
        "training_detection_seconds": round(detection_seconds, 3),
        "training_prepass_seconds": round(prepass_seconds, 3),
        "classifier_initialization_seconds": round(classifier_initialization_seconds, 3),
        "classifier_fit_seconds": round(classifier_fit_seconds, 3),
        "classifier_embedding_seconds": round(getattr(team_classifier, "last_embedding_seconds", 0.0), 3),
        "classifier_umap_fit_seconds": round(getattr(team_classifier, "last_reducer_fit_seconds", 0.0), 3),
        "classifier_kmeans_fit_seconds": round(getattr(team_classifier, "last_kmeans_fit_seconds", 0.0), 3),
        "classifier_device_requested": device,
        "classifier_device_actual": actual_model_device,
        "classifier_batch_size": int(team_classifier.batch_size),
        "training_embedding_cache_hits": int(team_classifier.feature_cache_hits),
        "training_embedding_cache_misses": int(team_classifier.feature_cache_misses),
        "training_detection_cache_frames": len(detection_cache),
        "training_detection_cache_aligned_to_analysis": True,
        "probe_prediction_skipped": True,
        "probe_team_distribution": dict(distribution),
        "both_teams_detected_in_probe": len(distribution) >= 2,
        "classifier_source_video": source_video_path,
    }









import cv2
import os
import numpy as np
import supervision as sv

from tqdm import tqdm
from collections import deque

from sports.common.view import ViewTransformer
from sports.annotators.soccer import (
    draw_pitch,
    draw_points_on_pitch,
    draw_pitch_voronoi_diagram,
    draw_paths_on_pitch
)



def _filter_detection_confidence_by_class(
    detections, ball_id: int = 0, player_floor: float | None = None, ball_floor: float | None = None
):
    """Filter detections by class; keep low-score player boxes for ByteTrack recovery when requested."""
    if len(detections) == 0 or detections.class_id is None or detections.confidence is None:
        return detections
    class_ids = np.asarray(detections.class_id).astype(int)
    scores = np.asarray(detections.confidence, dtype=float)
    if player_floor is None:
        player_floor = float(os.getenv("TRACKING_DETECTION_MIN_CONFIDENCE", "0.10"))
    if ball_floor is None:
        ball_floor = float(os.getenv("BALL_DETECTION_MIN_CONFIDENCE", "0.07"))
    # Keep stricter floors for referees/other classes; let player and goalkeeper
    # detections reach ByteTrack's two-stage association even when their scores are low.
    other_floor = float(os.getenv("OTHER_DETECTION_MIN_CONFIDENCE", "0.28"))
    thresholds = np.full(len(class_ids), other_floor, dtype=float)
    thresholds[np.isin(class_ids, [1, 2])] = float(player_floor)  # goalkeeper and player
    thresholds[class_ids == int(ball_id)] = float(ball_floor)
    return detections[np.isfinite(scores) & (scores >= thresholds)]

def _select_mapped_ball_candidate(ball_detections, transformer, timestamp: float, history: list[dict]):
    """Select an observed ball point with confidence plus bounded continuity; never interpolate.

    Lower-confidence detections can continue an established trajectory. A weak point cannot seed
    a trajectory or make an implausible jump after a gap, prioritizing precision over inflated coverage.
    Pitch-coordinate speed gates are heuristic because the homography/physical scale is unverified.
    """
    if len(ball_detections) == 0:
        return None

    mapped_points = transformer.transform_points(
        points=ball_detections.get_anchors_coordinates(sv.Position.CENTER)
    )
    scores = ball_detections.confidence
    min_confidence = float(os.getenv("BALL_DETECTION_MIN_CONFIDENCE", "0.07"))
    bootstrap_confidence = float(os.getenv("BALL_BOOTSTRAP_MIN_CONFIDENCE", "0.15"))
    discontinuity_confidence = float(os.getenv("BALL_DISCONTINUITY_MIN_CONFIDENCE", "0.30"))
    pitch_width = float(os.getenv("PITCH_COORD_WIDTH", "12000"))
    pitch_height = float(os.getenv("PITCH_COORD_HEIGHT", "7000"))
    candidates = []
    for index, point in enumerate(mapped_points):
        if not np.isfinite(point).all():
            continue
        x, y = float(point[0]), float(point[1])
        if not (0 <= x <= pitch_width and 0 <= y <= pitch_height):
            continue
        if scores is None or index >= len(scores):
            continue
        try:
            confidence = float(scores[index])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(confidence) or confidence < min_confidence:
            continue
        candidates.append({"x": x, "y": y, "confidence": confidence})
    if not candidates:
        return None

    max_gap = float(os.getenv("BALL_CONTINUITY_MAX_GAP_SECONDS", "1.0"))
    max_speed = float(os.getenv("BALL_MAX_COORDINATE_SPEED_PER_SECOND", "5000"))
    margin = float(os.getenv("BALL_CONTINUITY_MARGIN_UNITS", "300"))
    max_step_setting = float(os.getenv("BALL_MAX_CONTINUITY_STEP_UNITS", "3500"))
    selected = None

    if history:
        previous = history[-1]
        try:
            previous_time = float(previous["timestamp"])
            previous_xy = np.asarray([float(previous["x"]), float(previous["y"])], dtype=float)
            gap = float(timestamp) - previous_time
        except (TypeError, ValueError, KeyError):
            previous_time, gap = 0.0, -1.0
            previous_xy = np.asarray([np.nan, np.nan], dtype=float)

        if 0 < gap <= max_gap and np.isfinite(previous_xy).all():
            predicted_xy = previous_xy.copy()
            if len(history) >= 2:
                try:
                    older = history[-2]
                    older_time = float(older["timestamp"])
                    older_xy = np.asarray([float(older["x"]), float(older["y"])], dtype=float)
                    dt = previous_time - older_time
                    if 0 < dt <= max_gap and np.isfinite(older_xy).all():
                        velocity = (previous_xy - older_xy) / dt
                        speed = float(np.linalg.norm(velocity))
                        if speed > max_speed:
                            velocity *= max_speed / max(speed, 1e-9)
                        predicted_xy = previous_xy + velocity * gap
                except (TypeError, ValueError, KeyError):
                    pass
            max_step = min(max_step_setting, max(700.0, max_speed * gap + margin))
            nearby = []
            for candidate in candidates:
                xy = np.asarray([candidate["x"], candidate["y"]], dtype=float)
                distance = min(float(np.linalg.norm(xy - predicted_xy)), float(np.linalg.norm(xy - previous_xy)))
                if distance <= max_step:
                    score = 0.70 * distance / max(max_step, 1.0) + 0.30 * (1.0 - candidate["confidence"])
                    nearby.append((score, candidate))
            if nearby:
                selected = min(nearby, key=lambda item: item[0])[1]
            else:
                credible = [c for c in candidates if c["confidence"] >= discontinuity_confidence]
                if credible:
                    selected = max(credible, key=lambda c: c["confidence"])
        else:
            credible = [c for c in candidates if c["confidence"] >= bootstrap_confidence]
            if credible:
                selected = max(credible, key=lambda c: c["confidence"])
    else:
        credible = [c for c in candidates if c["confidence"] >= bootstrap_confidence]
        if credible:
            selected = max(credible, key=lambda c: c["confidence"])

    if selected is None:
        return None
    return {"x": round(selected["x"], 2), "y": round(selected["y"], 2),
            "confidence": round(selected["confidence"], 4)}

def generate_sports_annotation_videos(
    source_video_path,
    render_videos=False,
    output_dir="outputs/videos",
    max_seconds=30,
    progress_callback=None,
    sample_fps=4.0,
    field_detection_interval=6,
    raw_json_path=None,
    video_output_mode="auto",
):
    """
    Analyze a football video and always write structured match JSON.
    Video visualizations are optional and disabled by default.

    Required existing notebook variables:
        PLAYER_DETECTION_MODEL
        FIELD_DETECTION_MODEL
        team_classifier
        resolve_goalkeepers_team_id
        CONFIG
    """

    global LAST_PIPELINE_DIAGNOSTICS
    import time
    import copy
    if render_videos:
        os.makedirs(output_dir, exist_ok=True)
    perf = {"sampled_frames": 0, "detection_calls": 0, "detection_seconds": 0.0,
            "detection_cache_hits": 0,
            "team_predict_calls": 0, "team_predict_crops": 0, "team_predict_seconds": 0.0,
            "team_color_fast_predictions": 0, "team_siglip_fallback_predictions": 0,
            "field_keypoint_calls": 0, "field_keypoint_seconds": 0.0}

    classifier_source = globals().get("TEAM_CLASSIFIER_SOURCE_VIDEO_PATH")
    if classifier_source is None:
        raise RuntimeError(
            "Run the team-classifier training step before processing the clip."
        )
    if os.path.abspath(source_video_path) != os.path.abspath(classifier_source):
        raise ValueError(
            "The team classifier was trained on a different video. "
            "Train it on source_video_path before processing the clip."
        )

    # ---------------------------------------------------------
    # CONSTANTS
    # ---------------------------------------------------------

    BALL_ID = 0
    GOALKEEPER_ID = 1
    PLAYER_ID = 2
    REFEREE_ID = 3

    # ---------------------------------------------------------
    # VIDEO SETUP
    # ---------------------------------------------------------

    video_info = sv.VideoInfo.from_video_path(source_video_path)

    source_fps = float(video_info.fps)
    width = int(video_info.width)
    height = int(video_info.height)
    source_total_frames = int(video_info.total_frames)
    total_frames = source_total_frames

    if max_seconds is not None:
        total_frames = min(total_frames, int(float(max_seconds) * source_fps))

    if source_fps <= 0 or total_frames <= 0:
        raise ValueError("The video has invalid FPS or no frames.")
    if sample_fps <= 0:
        raise ValueError("sample_fps must be greater than zero.")
    if field_detection_interval < 1:
        raise ValueError("field_detection_interval must be at least 1.")

    target_sample_fps = max(10.0, float(sample_fps))
    processing_stride = max(1, int(math.floor(source_fps / target_sample_fps)))
    fps = source_fps / processing_stride  # output FPS preserves clip duration
    sampled_total_frames = (total_frames + processing_stride - 1) // processing_stride
    actual_duration_seconds = total_frames / source_fps
    requested_output_mode = str(video_output_mode or os.getenv("VIDEO_OUTPUT_MODE", "auto")).strip().lower()
    compact_threshold_seconds = max(60.0, float(os.getenv("VIDEO_ALL_OUTPUT_MAX_SECONDS", "300")))
    if render_videos:
        if requested_output_mode not in {"auto", "all", "compact"}:
            raise ValueError("video_output_mode must be one of: auto, all, compact")
        output_mode = ("compact" if actual_duration_seconds > compact_threshold_seconds else "all") if requested_output_mode == "auto" else requested_output_mode
        print(f"Selected output mode: {output_mode} (source duration {actual_duration_seconds:.1f}s)")
    else:
        output_mode = "disabled"
        print("Annotated video rendering disabled; extracting structured JSON only.")

    print(f"Source FPS: {source_fps}")
    print(f"Analysis/output FPS: {fps:.3f}")
    print(f"Source frames: {total_frames}; sampled frames: {sampled_total_frames}")
    print(f"Pitch keypoint inference every {field_detection_interval} sampled frames")

    # ---------------------------------------------------------
    # Video rendering resources are only allocated when explicitly enabled.
    tracking_writer = pitch_overlay_writer = radar_writer = None
    voronoi_writer = blended_voronoi_writer = trajectory_writer = None
    tracking_path = pitch_overlay_path = radar_path = None
    voronoi_path = blended_voronoi_path = trajectory_path = None

    if render_videos:
        # VIDEO WRITERS
        # ---------------------------------------------------------

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        def create_writer(name, w, h):
            path = os.path.join(output_dir, name)

            writer = cv2.VideoWriter(
                path,
                fourcc,
                fps,
                (w, h)
            )

            if not writer.isOpened():
                raise RuntimeError(
                    f"Could not create video writer: {path}"
                )

            return writer, path

        # Original-video-size outputs
        tracking_writer, tracking_path = create_writer(
            "01_tracking.mp4",
            width,
            height
        )

        pitch_overlay_writer, pitch_overlay_path = create_writer(
            "02_pitch_overlay.mp4",
            width,
            height
        )

        # ---------------------------------------------------------
        # PITCH CANVAS
        # ---------------------------------------------------------

        pitch_sample = draw_pitch(CONFIG)

        pitch_h, pitch_w = pitch_sample.shape[:2]

        # Long matches default to compact video rendering: keep the input/tracking view,
        # pitch overlay and ball trajectory, but skip three decorative views. Analytics are
        # calculated from the same tracking/ball data and are not disabled by compact mode.
        if output_mode == "all":
            radar_writer, radar_path = create_writer("03_radar.mp4", pitch_w, pitch_h)
            voronoi_writer, voronoi_path = create_writer("04_voronoi.mp4", pitch_w, pitch_h)
            blended_voronoi_writer, blended_voronoi_path = create_writer("05_blended_voronoi.mp4", pitch_w, pitch_h)
        else:
            radar_writer = radar_path = None
            voronoi_writer = voronoi_path = None
            blended_voronoi_writer = blended_voronoi_path = None

        trajectory_writer, trajectory_path = create_writer("06_ball_trajectory.mp4", pitch_w, pitch_h)

        # ---------------------------------------------------------
        # ANNOTATORS
        # ---------------------------------------------------------

        ellipse_annotator = sv.EllipseAnnotator(
            color=sv.ColorPalette.from_hex([
                "#00BFFF",
                "#FF1493",
                "#FFD700"
            ]),
            thickness=2
        )

        label_annotator = sv.LabelAnnotator(
            color=sv.ColorPalette.from_hex([
                "#00BFFF",
                "#FF1493",
                "#FFD700"
            ]),
            text_color=sv.Color.from_hex("#000000"),
            text_position=sv.Position.BOTTOM_CENTER
        )

        triangle_annotator = sv.TriangleAnnotator(
            color=sv.Color.from_hex("#FFD700"),
            base=20,
            height=17
        )

        edge_annotator = sv.EdgeAnnotator(
            color=sv.Color.from_hex("#00BFFF"),
            thickness=2,
            edges=CONFIG.edges
        )

        vertex_annotator = sv.VertexAnnotator(
            color=sv.Color.from_hex("#FF1493"),
            radius=8
        )

        # ---------------------------------------------------------
    # TRACKER
    # ---------------------------------------------------------

    # Preserve IDs across short occlusions at sampled FPS; values are scaled by ByteTrack to FPS.
    tracker_frame_rate = max(1.0, float(fps))
    tracker_lost_buffer = max(30, int(os.getenv("TRACKER_LOST_BUFFER_30FPS", "120")))
    tracker_kwargs = {
        "frame_rate": tracker_frame_rate,
        "lost_track_buffer": tracker_lost_buffer,
        "track_activation_threshold": float(os.getenv("TRACK_ACTIVATION_THRESHOLD", "0.25")),
        "minimum_matching_threshold": float(os.getenv("TRACK_MINIMUM_MATCHING_THRESHOLD", "0.80")),
        "minimum_consecutive_frames": max(1, int(os.getenv("TRACK_MINIMUM_CONSECUTIVE_FRAMES", "2"))),
    }
    try:
        tracker = sv.ByteTrack(**tracker_kwargs)
    except TypeError:
        # Compatibility with older supervision versions.
        tracker = sv.ByteTrack(frame_rate=tracker_frame_rate, lost_track_buffer=tracker_lost_buffer)
    tracker.reset()

    # Track team labels are cached: once a track is classified, its crop is not
    # re-embedded on every subsequent frame.
    team_by_track = {}
    team_votes_by_track = defaultdict(list)
    max_team_votes_per_track = max(1, int(os.getenv("TEAM_VOTES_PER_TRACK", "1")))
    # Critical throughput fix: SigLIP embedding extraction is expensive. Accumulate
    # crops across frames, then call predict in batches rather than for each new track.
    pending_team_crops = {}
    team_prediction_batch_size = max(4, int(os.getenv("TEAM_PREDICTION_BATCH_SIZE", "24")))
    team_prediction_flush_interval_frames = max(1, int(os.getenv("TEAM_PREDICTION_FLUSH_INTERVAL_FRAMES", "8")))
    last_team_flush_frame = 0
    seen_player_track_ids = set()
    raw_team_prediction_counts = Counter()
    frame_records = []
    ball_trajectory_records = []

    def flush_pending_team_crops(frame_idx: int, force: bool = False) -> None:
        nonlocal last_team_flush_frame
        if not pending_team_crops:
            last_team_flush_frame = frame_idx
            return
        if not force and len(pending_team_crops) < team_prediction_batch_size and \
                frame_idx - last_team_flush_frame < team_prediction_flush_interval_frames:
            return
        track_ids = list(pending_team_crops.keys())
        crops = [pending_team_crops[tid] for tid in track_ids]
        started = time.perf_counter()
        predictions = np.full(len(crops), -1, dtype=int)
        color_predictor = getattr(team_classifier, "predict_color_first", None)
        if callable(color_predictor):
            try:
                predictions = np.asarray(color_predictor(crops), dtype=int).reshape(-1)
            except Exception as exc:
                print(f"Jersey-color fast path unavailable; using SigLIP for this batch: {type(exc).__name__}: {exc}")
                predictions = np.full(len(crops), -1, dtype=int)
        if len(predictions) != len(crops):
            predictions = np.full(len(crops), -1, dtype=int)
        fast_mask = np.isin(predictions, [0, 1])
        perf["team_color_fast_predictions"] += int(fast_mask.sum())
        fallback_indices = np.flatnonzero(~fast_mask).tolist()
        if fallback_indices:
            fallback_crops = [crops[i] for i in fallback_indices]
            fallback_predictions = np.asarray(team_classifier.predict(fallback_crops)).reshape(-1)
            if len(fallback_predictions) != len(fallback_indices):
                raise RuntimeError("Team classifier returned a mismatched prediction count.")
            for local_idx, label in zip(fallback_indices, fallback_predictions):
                predictions[local_idx] = int(label)
            perf["team_predict_calls"] += 1
            perf["team_siglip_fallback_predictions"] += len(fallback_indices)
        perf["team_predict_crops"] += len(fallback_indices)
        perf["team_predict_seconds"] += time.perf_counter() - started
        for tid, label in zip(track_ids, predictions):
            pending_team_crops.pop(tid, None)
            try:
                label = int(label)
            except (TypeError, ValueError):
                continue
            if label not in (0, 1):
                continue
            team_votes_by_track[tid].append(label)
            raw_team_prediction_counts[label] += 1
            if len(team_votes_by_track[tid]) >= max_team_votes_per_track:
                votes = Counter(team_votes_by_track[tid])
                winner, winner_count = votes.most_common(1)[0]
                if winner_count / len(team_votes_by_track[tid]) >= (2 / 3):
                    team_by_track[tid] = int(winner)
        last_team_flush_frame = frame_idx

    # ---------------------------------------------------------
    # LAST VALID HOMOGRAPHY
    # ---------------------------------------------------------

    # ---------------------------------------------------------
    # BALL TRAJECTORY
    # ---------------------------------------------------------

    ball_history = []

    # ---------------------------------------------------------
    # PREVIOUS TRANSFORM
    # ---------------------------------------------------------

    transformer = None
    previous_transformer = None

    # ---------------------------------------------------------
    # PROCESS VIDEO
    # ---------------------------------------------------------

    # The team-classifier pass may have already run detection at some exact source
    # frame indices. Reuse those raw detections instead of running the player detector
    # twice on overlapping frames. We deep-copy on use because later steps mutate slices.
    source_cache_key = os.path.normcase(os.path.abspath(os.path.expanduser(str(source_video_path))))
    cache_bundle = globals().get("TRAINING_DETECTION_CACHE") or {}
    if cache_bundle.get("source_path") == source_cache_key:
        detection_cache = cache_bundle.get("detections_by_frame", {})
    else:
        detection_cache = {}
    print(f"Training detections available for reuse: {len(detection_cache)} frames")

    def _prefetch_frames(generator, maxsize: int = 16):
        """Decode sampled video frames in a background thread to overlap CPU decode with GPU inference."""
        import queue
        import threading

        q: queue.Queue = queue.Queue(maxsize=max(2, int(maxsize)))
        stop_event = threading.Event()
        sentinel = object()

        def _worker():
            try:
                for item in generator:
                    while not stop_event.is_set():
                        try:
                            q.put((True, item), timeout=0.2)
                            break
                        except queue.Full:
                            continue
                    if stop_event.is_set():
                        break
            except Exception as exc:
                q.put((False, exc))
            finally:
                q.put((True, sentinel))

        worker = threading.Thread(target=_worker, name="frame-prefetch", daemon=True)
        worker.start()
        try:
            while True:
                ok, payload = q.get()
                if not ok:
                    raise payload
                if payload is sentinel:
                    break
                yield payload
        finally:
            stop_event.set()
            worker.join(timeout=2.0)

    raw_frame_generator = sv.get_video_frames_generator(
        source_path=source_video_path,
        stride=processing_stride,
    )
    default_prefetch = "2" if __import__("platform").system() == "Windows" else "4"
    prefetch_size = int(os.getenv("VIDEO_PREFETCH_FRAMES", default_prefetch))
    frame_generator = _prefetch_frames(raw_frame_generator, maxsize=prefetch_size) if prefetch_size > 0 else raw_frame_generator

    for sampled_frame_index, frame in enumerate(
        tqdm(
            frame_generator,
            total=sampled_total_frames,
            desc="Processing sampled video frames"
        )
    ):
        # Keep the original frame index and timestamp for analytics, while doing
        # expensive vision work only on sampled frames.
        frame_index = sampled_frame_index * processing_stride
        if frame_index >= total_frames:
            break
        timestamp = frame_index / source_fps
        if progress_callback and (sampled_frame_index % max(1, int(max(fps, 1) * 2)) == 0):
            fraction = min(1.0, sampled_frame_index / max(sampled_total_frames, 1))
            progress_callback(25 + int(23 * fraction), "analyse_frames",
                              f"Analyzing sampled frame {sampled_frame_index + 1}/{sampled_total_frames}")

        # =====================================================
        # 1. PLAYER / BALL / REFEREE DETECTION
        # =====================================================

        cached_detections = detection_cache.get(int(frame_index))
        if cached_detections is not None:
            detections = copy.deepcopy(cached_detections)
            perf["detection_cache_hits"] += 1
        else:
            _t_infer = time.perf_counter()
            inference_floor = float(os.getenv("DETECTION_CONFIDENCE_FLOOR", "0.04"))
            detections = _infer_detections(PLAYER_DETECTION_MODEL, frame, confidence=inference_floor)
            detections = _filter_detection_confidence_by_class(detections, ball_id=BALL_ID)
            perf["detection_calls"] += 1
            perf["detection_seconds"] += time.perf_counter() - _t_infer
        perf["sampled_frames"] += 1

        # -------------------------
        # BALL
        # -------------------------

        ball_detections = detections[
            detections.class_id == BALL_ID
        ]

        if len(ball_detections) > 0:
            ball_detections.xyxy = sv.pad_boxes(
                xyxy=ball_detections.xyxy,
                px=10
            )

        # -------------------------
        # PLAYERS / GK / REFEREE
        # -------------------------

        all_detections = detections[
            detections.class_id != BALL_ID
        ]

        all_detections = all_detections.with_nms(
            threshold=float(os.getenv("PLAYER_NMS_IOU_THRESHOLD", "0.5")),
            class_agnostic=False
        )

        all_detections = tracker.update_with_detections(
            detections=all_detections
        )

        goalkeepers = all_detections[
            all_detections.class_id == GOALKEEPER_ID
        ]

        players = all_detections[
            all_detections.class_id == PLAYER_ID
        ]

        referees = all_detections[
            all_detections.class_id == REFEREE_ID
        ]

        # =====================================================
        # 2. TEAM CLASSIFICATION
        # =====================================================

        tracker_ids = players.tracker_id
        if len(players) > 0:
            h, w = frame.shape[:2]
            for i, (x1, y1, x2, y2) in enumerate(players.xyxy):
                tid = None
                if tracker_ids is not None:
                    try:
                        tid = int(tracker_ids[i])
                    except (TypeError, ValueError, OverflowError):
                        tid = None
                if tid is not None and tid >= 0:
                    seen_player_track_ids.add(tid)
                if (tid is None or tid < 0 or tid in team_by_track or tid in pending_team_crops
                        or len(team_votes_by_track[tid]) >= max_team_votes_per_track):
                    continue
                x1 = max(0, min(w - 1, int(x1)))
                y1 = max(0, min(h - 1, int(y1)))
                x2 = max(0, min(w, int(x2)))
                y2 = max(0, min(h, int(y2)))
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 5:
                    continue
                # Copy so the crop survives after advancing to the next source frame.
                pending_team_crops[tid] = crop.copy()

        is_last_sample = sampled_frame_index + 1 >= sampled_total_frames
        flush_pending_team_crops(sampled_frame_index, force=is_last_sample)

        # Team IDs are cached by track; unclassified players remain explicitly unassigned.
        if len(players) > 0:
            team_labels = np.full(len(players), -1, dtype=int)
            for i in range(len(players)):
                tid = None
                if tracker_ids is not None:
                    try:
                        tid = int(tracker_ids[i])
                    except (TypeError, ValueError, OverflowError):
                        tid = None
                if tid is not None and tid in team_by_track:
                    team_labels[i] = team_by_track[tid]
            players.class_id = team_labels

        # =====================================================
        # 3. GOALKEEPER TEAM ASSIGNMENT
        # =====================================================

        if len(players) > 0 and len(goalkeepers) > 0:

            goalkeepers.class_id = (
                resolve_goalkeepers_team_id(
                    players,
                    goalkeepers
                )
            )

        # Referee class becomes team-independent visualization class
        if len(referees) > 0:
            referees.class_id -= 1

        # =====================================================
        if render_videos:
            # 4. TRACKING VIDEO
            # =====================================================

            tracking_detections = sv.Detections.merge([
                players,
                goalkeepers,
                referees
            ])

            labels = [
                f"#{tracker_id}"
                for tracker_id in tracking_detections.tracker_id
            ]

            tracking_detections.class_id = (
                tracking_detections.class_id.astype(int)
            )

            tracking_frame = frame.copy()

            tracking_frame = ellipse_annotator.annotate(
                scene=tracking_frame,
                detections=tracking_detections
            )

            tracking_frame = label_annotator.annotate(
                scene=tracking_frame,
                detections=tracking_detections,
                labels=labels
            )

            tracking_frame = triangle_annotator.annotate(
                scene=tracking_frame,
                detections=ball_detections
            )

            tracking_writer.write(tracking_frame)

            # =====================================================
        # 5. FIELD KEYPOINT DETECTION
        # =====================================================

        current_transformer = None
        if transformer is None or sampled_frame_index % field_detection_interval == 0:
            _t_field = time.perf_counter()
            field_result, field_scale_x, field_scale_y = _infer_field_result(
                FIELD_DETECTION_MODEL, frame, confidence=0.3
            )
            perf["field_keypoint_calls"] += 1
            perf["field_keypoint_seconds"] += time.perf_counter() - _t_field

            # A missing/weak field prediction is expected in some frames. Keep
            # the last valid transform rather than crashing or using a bad matrix.
            predictions = getattr(field_result, "predictions", None)

            if predictions is not None and len(predictions) > 0:
                prediction = predictions[0]
                pitch_vertices = np.asarray(CONFIG.vertices, dtype=np.float32)
                keypoint_count = len(pitch_vertices)
                all_xy = np.zeros((keypoint_count, 2), dtype=np.float32)
                all_confidence = np.zeros(keypoint_count, dtype=np.float32)

                for kp in (getattr(prediction, "keypoints", None) or []):
                    if kp.class_id < 0 or kp.class_id >= keypoint_count:
                        continue
                    if not np.isfinite([kp.x, kp.y, kp.confidence]).all():
                        continue
                    all_xy[kp.class_id] = [kp.x / field_scale_x, kp.y / field_scale_y]
                    all_confidence[kp.class_id] = kp.confidence

                valid = all_confidence > 0.5
                frame_reference_points = all_xy[valid]
                pitch_reference_points = pitch_vertices[valid]

                if len(frame_reference_points) >= 4:
                    try:
                        H, inlier_mask = cv2.findHomography(
                            frame_reference_points.astype(np.float32),
                            pitch_reference_points.astype(np.float32),
                            cv2.RANSAC,
                            150.0
                        )
                        if (
                            H is not None
                            and inlier_mask is not None
                            and np.isfinite(H).all()
                        ):
                            inliers = inlier_mask.reshape(-1).astype(bool)
                            if int(inliers.sum()) >= 4:
                                projected = cv2.perspectiveTransform(
                                    frame_reference_points.astype(np.float32).reshape(-1, 1, 2),
                                    H
                                ).reshape(-1, 2)
                                errors = np.linalg.norm(
                                    projected - pitch_reference_points,
                                    axis=1
                                )
                                median_error = float(np.median(errors[inliers]))
                                if np.isfinite(median_error) and median_error <= 150.0:
                                    current_transformer = ViewTransformer(
                                        source=frame_reference_points,
                                        target=pitch_reference_points
                                    )
                                    # Use the validated RANSAC matrix, not an
                                    # element-wise average of projective matrices.
                                    current_transformer.m = H
                    except Exception as e:
                        print(f"Homography warning: {e}")

        if current_transformer is not None:
            transformer = current_transformer
            previous_transformer = current_transformer
        elif previous_transformer is not None:
            transformer = previous_transformer
        else:
            # Video placeholders are optional; the JSON record is always kept.
            if render_videos:
                pitch_overlay_writer.write(frame)
                empty_pitch = draw_pitch(CONFIG)
                if radar_writer is not None:
                    radar_writer.write(empty_pitch.copy())
                if voronoi_writer is not None:
                    voronoi_writer.write(empty_pitch.copy())
                if blended_voronoi_writer is not None:
                    blended_voronoi_writer.write(empty_pitch.copy())
                trajectory_writer.write(empty_pitch.copy())
            frame_records.append({
                "frame": int(frame_index), "timestamp": round(timestamp, 3),
                "players": [], "referees": [], "ball": None,
            })
            continue

        # =====================================================
        # 7. PROJECT PLAYERS / BALL / REFEREES TO PITCH
        # =====================================================

        players_with_gk = sv.Detections.merge([
            players,
            goalkeepers
        ])

        player_image_xy = (
            players_with_gk.get_anchors_coordinates(
                sv.Position.BOTTOM_CENTER
            )
        )

        referee_image_xy = (
            referees.get_anchors_coordinates(
                sv.Position.BOTTOM_CENTER
            )
        )

        ball_image_xy = (
            ball_detections.get_anchors_coordinates(
                sv.Position.CENTER
            )
        )

        pitch_players_xy = (
            transformer.transform_points(
                points=player_image_xy
            )
            if len(player_image_xy) > 0
            else np.empty((0, 2))
        )

        pitch_referees_xy = (
            transformer.transform_points(
                points=referee_image_xy
            )
            if len(referee_image_xy) > 0
            else np.empty((0, 2))
        )

        pitch_ball_xy = (
            transformer.transform_points(
                points=ball_image_xy
            )
            if len(ball_image_xy) > 0
            else np.empty((0, 2))
        )

        # Store analytics observations during this pass. The former backend ran
        # extract_match_json afterward and repeated player detection over the
        # entire video a second time.
        pitch_width, pitch_height = 12000.0, 7000.0
        players_json = []
        for i, point in enumerate(pitch_players_xy):
            if i >= len(players_with_gk) or not np.isfinite(point).all():
                continue
            if not (0.0 <= float(point[0]) <= pitch_width and 0.0 <= float(point[1]) <= pitch_height):
                continue
            tid = None
            if players_with_gk.tracker_id is not None:
                try:
                    tid = int(players_with_gk.tracker_id[i])
                    if tid < 0:
                        tid = None
                except (TypeError, ValueError, OverflowError):
                    tid = None
            team_value = None
            if players_with_gk.class_id is not None:
                try:
                    candidate_team = int(players_with_gk.class_id[i])
                    if candidate_team in (0, 1):
                        team_value = candidate_team
                except (TypeError, ValueError, OverflowError):
                    pass
            players_json.append({
                "track_id": tid,
                "team": team_value,
                "x": round(float(point[0]), 2),
                "y": round(float(point[1]), 2),
            })

        referees_json = []
        for i, point in enumerate(pitch_referees_xy):
            if i >= len(referees) or not np.isfinite(point).all():
                continue
            if not (0.0 <= float(point[0]) <= pitch_width and 0.0 <= float(point[1]) <= pitch_height):
                continue
            tid = None
            if referees.tracker_id is not None:
                try:
                    tid = int(referees.tracker_id[i])
                    if tid < 0:
                        tid = None
                except (TypeError, ValueError, OverflowError):
                    tid = None
            referees_json.append({
                "track_id": tid,
                "x": round(float(point[0]), 2),
                "y": round(float(point[1]), 2),
            })

        ball_json = _select_mapped_ball_candidate(
            ball_detections=ball_detections,
            transformer=transformer,
            timestamp=timestamp,
            history=ball_trajectory_records,
        )
        if ball_json is not None:
            ball_trajectory_records.append({
                "frame": int(frame_index),
                "timestamp": round(timestamp, 3),
                "x": ball_json["x"],
                "y": ball_json["y"],
                "confidence": ball_json["confidence"],
            })

        frame_records.append({
            "frame": int(frame_index), "timestamp": round(timestamp, 3),
            "players": players_json, "referees": referees_json, "ball": ball_json,
        })

        # =====================================================
        if render_videos:
            # 8. PITCH OVERLAY ON ORIGINAL VIDEO
            # =====================================================

            pitch_overlay = frame.copy()

            pitch_all_points = np.array(
                CONFIG.vertices
            )

            frame_all_points = (
                transformer.transform_points(
                    points=pitch_all_points
                )
            )

            frame_all_keypoints = sv.KeyPoints(
                xy=frame_all_points[np.newaxis, ...]
            )

            pitch_overlay = edge_annotator.annotate(
                scene=pitch_overlay,
                key_points=frame_all_keypoints
            )

            pitch_overlay = vertex_annotator.annotate(
                scene=pitch_overlay,
                key_points=frame_all_keypoints
            )

            pitch_overlay_writer.write(
                pitch_overlay
            )

            # =====================================================
        # 9. RADAR / TOP-DOWN VIEW
        if radar_writer is not None:
            # =====================================================

            radar = draw_pitch(CONFIG)

            if len(pitch_ball_xy) > 0:

                radar = draw_points_on_pitch(
                    config=CONFIG,
                    xy=pitch_ball_xy,
                    face_color=sv.Color.WHITE,
                    edge_color=sv.Color.BLACK,
                    radius=10,
                    pitch=radar
                )

            # Team 0
            if len(pitch_players_xy) > 0:

                radar = draw_points_on_pitch(
                    config=CONFIG,
                    xy=pitch_players_xy[
                        players_with_gk.class_id == 0
                    ],
                    face_color=sv.Color.from_hex(
                        "00BFFF"
                    ),
                    edge_color=sv.Color.BLACK,
                    radius=16,
                    pitch=radar
                )

                # Team 1
                radar = draw_points_on_pitch(
                    config=CONFIG,
                    xy=pitch_players_xy[
                        players_with_gk.class_id == 1
                    ],
                    face_color=sv.Color.from_hex(
                        "FF1493"
                    ),
                    edge_color=sv.Color.BLACK,
                    radius=16,
                    pitch=radar
                )

            if len(pitch_referees_xy) > 0:

                radar = draw_points_on_pitch(
                    config=CONFIG,
                    xy=pitch_referees_xy,
                    face_color=sv.Color.from_hex(
                        "FFD700"
                    ),
                    edge_color=sv.Color.BLACK,
                    radius=16,
                    pitch=radar
                )

            radar_writer.write(radar)

            # =====================================================
        # 10. VORONOI
        if voronoi_writer is not None:
            # =====================================================

            team_0_xy = (
                pitch_players_xy[
                    players_with_gk.class_id == 0
                ]
                if len(pitch_players_xy) > 0
                else np.empty((0, 2))
            )

            team_1_xy = (
                pitch_players_xy[
                    players_with_gk.class_id == 1
                ]
                if len(pitch_players_xy) > 0
                else np.empty((0, 2))
            )

            if len(team_0_xy) > 0 and len(team_1_xy) > 0:

                voronoi = draw_pitch(
                    CONFIG
                )

                voronoi = draw_pitch_voronoi_diagram(
                    config=CONFIG,
                    team_1_xy=team_0_xy,
                    team_2_xy=team_1_xy,
                    team_1_color=sv.Color.from_hex(
                        "00BFFF"
                    ),
                    team_2_color=sv.Color.from_hex(
                        "FF1493"
                    ),
                    pitch=voronoi
                )

            else:

                voronoi = draw_pitch(CONFIG)

            voronoi_writer.write(voronoi)

            # =====================================================
        # 11. BLENDED VORONOI
        if blended_voronoi_writer is not None:
            # =====================================================

            blended = draw_pitch(
                config=CONFIG,
                background_color=sv.Color.WHITE,
                line_color=sv.Color.BLACK
            )

            if len(team_0_xy) > 0 and len(team_1_xy) > 0:

                blended = draw_pitch_voronoi_diagram_2(
                    config=CONFIG,
                    team_1_xy=team_0_xy,
                    team_2_xy=team_1_xy,
                    team_1_color=sv.Color.from_hex(
                        "00BFFF"
                    ),
                    team_2_color=sv.Color.from_hex(
                        "FF1493"
                    ),
                    pitch=blended
                )

            # Ball
            if len(pitch_ball_xy) > 0:

                blended = draw_points_on_pitch(
                    config=CONFIG,
                    xy=pitch_ball_xy,
                    face_color=sv.Color.WHITE,
                    edge_color=sv.Color.WHITE,
                    radius=8,
                    thickness=1,
                    pitch=blended
                )

            # Players
            if len(team_0_xy) > 0:

                blended = draw_points_on_pitch(
                    config=CONFIG,
                    xy=team_0_xy,
                    face_color=sv.Color.from_hex(
                        "00BFFF"
                    ),
                    edge_color=sv.Color.WHITE,
                    radius=16,
                    thickness=1,
                    pitch=blended
                )

            if len(team_1_xy) > 0:

                blended = draw_points_on_pitch(
                    config=CONFIG,
                    xy=team_1_xy,
                    face_color=sv.Color.from_hex(
                        "FF1493"
                    ),
                    edge_color=sv.Color.WHITE,
                    radius=16,
                    thickness=1,
                    pitch=blended
                )

            blended_voronoi_writer.write(blended)

            # =====================================================
        if render_videos:
            # 12. BALL TRAJECTORY
            # =====================================================

            if len(pitch_ball_xy) > 0:

                ball_history.append(
                    pitch_ball_xy[0]
                )

            trajectory = draw_pitch(CONFIG)

            if len(ball_history) > 1:

                trajectory_array = np.array(
                    ball_history,
                    dtype=np.float32
                )

                trajectory = draw_paths_on_pitch(
                    config=CONFIG,
                    paths=[
                        trajectory_array
                    ],
                    color=sv.Color.WHITE,
                    pitch=trajectory
                )

                # Current ball
                trajectory = draw_points_on_pitch(
                    config=CONFIG,
                    xy=trajectory_array[-1:].copy(),
                    face_color=sv.Color.WHITE,
                    edge_color=sv.Color.BLACK,
                    radius=8,
                    pitch=trajectory
                )

            trajectory_writer.write(
                trajectory
            )

    # Some track identities are classified only after several frames of crop buffering.
    # Flush any final crops and backfill those track labels into JSON without new inference.
    if pending_team_crops:
        flush_pending_team_crops(sampled_total_frames, force=True)
    for frame_record in frame_records:
        for item in frame_record.get("players", []):
            track_id = item.get("track_id")
            if track_id in team_by_track:
                item["team"] = int(team_by_track[track_id])

    stitch_diagnostics = _stitch_obvious_short_track_fragments(frame_records, fps)
    track_quality = _summarize_track_quality(frame_records, fps)
    track_quality["tracklet_stitching"] = stitch_diagnostics

    if isinstance(globals().get("TRAINING_DETECTION_CACHE"), dict):
        globals()["TRAINING_DETECTION_CACHE"]["detections_by_frame"] = {}
    import gc
    gc.collect()

    # =========================================================
    # CLOSE WRITERS
    # =========================================================

    if render_videos:
        tracking_writer.release()
        pitch_overlay_writer.release()
        if radar_writer is not None:
            radar_writer.release()
        if voronoi_writer is not None:
            voronoi_writer.release()
        if blended_voronoi_writer is not None:
            blended_voronoi_writer.release()
        trajectory_writer.release()

    if raw_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(raw_json_path)), exist_ok=True)
        exported_track_teams = {}
        for frame_record in frame_records:
            for item in frame_record.get("players", []) or []:
                tid = item.get("track_id")
                if tid is not None:
                    exported_track_teams.setdefault(str(tid), int(item["team"]) if item.get("team") in (0, 1) else None)
        team_0_count = sum(v == 0 for v in exported_track_teams.values())
        team_1_count = sum(v == 1 for v in exported_track_teams.values())
        unresolved = sum(v is None for v in exported_track_teams.values())
        raw_output = {
            "metadata": {
                "video": os.path.basename(source_video_path),
                "original_fps": source_fps,
                "processed_fps": fps,
                "frame_step": processing_stride,
                "total_frames": total_frames,
                "sampled_frames_expected": sampled_total_frames,
                "frames_processed": len(frame_records),
                "pitch_coordinate_system": {"width": 12000, "height": 7000},
            },
            "frames": frame_records,
            "ball_trajectory": ball_trajectory_records,
            "diagnostics": {
                "track_quality": track_quality,
                "assigned_tracks_total": len(exported_track_teams),
                "original_tracker_track_ids": int(stitch_diagnostics.get("original_track_ids", len(seen_player_track_ids))),
                "conservatively_merged_track_ids": int(stitch_diagnostics.get("merged_track_ids", 0)),
                "team_0_tracks": team_0_count,
                "team_1_tracks": team_1_count,
                "unresolved_player_tracks": unresolved,
                "team_classifier_predictions_by_track": {
                    "0": int(raw_team_prediction_counts.get(0, 0)),
                    "1": int(raw_team_prediction_counts.get(1, 0)),
                },
                "ball_detections_saved": len(ball_trajectory_records),
                "device": configure_vision_device(),
                "performance_profile": {
                    **{k: round(v, 3) if isinstance(v, float) else v for k, v in perf.items()},
                    "mean_detection_seconds_per_call": round(perf["detection_seconds"] / max(perf["detection_calls"], 1), 4),
        "training_detection_cache_hits": int(perf["detection_cache_hits"]),
        "sampled_frames_expected": int(sampled_total_frames),
                    "mean_team_predict_seconds_per_call": round(perf["team_predict_seconds"] / max(perf["team_predict_calls"], 1), 4),
                    "mean_field_keypoint_seconds_per_call": round(perf["field_keypoint_seconds"] / max(perf["field_keypoint_calls"], 1), 4),
                    "team_votes_per_track": max(1, int(os.getenv("TEAM_VOTES_PER_TRACK", "1"))),
                    "team_prediction_batch_size": team_prediction_batch_size,
                    "team_prediction_flush_interval_frames": team_prediction_flush_interval_frames,
                },
                "processing_optimizations": {
                    "sampled_processing": True,
                    "actual_sample_fps": round(fps, 3),
                    "detection_max_dim": int(os.getenv("DETECTION_MAX_DIM", "1024")),
                    "training_detection_cache_hits": int(perf["detection_cache_hits"]),
                    "team_classification_cached_per_track": True,
                    "team_votes_per_track": max(1, int(os.getenv("TEAM_VOTES_PER_TRACK", "1"))),
                    "team_training_crop_cap": max(64, int(os.getenv("TEAM_TRAINING_MAX_CROPS", "120"))),
                    "team_prediction_batched_across_frames": True,
                    "team_prediction_batch_size": team_prediction_batch_size,
                    "team_prediction_flush_interval_frames": team_prediction_flush_interval_frames,
                    "coarse_grid_blended_voronoi": True,
                    "pitch_keypoints_refreshed_every_sampled_frames": field_detection_interval,
                    "single_detection_pass_for_json_and_optional_videos": True,
                    "annotated_video_rendering_enabled": bool(render_videos),
                    "video_output_mode": output_mode,
                    "video_all_output_threshold_seconds": compact_threshold_seconds,
                },
            },
        }
        with open(raw_json_path, "w", encoding="utf-8") as raw_file:
            json.dump(raw_output, raw_file, indent=2, allow_nan=False)
        print(f"\nRaw match JSON saved to: {raw_json_path}")

    LAST_PIPELINE_DIAGNOSTICS = {
        "track_quality": track_quality,
        **{k: round(v, 3) if isinstance(v, float) else v for k, v in perf.items()},
        "video_output_mode": output_mode,
        "annotated_video_rendering_enabled": bool(render_videos),
        "video_all_output_threshold_seconds": compact_threshold_seconds,
        "mean_detection_seconds_per_call": round(perf["detection_seconds"] / max(perf["detection_calls"], 1), 4),
        "mean_team_predict_seconds_per_call": round(perf["team_predict_seconds"] / max(perf["team_predict_calls"], 1), 4),
        "mean_field_keypoint_seconds_per_call": round(perf["field_keypoint_seconds"] / max(perf["field_keypoint_calls"], 1), 4),
        "team_feature_cache_hits": int(getattr(team_classifier, "feature_cache_hits", 0)),
        "team_feature_cache_misses": int(getattr(team_classifier, "feature_cache_misses", 0)),
        "team_embedding_device": str(getattr(team_classifier, "actual_model_device", "unknown")),
        "team_embedding_batch_size": int(getattr(team_classifier, "batch_size", 0)),
        "team_color_fast_path_enabled": bool(getattr(team_classifier, "_jersey_color_enabled", False)),
        "team_color_fast_predictions": int(perf.get("team_color_fast_predictions", 0)),
        "team_siglip_fallback_predictions": int(perf.get("team_siglip_fallback_predictions", 0)),
    }
    print("\nPerformance profile:")
    print(json.dumps(LAST_PIPELINE_DIAGNOSTICS, indent=2))
    print("\nDone!")
    if render_videos:
        print("\nGenerated videos:")
        for generated_path in (tracking_path, pitch_overlay_path, radar_path, voronoi_path, blended_voronoi_path, trajectory_path):
            if generated_path:
                print(generated_path)
    else:
        print("\nVideo rendering skipped; structured JSON extraction completed.")

    if not render_videos:
        return {}

    return {key: value for key, value in {
        "tracking": tracking_path,
        "pitch_overlay": pitch_overlay_path,
        "radar": radar_path,
        "voronoi": voronoi_path,
        "blended_voronoi": blended_voronoi_path,
        "ball_trajectory": trajectory_path,
    }.items() if value}






def extract_match_json(
    source_video_path,
    output_path="/content/match_data.json",
    sample_fps=5,
    field_detection_interval=5,
    max_seconds=30,
    progress_callback=None,
):
    """Extract tracked entities and pitch coordinates from one football clip.

    The team classifier must first be fitted on this same source video by the
    final-match classifier-training cell. Tracking runs on every source frame;
    JSON records are saved at approximately `sample_fps`.
    """
    import os
    import json
    import cv2
    import numpy as np
    import supervision as sv
    from collections import Counter, defaultdict, deque
    from tqdm import tqdm
    from sports.common.view import ViewTransformer

    # ------------------------- Validate prerequisites -------------------------
    if sample_fps <= 0:
        raise ValueError("sample_fps must be greater than zero.")
    if field_detection_interval < 1:
        raise ValueError("field_detection_interval must be at least 1.")

    required_globals = (
        "PLAYER_DETECTION_MODEL",
        "FIELD_DETECTION_MODEL",
        "team_classifier",
        "CONFIG",
    )
    missing = [name for name in required_globals if name not in globals()]
    if missing:
        raise RuntimeError(
            "Missing notebook prerequisites: " + ", ".join(missing)
            + ". Run the model/configuration and final team-classifier cells first."
        )

    trained_on = globals().get("TEAM_CLASSIFIER_SOURCE_VIDEO_PATH")
    if trained_on is None:
        raise RuntimeError(
            "The team-classifier training source is unknown. Run the final-match "
            "team-classifier training cell before extracting JSON."
        )
    source_abs = os.path.abspath(os.path.expanduser(str(source_video_path)))
    trained_abs = os.path.abspath(os.path.expanduser(str(trained_on)))
    if source_abs != trained_abs:
        raise ValueError(
            f"The team classifier was trained on {trained_abs}, but extraction "
            f"was requested for {source_abs}. Train it on the same clip first."
        )
    if not os.path.isfile(source_abs):
        raise FileNotFoundError(f"Video not found: {source_abs}")

    BALL_ID, GOALKEEPER_ID, PLAYER_ID, REFEREE_ID = 0, 1, 2, 3
    PITCH_WIDTH, PITCH_HEIGHT = 12000.0, 7000.0
    KEYPOINT_CONFIDENCE = 0.5
    RANSAC_THRESHOLD_PITCH_UNITS = 150.0
    TEAM_VOTES_REQUIRED = 5
    TEAM_VOTE_AGREEMENT = 0.8

    video_info = sv.VideoInfo.from_video_path(source_abs)
    original_fps = float(video_info.fps)
    total_frames = int(video_info.total_frames)
    if max_seconds is not None:
        total_frames = min(total_frames, max(1, int(float(max_seconds) * original_fps)))
    if original_fps <= 0 or total_frames <= 0:
        raise ValueError("The video has invalid FPS or no frames.")

    frame_step = max(1, int(math.floor(original_fps / max(10.0, float(sample_fps)))))
    actual_sample_fps = original_fps / frame_step
    expected_sampled_frames = len(range(0, total_frames, frame_step))

    print("Video:", os.path.basename(source_abs))
    print("Original FPS:", original_fps)
    print("Tracking every source frame")
    print("Saving JSON every:", frame_step, "frames")
    print("Actual JSON sampling FPS:", round(actual_sample_fps, 3))
    tracker_lost_buffer = max(
        30,
        int(os.getenv("TRACKER_LOST_BUFFER_30FPS", "90")),
    )

    tracker = sv.ByteTrack(
        track_activation_threshold=0.25,
        lost_track_buffer=tracker_lost_buffer,
        minimum_matching_threshold=0.8,
        frame_rate=actual_sample_fps,
        minimum_consecutive_frames=2,
    )
    tracker.reset()

    # Track-level vote history persists for the entire video.
    track_team = {}  # track_id -> locked team ID 0/1
    track_team_votes = defaultdict(lambda: deque(maxlen=9))
    raw_team_prediction_counts = Counter()
    seen_player_track_ids = set()
    frames_data = []
    ball_history = []
    transformer = None
    pitch_vertices = np.asarray(CONFIG.vertices, dtype=np.float32)
    # Store each track's last valid pitch position
    last_track_pitch_positions = {}

    # Pitch coordinates use 100 units per metre
    PITCH_UNITS_PER_METER = PITCH_WIDTH / 120.0

    # Conservative sanity check for sudden coordinate jumps
    MAX_MEDIAN_PLAYER_SPEED_MPS = 14.0
    MIN_TRACKS_FOR_SPEED_CHECK = 5
    keypoint_count = len(pitch_vertices)

    def get_safe_crop(frame, bbox, min_height=5, min_width=5):
        """Return a clipped image crop, or None for invalid/small boxes."""
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, int(np.floor(x1))))
        y1 = max(0, min(h - 1, int(np.floor(y1))))
        x2 = max(0, min(w, int(np.ceil(x2))))
        y2 = max(0, min(h, int(np.ceil(y2))))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0 or crop.ndim != 3:
            return None
        if crop.shape[0] < min_height or crop.shape[1] < min_width:
            return None
        return crop

    def valid_pitch_point(point):
        try:
            values = np.asarray(point, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return False
        if values.size < 2 or not np.isfinite(values[:2]).all():
            return False
        x, y = values[:2]
        return 0.0 <= x <= PITCH_WIDTH and 0.0 <= y <= PITCH_HEIGHT

    def safe_track_id(track_id):
        if track_id is None:
            return None
        try:
            value = int(track_id)
        except (TypeError, ValueError, OverflowError):
            return None
        return value if value >= 0 else None

    def median_track_speed_mps(points, detections, current_timestamp):
        """Calculate median speed for tracks observed in consecutive samples."""
        if detections.tracker_id is None:
            return None

        speeds = []

        for track_id, point in zip(detections.tracker_id, points):
            track_id = safe_track_id(track_id)

            if track_id is None or not valid_pitch_point(point):
                continue

            previous = last_track_pitch_positions.get(track_id)

            if previous is None:
                continue

            previous_timestamp, previous_x, previous_y = previous
            dt = current_timestamp - previous_timestamp

            # Ignore stale positions and invalid time differences
            if not 0 < dt <= 2.0:
                continue

            distance = np.linalg.norm(
                np.asarray(point[:2], dtype=float)
                - np.array([previous_x, previous_y])
            )

            speed_mps = distance / dt / PITCH_UNITS_PER_METER

            if np.isfinite(speed_mps):
                speeds.append(float(speed_mps))

        if len(speeds) < MIN_TRACKS_FOR_SPEED_CHECK:
            return None

        return float(np.median(speeds))

    def assign_goalkeeper_teams(player_detections, goalkeeper_detections):
        """Infer a GK's team from centroids of already-classified players."""
        if len(player_detections) == 0 or len(goalkeeper_detections) == 0:
            return
        if player_detections.tracker_id is None or goalkeeper_detections.tracker_id is None:
            return

        player_xy = player_detections.get_anchors_coordinates(
            sv.Position.BOTTOM_CENTER
        )
        points_by_team = {0: [], 1: []}
        for track_id, point in zip(player_detections.tracker_id, player_xy):
            tid = safe_track_id(track_id)
            if tid is None:
                continue
            team_id = track_team.get(tid)
            if team_id in (0, 1) and np.isfinite(point).all():
                points_by_team[team_id].append(point.astype(float))

        # Require evidence from both teams; otherwise avoid a guess.
        if not points_by_team[0] or not points_by_team[1]:
            return
        centroids = {
            team_id: np.mean(points, axis=0)
            for team_id, points in points_by_team.items()
        }
        goalkeeper_xy = goalkeeper_detections.get_anchors_coordinates(
            sv.Position.BOTTOM_CENTER
        )
        for track_id, point in zip(goalkeeper_detections.tracker_id, goalkeeper_xy):
            tid = safe_track_id(track_id)
            if tid is None or tid in track_team or not np.isfinite(point).all():
                continue
            d0 = np.linalg.norm(point - centroids[0])
            d1 = np.linalg.norm(point - centroids[1])
            track_team[tid] = 0 if d0 <= d1 else 1

    sampled_total_frames = expected_sampled_frames
    frame_generator = sv.get_video_frames_generator(source_path=source_abs, stride=frame_step)

    for sampled_frame_index, frame in enumerate(
        tqdm(frame_generator, total=sampled_total_frames, desc="Extracting sampled match JSON")
    ):
        frame_index = sampled_frame_index * frame_step
        if frame_index >= total_frames:
            break
        if progress_callback and sampled_frame_index % max(1, int(actual_sample_fps * 2)) == 0:
            fraction = min(1.0, sampled_frame_index / max(sampled_total_frames, 1))
            progress_callback(50 + int(29 * fraction), "extracting_json",
                              f"Extracting match data ({sampled_frame_index + 1}/{sampled_total_frames} sampled frames)")
        timestamp = frame_index / original_fps

        # 1. Detect entities on sampled frames only; tracker cadence is the sampled FPS.
        detections = _infer_detections(PLAYER_DETECTION_MODEL, frame, confidence=0.3)
        if detections.class_id is None:
            continue

        ball_detections = detections[detections.class_id == BALL_ID]
        non_ball = detections[detections.class_id != BALL_ID]
        if len(non_ball) > 0:
            non_ball = non_ball.with_nms(threshold=0.5, class_agnostic=True)

        # 2. Update ByteTrack on every frame (including empty frames), so missed
        # detections age tracks correctly and IDs remain as stable as possible.
        all_detections = tracker.update_with_detections(non_ball)
        goalkeepers = all_detections[all_detections.class_id == GOALKEEPER_ID]
        players = all_detections[all_detections.class_id == PLAYER_ID]
        referees = all_detections[all_detections.class_id == REFEREE_ID]

        if players.tracker_id is not None:
            for tid in players.tracker_id:
                safe_id = safe_track_id(tid)
                if safe_id is not None:
                    seen_player_track_ids.add(safe_id)

        # Every yielded frame is an analysis sample, so no redundant full-rate
        # inference or separate per-original-frame tracker update is necessary.

        # 3. Predict teams only for previously unseen tracks. Cache labels to avoid
        # re-running the heavy embedding model on the same player in each sample.
        if len(players) > 0 and players.tracker_id is not None:
            crop_track_ids, player_crops = [], []
            for bbox, track_id in zip(players.xyxy, players.tracker_id):
                tid = safe_track_id(track_id)
                if tid is None:
                    continue
                crop = get_safe_crop(frame, bbox, min_height=5, min_width=5)
                if crop is None:
                    continue
                crop_track_ids.append(tid)
                player_crops.append(crop)

            if player_crops:
                predictions = np.asarray(team_classifier.predict(player_crops)).reshape(-1)
                if len(predictions) != len(crop_track_ids):
                    raise RuntimeError(
                        "team_classifier.predict returned a different number of labels "
                        "than player crops."
                    )
                for tid, prediction in zip(crop_track_ids, predictions):
                    try:
                        team_id = int(prediction)
                    except (TypeError, ValueError, OverflowError):
                        continue
                    if team_id not in (0, 1):
                        continue
                    raw_team_prediction_counts[team_id] += 1
                    if tid in track_team:
                        continue
                    track_team_votes[tid].append(team_id)
                    vote_counts = Counter(track_team_votes[tid])
                    votes_total = sum(vote_counts.values())
                    winner, winner_count = vote_counts.most_common(1)[0]
                    if (
                        votes_total >= TEAM_VOTES_REQUIRED
                        and winner_count / votes_total >= TEAM_VOTE_AGREEMENT
                    ):
                        track_team[tid] = int(winner)

        # 4. Assign goalkeeper teams using only known player teams.
        assign_goalkeeper_teams(players, goalkeepers)

        # 5. Refresh homography periodically. RANSAC threshold is expressed in
        # destination pitch-coordinate units (12,000 x 7,000 coordinate system).
        previous_transformer = transformer
        candidate_transformer = None
        if transformer is None or len(frames_data) % field_detection_interval == 0:
            try:
                field_result = FIELD_DETECTION_MODEL.predict_keypoints(frame, confidence=0.3)
                predictions = getattr(field_result, "predictions", None)
                if predictions is not None and len(predictions) > 0:
                    prediction = predictions[0]
                    all_xy = np.zeros((keypoint_count, 2), dtype=np.float32)
                    all_confidence = np.zeros(keypoint_count, dtype=np.float32)
                    for kp in (getattr(prediction, "keypoints", None) or []):
                        kp_id = int(kp.class_id)
                        if kp_id < 0 or kp_id >= keypoint_count:
                            continue
                        if not np.isfinite([kp.x, kp.y, kp.confidence]).all():
                            continue
                        all_xy[kp_id] = [kp.x, kp.y]
                        all_confidence[kp_id] = float(kp.confidence)

                    valid = all_confidence > KEYPOINT_CONFIDENCE
                    frame_reference_points = all_xy[valid]
                    pitch_reference_points = pitch_vertices[valid]
                    if len(frame_reference_points) >= 6:
                        H, inlier_mask = cv2.findHomography(
                            frame_reference_points.astype(np.float32),
                            pitch_reference_points.astype(np.float32),
                            cv2.RANSAC,
                            RANSAC_THRESHOLD_PITCH_UNITS,
                        )
                        if (
                            H is not None
                            and inlier_mask is not None
                            and np.isfinite(H).all()
                        ):
                            inliers = inlier_mask.reshape(-1).astype(bool)
                            if int(inliers.sum()) >= 6:
                                projected = cv2.perspectiveTransform(
                                    frame_reference_points.astype(np.float32).reshape(-1, 1, 2),
                                    H,
                                ).reshape(-1, 2)
                                errors = np.linalg.norm(
                                    projected - pitch_reference_points,
                                    axis=1,
                                )
                                median_error = float(np.median(errors[inliers]))
                                if np.isfinite(median_error) and median_error <= RANSAC_THRESHOLD_PITCH_UNITS:
                                    new_transformer = ViewTransformer(
                                        source=frame_reference_points,
                                        target=pitch_reference_points,
                                    )
                                    # Preserve the validated RANSAC homography.
                                    new_transformer.m = H
                                    candidate_transformer = new_transformer
            except Exception as e:
                print(f"Homography warning at frame {frame_index}: {e}")

        if candidate_transformer is not None:
            transformer = candidate_transformer

        # Do not write coordinate records before a valid pitch transform exists.
        if transformer is None:
            continue

        # 6. Player + goalkeeper pitch coordinates.
        players_with_gk = sv.Detections.merge([players, goalkeepers])
        player_image_xy = players_with_gk.get_anchors_coordinates(
            sv.Position.BOTTOM_CENTER
        )
        pitch_players_xy = (
            transformer.transform_points(points=player_image_xy)
            if len(player_image_xy) > 0
            else np.empty((0, 2), dtype=np.float32)
        )

        # 7. Referee pitch coordinates.
        referee_image_xy = referees.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        pitch_referees_xy = (
            transformer.transform_points(points=referee_image_xy)
            if len(referee_image_xy) > 0
            else np.empty((0, 2), dtype=np.float32)
        )

        # Reject a new homography when it creates an implausible
        # simultaneous movement across multiple tracked players.
        if candidate_transformer is not None and previous_transformer is not None:

            candidate_speed = median_track_speed_mps(
                pitch_players_xy,
                players_with_gk,
                timestamp,
            )

            if (
                candidate_speed is not None
                and candidate_speed > MAX_MEDIAN_PLAYER_SPEED_MPS
            ):
                previous_pitch_players_xy = previous_transformer.transform_points(
                    points=player_image_xy
                )

                previous_speed = median_track_speed_mps(
                    previous_pitch_players_xy,
                    players_with_gk,
                    timestamp,
                )

                # Keep the previous transform if it produces more
                # plausible movement for the same tracked players.
                if previous_speed is None or previous_speed < candidate_speed:
                    print(
                        f"Rejected unstable homography at frame {frame_index}: "
                        f"candidate median speed={candidate_speed:.2f} m/s"
                    )

                    transformer = previous_transformer
                    pitch_players_xy = previous_pitch_players_xy

                    pitch_referees_xy = (
                        previous_transformer.transform_points(
                            points=referee_image_xy
                        )
                        if len(referee_image_xy) > 0
                        else np.empty((0, 2), dtype=np.float32)
                    )

        # 8. Ball coordinate (center anchor is more appropriate than bottom-center).
        ball_json = None
        if len(ball_detections) > 0:
            if ball_detections.confidence is not None:
                confidence_values = np.asarray(ball_detections.confidence, dtype=float)
                confidence_values = np.where(np.isfinite(confidence_values), confidence_values, -np.inf)
                best_idx = int(np.argmax(confidence_values))
            else:
                best_idx = 0
            best_ball = ball_detections[best_idx:best_idx + 1]
            ball_image_xy = best_ball.get_anchors_coordinates(sv.Position.CENTER)
            pitch_ball_xy = transformer.transform_points(points=ball_image_xy)
            if len(pitch_ball_xy) > 0 and valid_pitch_point(pitch_ball_xy[0]):
                ball_x, ball_y = map(float, pitch_ball_xy[0][:2])
                confidence = None
                if best_ball.confidence is not None:
                    candidate_confidence = float(best_ball.confidence[0])
                    if np.isfinite(candidate_confidence):
                        confidence = round(candidate_confidence, 4)
                ball_json = {
                    "x": round(ball_x, 2),
                    "y": round(ball_y, 2),
                    "confidence": confidence,
                }
                ball_history.append({
                    "frame": int(frame_index),
                    "timestamp": round(timestamp, 3),
                    "x": round(ball_x, 2),
                    "y": round(ball_y, 2),
                    "confidence": confidence,
                })

        # 9. Build player records exactly once per tracked entity.
        players_json = []
        for i, point in enumerate(pitch_players_xy):
            if i >= len(players_with_gk) or not valid_pitch_point(point):
                continue
            tracker_id = None
            if players_with_gk.tracker_id is not None:
                tracker_id = safe_track_id(players_with_gk.tracker_id[i])
            team_id = track_team.get(tracker_id) if tracker_id is not None else None
            players_json.append({
                "track_id": tracker_id,
                "team": int(team_id) if team_id in (0, 1) else None,
                "x": round(float(point[0]), 2),
                "y": round(float(point[1]), 2),
            })

        # 10. Referee records.
        referees_json = []
        for i, point in enumerate(pitch_referees_xy):
            if i >= len(referees) or not valid_pitch_point(point):
                continue
            track_id = None
            if referees.tracker_id is not None:
                track_id = safe_track_id(referees.tracker_id[i])
            referees_json.append({
                "track_id": track_id,
                "x": round(float(point[0]), 2),
                "y": round(float(point[1]), 2),
            })

        # Update position history only after the selected transform
        # has been applied and coordinates have passed validation.
        for player in players_json:
            track_id = player["track_id"]

            if track_id is not None:
                last_track_pitch_positions[track_id] = (
                    timestamp,
                    player["x"],
                    player["y"],
                )

        frames_data.append({
            "frame": int(frame_index),
            "timestamp": round(timestamp, 3),
            "players": players_json,
            "referees": referees_json,
            "ball": ball_json,
        })

    # ------------------------- Diagnostics / JSON -------------------------
    team_0_count = sum(team == 0 for team in track_team.values())
    team_1_count = sum(team == 1 for team in track_team.values())
    unresolved_player_tracks = sum(
        1 for track_id in seen_player_track_ids if track_id not in track_team
    )

    output = {
        "metadata": {
            "video": os.path.basename(source_abs),
            "original_fps": original_fps,
            "processed_fps": actual_sample_fps,
            "frame_step": frame_step,
            "total_frames": total_frames,
            "sampled_frames_expected": expected_sampled_frames,
            "frames_processed": len(frames_data),
            "pitch_coordinate_system": {
                "width": int(PITCH_WIDTH),
                "height": int(PITCH_HEIGHT),
            },
        },
        "frames": frames_data,
        "ball_trajectory": ball_history,
        "diagnostics": {
            "assigned_tracks_total": len(track_team),
            "team_0_tracks": team_0_count,
            "team_1_tracks": team_1_count,
            "unresolved_player_tracks": unresolved_player_tracks,
            "raw_team_prediction_observations": {
                "0": int(raw_team_prediction_counts.get(0, 0)),
                "1": int(raw_team_prediction_counts.get(1, 0)),
            },
            "ball_detections_saved": len(ball_history),
        },
    }

    output_directory = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_directory, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)

    print("\nExtraction complete")
    print(f"Sampled frames expected/saved: {expected_sampled_frames}/{len(frames_data)}")
    print(f"Team predictions by crop: {dict(raw_team_prediction_counts)}")
    print(f"Unique tracks assigned: {len(track_team)} (team 0: {team_0_count}, team 1: {team_1_count})")
    print(f"Unresolved player tracks: {unresolved_player_tracks}")
    print(f"Ball positions saved: {len(ball_history)}")
    print("JSON saved to:", output_path)

    if raw_team_prediction_counts and len([k for k, v in raw_team_prediction_counts.items() if v > 0]) < 2:
        print(
            "WARNING: Raw team predictions contain only one label. Team-based analytics "
            "should not be trusted until the crop classifier is inspected."
        )
    if len(frames_data) < expected_sampled_frames * 0.8:
        print(
            "WARNING: Many sampled frames were skipped, usually because a valid "
            "pitch homography was unavailable. Inspect pitch keypoint detection."
        )

    return output

