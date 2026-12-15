"""YOLO person tracking, target dancer cropping, and MediaPipe 3D pose extraction."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from enum import Enum
import math
import os
from pathlib import Path
import threading
from typing import Any, Callable, Sequence

from core import NUM_POSE_LANDMARKS, discover_class_folders, normalize_class_key

CSV_COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "timestamp_ms",
    "dance_label",
    "detected",
    "landmark_id",
    "landmark_name",
    "x",
    "y",
    "z",
    "world_x",
    "world_y",
    "world_z",
    "visibility",
)

POSE_LANDMARK_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

SUPPORTED_VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".m4v",
)

DEFAULT_POSE_MODEL_PATH: Path = Path("models/pose_landmarker_heavy.task")
DEFAULT_EXTRACTED_CSV_DIR: Path = Path("data/extracted_csv")

_LM_LEFT_SHOULDER = 11
_LM_RIGHT_SHOULDER = 12
_LM_LEFT_HIP = 23
_LM_RIGHT_HIP = 24

_TRACKED_BOX_CACHE_LOCK = threading.Lock()
_TRACKED_BOX_CACHE: dict[Path, tuple[int | None, list[tuple[float, float, float, float] | None]]] = {}
_TRACKED_BOX_CACHE_MAX_ENTRIES = 8


def get_tracked_boxes_for_video(
    video_path: Path | str,
) -> tuple[int | None, list[tuple[float, float, float, float] | None]] | None:
    """Return cached `(selected_track_id, per_frame_norm_xyxy_boxes)` from the latest extraction."""
    try:
        key = Path(video_path).resolve()
    except Exception:
        return None
    with _TRACKED_BOX_CACHE_LOCK:
        entry = _TRACKED_BOX_CACHE.get(key)
        if entry is None:
            return None
        track_id, boxes = entry
        return track_id, list(boxes)


def _store_tracked_boxes_for_video(
    video_path: Path,
    selected_track_id: int | None,
    boxes_norm: list[tuple[float, float, float, float] | None],
) -> None:
    try:
        key = Path(video_path).resolve()
    except Exception:
        return
    with _TRACKED_BOX_CACHE_LOCK:
        if key in _TRACKED_BOX_CACHE:
            del _TRACKED_BOX_CACHE[key]
        _TRACKED_BOX_CACHE[key] = (selected_track_id, list(boxes_norm))
        while len(_TRACKED_BOX_CACHE) > _TRACKED_BOX_CACHE_MAX_ENTRIES:
            oldest_key = next(iter(_TRACKED_BOX_CACHE))
            del _TRACKED_BOX_CACHE[oldest_key]


def _lm_xy_vis(lm: Any) -> tuple[float, float, float]:
    """Extract normalized `(x, y, visibility)` from a MediaPipe landmark or tuple."""
    if hasattr(lm, "x"):
        x = float(lm.x)
        y = float(lm.y)
        vis_raw = getattr(lm, "visibility", 1.0)
        vis = float(vis_raw) if vis_raw is not None else 1.0
        return x, y, vis
    x = float(lm[0])
    y = float(lm[1])
    vis = float(lm[3]) if len(lm) > 3 else 1.0
    return x, y, vis


def _pose_torso_center_px(
    pose_landmarks: Sequence[Any],
    crop_box: tuple[int, int, int, int],
) -> tuple[float, float] | None:
    """Compute a pose's shoulder/hip torso center in full-frame pixel coordinates."""
    if len(pose_landmarks) < NUM_POSE_LANDMARKS:
        return None
    cx1, cy1, cx2, cy2 = crop_box
    crop_w = max(1.0, float(cx2 - cx1))
    crop_h = max(1.0, float(cy2 - cy1))

    ls_x, ls_y, ls_v = _lm_xy_vis(pose_landmarks[_LM_LEFT_SHOULDER])
    rs_x, rs_y, rs_v = _lm_xy_vis(pose_landmarks[_LM_RIGHT_SHOULDER])
    lh_x, lh_y, lh_v = _lm_xy_vis(pose_landmarks[_LM_LEFT_HIP])
    rh_x, rh_y, rh_v = _lm_xy_vis(pose_landmarks[_LM_RIGHT_HIP])

    sh_px = (cx1 + 0.5 * (ls_x + rs_x) * crop_w, cy1 + 0.5 * (ls_y + rs_y) * crop_h)
    hip_px = (cx1 + 0.5 * (lh_x + rh_x) * crop_w, cy1 + 0.5 * (lh_y + rh_y) * crop_h)
    sh_vis = 0.5 * (ls_v + rs_v)
    hip_vis = 0.5 * (lh_v + rh_v)

    if sh_vis >= 0.15 and hip_vis >= 0.15:
        tx = 0.5 * (sh_px[0] + hip_px[0])
        ty = 0.5 * (sh_px[1] + hip_px[1])
    elif sh_vis >= hip_vis:
        tx, ty = sh_px
    else:
        tx, ty = hip_px

    if not (math.isfinite(tx) and math.isfinite(ty)):
        return None
    return (tx, ty)


def _score_primary_dancer(
    person: TrackedPerson,
    frame_width: int,
    frame_height: int,
) -> float:
    """Score a detected person favoring foreground scale (height/area) and screen centrality."""
    fw = max(1.0, float(frame_width))
    fh = max(1.0, float(frame_height))
    x1, y1, x2, y2 = person.bbox_xyxy
    box_w = max(1.0, float(x2 - x1))
    box_h = max(1.0, float(y2 - y1))

    height_ratio = min(1.0, box_h / fh)
    area_ratio = min(1.0, (box_w * box_h) / (fw * fh))
    scale_score = 0.65 * height_ratio + 0.35 * math.sqrt(area_ratio)

    cx_norm = (0.5 * (x1 + x2)) / fw
    cy_norm = (0.5 * (y1 + y2)) / fh
    x_centrality = max(0.0, 1.0 - abs(cx_norm - 0.5) * 2.0)
    y_centrality = max(0.0, 1.0 - abs(cy_norm - 0.55) * 1.5)
    centrality_score = 0.75 * x_centrality + 0.25 * y_centrality

    bottom_ratio = max(0.0, min(1.0, float(y2) / fh))
    conf_score = max(0.0, min(1.0, float(person.confidence)))

    return 0.50 * scale_score + 0.30 * centrality_score + 0.10 * bottom_ratio + 0.10 * conf_score


def _mask_background_people_in_crop(
    crop_bgr: Any,
    target_person: TrackedPerson,
    tracked_people: Sequence[TrackedPerson],
    crop_box: tuple[int, int, int, int],
    cv2: Any,
    np: Any,
) -> Any:
    """Softly blur & dim background YOLO person boxes outside the target's central 40% torso zone."""
    if crop_bgr is None or crop_bgr.size == 0 or len(tracked_people) <= 1:
        return crop_bgr

    cx1, cy1, cx2, cy2 = crop_box
    crop_h, crop_w = crop_bgr.shape[:2]
    if crop_w <= 2 or crop_h <= 2:
        return crop_bgr

    tx1, ty1, tx2, ty2 = target_person.bbox_xyxy
    target_w = max(1, tx2 - tx1)
    target_h = max(1, ty2 - ty1)

    # Protect the middle 40% horizontally of the target box so lead dancer's head/torso stay intact.
    torso_x1 = int(round(tx1 + 0.30 * target_w))
    torso_x2 = int(round(tx1 + 0.70 * target_w))

    mask_rects: list[tuple[int, int, int, int]] = []
    for other in tracked_people:
        if other.track_id == target_person.track_id:
            continue
        ox1, oy1, ox2, oy2 = other.bbox_xyxy
        other_h = max(1, oy2 - oy1)

        # Background heuristic: smaller height and/or higher bottom edge y2, and not closer foreground.
        is_smaller = other_h < (target_h * 0.92)
        is_higher_feet = oy2 < (ty2 - 0.03 * target_h)
        is_not_foreground = (other_h <= target_h * 1.05) and (oy2 <= ty2 + 0.03 * target_h)
        if not ((is_smaller or is_higher_feet) and is_not_foreground):
            continue

        ix1 = max(ox1, cx1)
        iy1 = max(oy1, cy1)
        ix2 = min(ox2, cx2)
        iy2 = min(oy2, cy2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue

        # Subtract the protected central torso strip [torso_x1, torso_x2] horizontally.
        if ix1 < torso_x1:
            rx2 = min(ix2, torso_x1)
            if rx2 > ix1:
                mask_rects.append((ix1 - cx1, iy1 - cy1, rx2 - cx1, iy2 - cy1))
        if ix2 > torso_x2:
            rx1 = max(ix1, torso_x2)
            if ix2 > rx1:
                mask_rects.append((rx1 - cx1, iy1 - cy1, ix2 - cx1, iy2 - cy1))

    if not mask_rects:
        return crop_bgr

    mask = np.zeros((crop_h, crop_w), dtype=np.float32)
    min_x, min_y = crop_w, crop_h
    max_x, max_y = 0, 0
    for lx1, ly1, lx2, ly2 in mask_rects:
        x1_c = max(0, min(crop_w, lx1))
        y1_c = max(0, min(crop_h, ly1))
        x2_c = max(0, min(crop_w, lx2))
        y2_c = max(0, min(crop_h, ly2))
        if x2_c > x1_c and y2_c > y1_c:
            mask[y1_c:y2_c, x1_c:x2_c] = 1.0
            min_x = min(min_x, x1_c)
            min_y = min(min_y, y1_c)
            max_x = max(max_x, x2_c)
            max_y = max(max_y, y2_c)

    if max_x <= min_x or max_y <= min_y:
        return crop_bgr

    feather_k = min(15, (min(crop_w, crop_h) // 6) | 1)
    feather_k = max(3, feather_k if feather_k % 2 == 1 else feather_k + 1)
    pad = feather_k + 4
    rx1 = max(0, min_x - pad)
    ry1 = max(0, min_y - pad)
    rx2 = min(crop_w, max_x + pad)
    ry2 = min(crop_h, max_y + pad)

    out_crop = crop_bgr.copy()
    roi = out_crop[ry1:ry2, rx1:rx2]
    mask_roi = cv2.GaussianBlur(mask[ry1:ry2, rx1:rx2], (feather_k, feather_k), 0)

    blur_k = max(15, min(31, (min(roi.shape[1], roi.shape[0]) // 3) | 1))
    if blur_k % 2 == 0:
        blur_k += 1
    blurred_dim = cv2.GaussianBlur(roi, (blur_k, blur_k), 0).astype(np.float32) * 0.35

    alpha = mask_roi[..., None]
    blended = roi.astype(np.float32) * (1.0 - alpha) + blurred_dim * alpha
    out_crop[ry1:ry2, rx1:rx2] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return out_crop


def _select_best_pose_for_box(
    pose_list: Sequence[Sequence[Any]] | None,
    target_box: tuple[int, int, int, int],
    crop_box: tuple[int, int, int, int],
    prev_torso_center: tuple[float, float] | None = None,
) -> int | None:
    """Deterministically select the candidate MediaPipe pose best matching `target_box`."""
    if not pose_list:
        return None

    tx1, ty1, tx2, ty2 = target_box
    target_w = max(1.0, float(tx2 - tx1))
    target_h = max(1.0, float(ty2 - ty1))
    target_cx = 0.5 * (tx1 + tx2)

    cx1, cy1, cx2, cy2 = crop_box
    crop_w = max(1.0, float(cx2 - cx1))
    crop_h = max(1.0, float(cy2 - cy1))

    best_idx: int | None = None
    best_score = -math.inf

    for idx, pose in enumerate(pose_list):
        if not pose or len(pose) < NUM_POSE_LANDMARKS:
            continue

        torso_center = _pose_torso_center_px(pose, crop_box)
        if torso_center is None:
            continue
        torso_x, torso_y = torso_center

        ls_x, ls_y, ls_v = _lm_xy_vis(pose[_LM_LEFT_SHOULDER])
        rs_x, rs_y, rs_v = _lm_xy_vis(pose[_LM_RIGHT_SHOULDER])
        lh_x, lh_y, lh_v = _lm_xy_vis(pose[_LM_LEFT_HIP])
        rh_x, rh_y, rh_v = _lm_xy_vis(pose[_LM_RIGHT_HIP])

        ls_px = (cx1 + ls_x * crop_w, cy1 + ls_y * crop_h)
        rs_px = (cx1 + rs_x * crop_w, cy1 + rs_y * crop_h)
        sh_mid = (0.5 * (ls_px[0] + rs_px[0]), 0.5 * (ls_px[1] + rs_px[1]))
        hip_mid = (
            cx1 + 0.5 * (lh_x + rh_x) * crop_w,
            cy1 + 0.5 * (lh_y + rh_y) * crop_h,
        )

        # 1. Scale match (vertical span + shoulder/torso span vs target_box dimensions)
        vis_ys: list[float] = []
        all_ys: list[float] = []
        for lm_idx in range(NUM_POSE_LANDMARKS):
            _, ly, lv = _lm_xy_vis(pose[lm_idx])
            py = cy1 + ly * crop_h
            if math.isfinite(py):
                all_ys.append(py)
                if lv >= 0.25:
                    vis_ys.append(py)
        ys_use = vis_ys if len(vis_ys) >= 6 else all_ys
        pose_h = (max(ys_use) - min(ys_use)) if len(ys_use) >= 2 else 0.0
        v_ratio = pose_h / target_h

        shoulder_span = math.hypot(ls_px[0] - rs_px[0], ls_px[1] - rs_px[1])
        torso_span = math.hypot(hip_mid[0] - sh_mid[0], hip_mid[1] - sh_mid[1])
        core_span_ratio = max(
            torso_span / (0.28 * target_h),
            shoulder_span / (0.22 * target_h),
        )
        scale_match_ratio = 0.60 * v_ratio + 0.40 * min(1.25, core_span_ratio)
        scale_score = 1.0 - min(1.5, abs(scale_match_ratio - 0.90) / 0.90)

        min_span = min(v_ratio, core_span_ratio)
        if min_span < 0.45:
            scale_score -= 2.5 + 2.0 * (0.45 - min_span) / 0.45

        # 2. Horizontal center proximity between candidate torso midpoint and target_box center X
        dx_norm = abs(torso_x - target_cx) / max(1.0, 0.5 * target_w)
        if dx_norm <= 1.0:
            center_score = 1.0 - dx_norm
        else:
            center_score = -1.5 * (dx_norm - 1.0)

        if torso_y < ty1:
            center_score -= (ty1 - torso_y) / target_h
        elif torso_y > ty2:
            center_score -= (torso_y - ty2) / target_h

        # 3. Temporal continuity with prev_torso_center (strongly penalize cross-box teleports)
        if prev_torso_center is not None:
            px_prev, py_prev = float(prev_torso_center[0]), float(prev_torso_center[1])
            jump_norm = math.hypot(torso_x - px_prev, torso_y - py_prev) / max(1.0, 0.5 * target_h)
            if jump_norm <= 0.25:
                temp_score = 1.0 - 2.0 * jump_norm
            else:
                temp_score = 0.5 - 4.0 * (jump_norm - 0.25)
        else:
            jump_norm = 0.0
            temp_score = 0.0

        # Reject blatant solo tiny background fragments off-center or teleported from tracked torso.
        if (
            v_ratio < 0.45
            and core_span_ratio < 0.45
            and (dx_norm > 0.50 or (prev_torso_center is not None and jump_norm > 0.50))
        ):
            continue

        mean_core_vis = 0.25 * (ls_v + rs_v + lh_v + rh_v)
        total_score = (
            2.2 * scale_score
            + 1.5 * center_score
            + 1.8 * temp_score
            + 0.3 * mean_core_vis
        )

        if best_idx is None or total_score > best_score:
            best_score = total_score
            best_idx = idx

    return best_idx


class TrackingMode(str, Enum):
    """Supported dancer tracking modes during pose extraction."""

    SINGLE_DANCER = "single"
    MULTI_DANCER = "multi"


@dataclass(frozen=True)
class TrackedPerson:
    """Represents a tracked dancer bounding box in a video frame."""

    track_id: int
    bbox_xyxy: tuple[int, int, int, int]
    confidence: float


@dataclass(frozen=True)
class ExtractionConfig:
    """Configuration for YOLO tracking and MediaPipe PoseLandmarker extraction."""

    pose_model_path: Path = DEFAULT_POSE_MODEL_PATH
    yolo_model_name: str = "yolo11n.pt"
    target_track_id: int | None = None
    crop_padding_ratio: float = 0.15
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    device: str = "auto"
    tracking_mode: TrackingMode | str = TrackingMode.SINGLE_DANCER
    min_pose_presence_confidence: float = 0.5
    yolo_confidence: float = 0.35
    tracker_config: str = "bytetrack.yaml"
    preview_stride: int = 1


@dataclass(frozen=True)
class FramePreviewPayload:
    """Qt-free per-frame preview payload emitted to UI/worker layers."""

    frame_idx: int
    timestamp_ms: int
    frame_bgr: Any
    tracked_people: list[TrackedPerson]
    selected_track_id: int | None
    crop_bbox_xyxy: tuple[int, int, int, int] | None
    landmarks_norm: list[tuple[float, float, float, float]] | None
    detected: bool


@dataclass(frozen=True)
class ExtractionResult:
    """Summary of a completed single-video pose extraction job."""

    video_path: Path
    output_csv_path: Path
    dance_label: str
    total_frames: int
    extracted_frames: int
    fps: float
    selected_track_id: int | None = None
    warnings: list[str] = field(default_factory=list)
    cancelled: bool = False
    tracked_boxes_norm: list[tuple[float, float, float, float] | None] = field(default_factory=list)


class ExtractionCancelledError(RuntimeError):
    """Raised internally or during helper operations when cancellation is requested."""


def normalize_dance_label(
    dance_label: str | None,
    video_path: Path | None = None,
    allowed_classes: Sequence[str] | None = None,
) -> str:
    """Resolve and normalize a Moroccan dance class key."""
    candidate = normalize_class_key(dance_label) if dance_label is not None else ""
    if not candidate and video_path is not None:
        candidate = normalize_class_key(video_path.parent.name)

    if not candidate:
        raise ValueError(
            "Dance label could not be resolved. Provide dance_label or place video in a named category folder."
        )

    if allowed_classes is not None:
        normalized_allowed = tuple(
            k for k in (normalize_class_key(c) for c in allowed_classes) if k
        )
        if candidate not in normalized_allowed:
            allowed = ", ".join(normalized_allowed)
            raise ValueError(
                f"Unsupported dance label {candidate!r}. Expected one of: {allowed}."
            )
    return candidate


def compute_padded_crop_box(
    bbox_xyxy: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    padding_ratio: float = 0.15,
) -> tuple[int, int, int, int] | None:
    """Expand a bounding box by padding_ratio and clamp it within frame bounds."""
    if frame_width <= 0 or frame_height <= 0:
        return None

    x1, y1, x2, y2 = bbox_xyxy
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    ratio = max(0.0, float(padding_ratio))
    pad_x = int(round(box_w * ratio))
    pad_y = int(round(box_h * ratio))

    crop_x1 = max(0, x1 - pad_x)
    crop_y1 = max(0, y1 - pad_y)
    crop_x2 = min(frame_width, x2 + pad_x)
    crop_y2 = min(frame_height, y2 + pad_y)

    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return None
    return (crop_x1, crop_y1, crop_x2, crop_y2)


def map_crop_point_to_full_frame(
    norm_x: float,
    norm_y: float,
    crop_bbox_xyxy: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> tuple[float, float]:
    """Map crop-normalized (x, y) coordinates back to full-frame normalized space."""
    crop_x1, crop_y1, crop_x2, crop_y2 = crop_bbox_xyxy
    crop_w = max(1, crop_x2 - crop_x1)
    crop_h = max(1, crop_y2 - crop_y1)
    safe_w = max(1, frame_width)
    safe_h = max(1, frame_height)

    full_x = (crop_x1 + float(norm_x) * crop_w) / safe_w
    full_y = (crop_y1 + float(norm_y) * crop_h) / safe_h
    return (full_x, full_y)


class DancerTrackerExtractor:
    """Extracts 33 MediaPipe 3D pose landmarks for a selected dancer across frames."""

    def __init__(self, config: ExtractionConfig) -> None:
        """Initialize extractor configuration without loading heavy models eagerly."""
        self.config = config
        self._yolo_model: Any = None
        self._pose_landmarker: Any = None

    def __enter__(self) -> DancerTrackerExtractor:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _resolve_tracking_mode(self) -> TrackingMode:
        raw_mode = self.config.tracking_mode
        if isinstance(raw_mode, TrackingMode):
            mode = raw_mode
        else:
            normalized = str(raw_mode).strip().lower()
            if normalized in (TrackingMode.MULTI_DANCER.value, "multi_dancer", "multi-dancer"):
                mode = TrackingMode.MULTI_DANCER
            elif normalized in (TrackingMode.SINGLE_DANCER.value, "single_dancer", "single-dancer"):
                mode = TrackingMode.SINGLE_DANCER
            else:
                raise ValueError(f"Unsupported tracking mode: {raw_mode!r}")

        if self.config.target_track_id is not None:
            return TrackingMode.MULTI_DANCER
        return mode

    @staticmethod
    def _is_cancelled(
        cancel_event: threading.Event | None,
        cancel_check: Callable[[], bool] | None,
    ) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return True
        if cancel_check is not None and bool(cancel_check()):
            return True
        return False

    @staticmethod
    def _emit_log(log_callback: Callable[[str], None] | None, message: str) -> None:
        if log_callback is not None:
            log_callback(message)

    @staticmethod
    def _emit_progress(
        progress_callback: Callable[[int, int, str], None] | None,
        current: int,
        total: int,
        message: str,
    ) -> None:
        if progress_callback is not None:
            progress_callback(current, total, message)

    @staticmethod
    def _import_cv2_numpy() -> tuple[Any, Any]:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "opencv-python (cv2) is required for video reading and cropping."
            ) from exc

        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "numpy is required for frame array manipulation."
            ) from exc

        return cv2, np

    def _get_yolo_model(self, fresh_tracker: bool = False) -> Any:
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for Multi-Dancer Tracking mode (YOLO + ByteTrack)."
            ) from exc

        if self._yolo_model is None:
            self._yolo_model = YOLO(self.config.yolo_model_name)
        elif fresh_tracker and hasattr(self._yolo_model, "predictor"):
            # Clear cached predictor/ByteTrack state so track IDs restart per video.
            self._yolo_model.predictor = None

        return self._yolo_model

    def _create_pose_landmarker(self, num_poses: int = 3) -> tuple[Any, Any]:
        try:
            import mediapipe as mp  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "mediapipe is required for PoseLandmarker 3D pose extraction."
            ) from exc

        model_path = Path(self.config.pose_model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe PoseLandmarker model file not found: {model_path}"
            )

        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        vision = mp.tasks.vision
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=max(1, int(num_poses)),
            min_pose_detection_confidence=float(self.config.min_detection_confidence),
            min_pose_presence_confidence=float(self.config.min_pose_presence_confidence),
            min_tracking_confidence=float(self.config.min_tracking_confidence),
        )
        landmarker = vision.PoseLandmarker.create_from_options(options)
        return mp, landmarker

    @staticmethod
    def _select_best_pose_for_box(
        pose_list: Sequence[Sequence[Any]] | None,
        target_box: tuple[int, int, int, int],
        crop_box: tuple[int, int, int, int],
        prev_torso_center: tuple[float, float] | None = None,
    ) -> int | None:
        return _select_best_pose_for_box(
            pose_list=pose_list,
            target_box=target_box,
            crop_box=crop_box,
            prev_torso_center=prev_torso_center,
        )

    def _detect_tracked_people(
        self,
        frame_bgr: Any,
        persist: bool,
    ) -> list[TrackedPerson]:
        yolo_model = self._get_yolo_model(fresh_tracker=False)

        track_kwargs: dict[str, Any] = {
            "persist": persist,
            "classes": [0],
            "conf": float(self.config.yolo_confidence),
            "tracker": self.config.tracker_config,
            "verbose": False,
        }
        device_str = str(self.config.device).strip()
        if device_str and device_str.lower() != "auto":
            track_kwargs["device"] = device_str

        results = yolo_model.track(frame_bgr, **track_kwargs)
        if not results:
            return []

        boxes = getattr(results[0], "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        frame_height, frame_width = frame_bgr.shape[:2]
        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = (
            boxes.conf.cpu().tolist()
            if getattr(boxes, "conf", None) is not None
            else [1.0] * len(xyxy_list)
        )
        id_tensor = getattr(boxes, "id", None)
        id_list = id_tensor.int().cpu().tolist() if id_tensor is not None else None

        tracked: list[TrackedPerson] = []
        for idx, coords in enumerate(xyxy_list):
            x1, y1, x2, y2 = (int(round(coords[0])), int(round(coords[1])), int(round(coords[2])), int(round(coords[3])))
            conf = float(conf_list[idx]) if idx < len(conf_list) else 0.0
            track_id = int(id_list[idx]) if id_list is not None and idx < len(id_list) else (idx + 1)
            tracked.append(
                TrackedPerson(
                    track_id=track_id,
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=conf,
                )
            )

        tracked.sort(
            key=lambda person: (
                _score_primary_dancer(person, frame_width=frame_width, frame_height=frame_height),
                person.confidence,
                -person.track_id,
            ),
            reverse=True,
        )
        return tracked

    @staticmethod
    def _select_target_person(
        tracked_people: list[TrackedPerson],
        selected_track_id: int | None,
    ) -> tuple[TrackedPerson | None, int | None]:
        if not tracked_people:
            return None, selected_track_id

        if selected_track_id is None:
            top_person = tracked_people[0]
            return top_person, top_person.track_id

        for person in tracked_people:
            if person.track_id == selected_track_id:
                return person, selected_track_id
        return None, selected_track_id

    @staticmethod
    def _write_missing_frame_rows(
        writer: Any,
        frame_idx: int,
        timestamp_ms: int,
        dance_label: str,
    ) -> None:
        for lm_id, lm_name in enumerate(POSE_LANDMARK_NAMES):
            writer.writerow(
                [
                    frame_idx,
                    timestamp_ms,
                    dance_label,
                    0,
                    lm_id,
                    lm_name,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]
            )

    @staticmethod
    def _write_detected_frame_rows(
        writer: Any,
        frame_idx: int,
        timestamp_ms: int,
        dance_label: str,
        pose_landmarks: Any,
        world_landmarks: Any,
        crop_bbox_xyxy: tuple[int, int, int, int],
        frame_width: int,
        frame_height: int,
    ) -> list[tuple[float, float, float, float]]:
        mapped_preview: list[tuple[float, float, float, float]] = []

        for lm_id in range(NUM_POSE_LANDMARKS):
            lm = pose_landmarks[lm_id]
            full_x, full_y = map_crop_point_to_full_frame(
                norm_x=float(lm.x),
                norm_y=float(lm.y),
                crop_bbox_xyxy=crop_bbox_xyxy,
                frame_width=frame_width,
                frame_height=frame_height,
            )
            z_val = float(lm.z)
            visibility = float(getattr(lm, "visibility", 0.0) or 0.0)

            if world_landmarks is not None and lm_id < len(world_landmarks):
                wlm = world_landmarks[lm_id]
                wx = float(wlm.x)
                wy = float(wlm.y)
                wz = float(wlm.z)
            else:
                wx = 0.0
                wy = 0.0
                wz = 0.0

            writer.writerow(
                [
                    frame_idx,
                    timestamp_ms,
                    dance_label,
                    1,
                    lm_id,
                    POSE_LANDMARK_NAMES[lm_id],
                    full_x,
                    full_y,
                    z_val,
                    wx,
                    wy,
                    wz,
                    visibility,
                ]
            )
            mapped_preview.append((full_x, full_y, z_val, visibility))

        return mapped_preview

    def detect_dancers_in_frame(
        self,
        video_path: Path,
        frame_index: int = 0,
    ) -> tuple[Any, list[TrackedPerson]]:
        """Run person detection/tracking on a sample frame and return frame + tracked people."""
        video_file = Path(video_path)
        if not video_file.is_file():
            raise FileNotFoundError(f"Video file not found: {video_file}")

        cv2, _ = self._import_cv2_numpy()
        cap = cv2.VideoCapture(str(video_file))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video file: {video_file}")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            target_idx = max(0, int(frame_index))
            if total_frames > 0:
                target_idx = min(target_idx, total_frames - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)

            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                raise RuntimeError(
                    f"Failed to read frame {target_idx} from video: {video_file}"
                )

            self._get_yolo_model(fresh_tracker=True)
            tracked_people = self._detect_tracked_people(frame_bgr, persist=False)
            return frame_bgr, tracked_people
        finally:
            cap.release()

    def extract_video_to_csv(
        self,
        video_path: Path,
        output_csv_path: Path,
        dance_label: str | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
        frame_callback: Callable[[Any], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        cancel_event: threading.Event | None = None,
        log_callback: Callable[[str], None] | None = None,
    ) -> ExtractionResult:
        """Track the target dancer and write 33-landmark 3D time-series data to CSV."""
        video_file = Path(video_path)
        if not video_file.is_file():
            raise FileNotFoundError(f"Video file not found: {video_file}")

        resolved_label = normalize_dance_label(dance_label, video_file)
        mode = self._resolve_tracking_mode()
        cv2, np = self._import_cv2_numpy()

        cap = cv2.VideoCapture(str(video_file))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video file: {video_file}")

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else 30.0
        total_frames_hint = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        out_path = Path(output_csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

        warnings: list[str] = []
        selected_track_id: int | None = self.config.target_track_id
        auto_selected_logged = False
        extracted_frames = 0
        processed_frames = 0
        cancelled = False
        last_timestamp_ms = -1
        preview_stride = max(1, int(self.config.preview_stride))
        prev_torso_center: tuple[float, float] | None = None
        missing_pose_streak = 0
        tracked_boxes_norm: list[tuple[float, float, float, float] | None] = []

        mp: Any = None
        landmarker: Any = None

        try:
            mp, landmarker = self._create_pose_landmarker(
                num_poses=3 if mode == TrackingMode.MULTI_DANCER else 1
            )
            self._pose_landmarker = landmarker
            if mode == TrackingMode.MULTI_DANCER:
                self._get_yolo_model(fresh_tracker=True)

            self._emit_log(
                log_callback,
                (
                    f"Starting {mode.value} extraction for '{video_file.name}' "
                    f"(label={resolved_label}, fps={fps:.2f}, target_id={selected_track_id})."
                ),
            )

            with tmp_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(CSV_COLUMNS)

                frame_idx = 0
                while True:
                    if self._is_cancelled(cancel_event, cancel_check):
                        cancelled = True
                        self._emit_log(
                            log_callback,
                            f"Extraction cancelled for '{video_file.name}' at frame {frame_idx}.",
                        )
                        break

                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        break

                    if frame_width <= 0 or frame_height <= 0:
                        frame_height, frame_width = frame_bgr.shape[:2]

                    timestamp_ms = int(round(frame_idx * 1000.0 / fps))
                    if timestamp_ms <= last_timestamp_ms:
                        timestamp_ms = last_timestamp_ms + 1
                    last_timestamp_ms = timestamp_ms

                    tracked_people: list[TrackedPerson] = []
                    target_person: TrackedPerson | None = None
                    crop_bbox: tuple[int, int, int, int] | None = None
                    mapped_preview: list[tuple[float, float, float, float]] | None = None
                    detected = False

                    if mode == TrackingMode.MULTI_DANCER:
                        tracked_people = self._detect_tracked_people(frame_bgr, persist=True)
                        target_person, resolved_id = self._select_target_person(
                            tracked_people,
                            selected_track_id,
                        )
                        if selected_track_id is None and resolved_id is not None and not auto_selected_logged:
                            selected_track_id = resolved_id
                            auto_selected_logged = True
                            msg = (
                                f"Auto-selected primary dancer track_id={selected_track_id} "
                                f"for '{video_file.name}'."
                            )
                            warnings.append(msg)
                            self._emit_log(log_callback, msg)

                        if target_person is not None:
                            tx1, ty1, tx2, ty2 = target_person.bbox_xyxy
                            safe_w = max(1, frame_width)
                            safe_h = max(1, frame_height)
                            tracked_boxes_norm.append(
                                (
                                    max(0.0, min(1.0, tx1 / safe_w)),
                                    max(0.0, min(1.0, ty1 / safe_h)),
                                    max(0.0, min(1.0, tx2 / safe_w)),
                                    max(0.0, min(1.0, ty2 / safe_h)),
                                )
                            )
                            crop_bbox = compute_padded_crop_box(
                                target_person.bbox_xyxy,
                                frame_width=frame_width,
                                frame_height=frame_height,
                                padding_ratio=self.config.crop_padding_ratio,
                            )
                        else:
                            tracked_boxes_norm.append(None)
                    else:
                        crop_bbox = (0, 0, frame_width, frame_height)

                    if crop_bbox is not None:
                        cx1, cy1, cx2, cy2 = crop_bbox
                        crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
                        if crop_bgr.size > 0:
                            if mode == TrackingMode.MULTI_DANCER and target_person is not None:
                                crop_bgr = _mask_background_people_in_crop(
                                    crop_bgr=crop_bgr,
                                    target_person=target_person,
                                    tracked_people=tracked_people,
                                    crop_box=crop_bbox,
                                    cv2=cv2,
                                    np=np,
                                )
                            crop_rgb = np.ascontiguousarray(
                                cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                            )
                            mp_image = mp.Image(
                                image_format=mp.ImageFormat.SRGB,
                                data=crop_rgb,
                            )
                            mp_result = landmarker.detect_for_video(mp_image, timestamp_ms)
                            pose_list = getattr(mp_result, "pose_landmarks", None)
                            selected_pose_idx: int | None = None
                            if pose_list:
                                if mode == TrackingMode.MULTI_DANCER and target_person is not None:
                                    selected_pose_idx = self._select_best_pose_for_box(
                                        pose_list=pose_list,
                                        target_box=target_person.bbox_xyxy,
                                        crop_box=crop_bbox,
                                        prev_torso_center=prev_torso_center,
                                    )
                                elif len(pose_list[0]) >= NUM_POSE_LANDMARKS:
                                    selected_pose_idx = 0

                            if (
                                selected_pose_idx is not None
                                and len(pose_list[selected_pose_idx]) >= NUM_POSE_LANDMARKS
                            ):
                                chosen_pose = pose_list[selected_pose_idx]
                                world_list = getattr(mp_result, "pose_world_landmarks", None)
                                world_lms = (
                                    world_list[selected_pose_idx]
                                    if world_list and selected_pose_idx < len(world_list)
                                    else None
                                )
                                mapped_preview = self._write_detected_frame_rows(
                                    writer=writer,
                                    frame_idx=frame_idx,
                                    timestamp_ms=timestamp_ms,
                                    dance_label=resolved_label,
                                    pose_landmarks=chosen_pose,
                                    world_landmarks=world_lms,
                                    crop_bbox_xyxy=crop_bbox,
                                    frame_width=frame_width,
                                    frame_height=frame_height,
                                )
                                prev_torso_center = _pose_torso_center_px(chosen_pose, crop_bbox)
                                missing_pose_streak = 0
                                detected = True
                                extracted_frames += 1

                    if not detected:
                        missing_pose_streak += 1
                        if missing_pose_streak > 15:
                            prev_torso_center = None
                        self._write_missing_frame_rows(
                            writer=writer,
                            frame_idx=frame_idx,
                            timestamp_ms=timestamp_ms,
                            dance_label=resolved_label,
                        )

                    processed_frames = frame_idx + 1
                    total_for_progress = max(total_frames_hint, processed_frames)
                    self._emit_progress(
                        progress_callback,
                        processed_frames,
                        total_for_progress,
                        (
                            f"{video_file.name}: frame {processed_frames}"
                            f"{f'/{total_frames_hint}' if total_frames_hint > 0 else ''} "
                            f"({'pose detected' if detected else 'detected=0'})"
                        ),
                    )

                    if frame_callback is not None and (frame_idx % preview_stride == 0):
                        frame_callback(
                            FramePreviewPayload(
                                frame_idx=frame_idx,
                                timestamp_ms=timestamp_ms,
                                frame_bgr=frame_bgr,
                                tracked_people=tracked_people,
                                selected_track_id=selected_track_id,
                                crop_bbox_xyxy=crop_bbox,
                                landmarks_norm=mapped_preview,
                                detected=detected,
                            )
                        )

                    frame_idx += 1

            if cancelled:
                if tmp_path.exists():
                    tmp_path.unlink()
            else:
                os.replace(tmp_path, out_path)
                _store_tracked_boxes_for_video(
                    video_file,
                    selected_track_id if mode == TrackingMode.MULTI_DANCER else None,
                    tracked_boxes_norm if mode == TrackingMode.MULTI_DANCER else [],
                )
                self._emit_log(
                    log_callback,
                    (
                        f"Finished '{video_file.name}': {extracted_frames}/{processed_frames} "
                        f"frames detected -> {out_path}"
                    ),
                )

            return ExtractionResult(
                video_path=video_file,
                output_csv_path=out_path,
                dance_label=resolved_label,
                total_frames=processed_frames,
                extracted_frames=extracted_frames,
                fps=fps,
                selected_track_id=selected_track_id,
                warnings=warnings,
                cancelled=cancelled,
                tracked_boxes_norm=tracked_boxes_norm if mode == TrackingMode.MULTI_DANCER else [],
            )
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        finally:
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
                self._pose_landmarker = None
            cap.release()

    def extract_dataset_batch(
        self,
        raw_videos_root: Path,
        output_csv_root: Path = DEFAULT_EXTRACTED_CSV_DIR,
        progress_callback: Callable[[int, int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        cancel_event: threading.Event | None = None,
        frame_callback: Callable[[Any], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
        overwrite: bool = True,
    ) -> list[ExtractionResult]:
        """Batch-process all class subfolders under raw_videos_root into CSV sequences."""
        raw_root = Path(raw_videos_root)
        csv_root = Path(output_csv_root)
        if not raw_root.is_dir():
            raise FileNotFoundError(f"Raw videos root directory not found: {raw_root}")

        csv_root.mkdir(parents=True, exist_ok=True)
        supported_exts = {ext.lower() for ext in SUPPORTED_VIDEO_EXTENSIONS}

        class_folders = discover_class_folders(raw_root)
        if not class_folders:
            self._emit_log(log_callback, f"No dance category subfolders found under {raw_root}.")
            return []

        self._emit_log(
            log_callback,
            f"Discovered {len(class_folders)} dance categories under {raw_root}: {', '.join(class_folders.keys())}",
        )

        jobs: list[tuple[str, Path]] = []
        for label, class_dir in class_folders.items():
            videos = sorted(
                path
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in supported_exts
            )
            for video_path in videos:
                jobs.append((label, video_path))

        results: list[ExtractionResult] = []
        total_jobs = len(jobs)
        if total_jobs == 0:
            self._emit_log(log_callback, f"No supported videos found under {raw_root}.")
            return results

        for idx, (label, video_path) in enumerate(jobs):
            if self._is_cancelled(cancel_event, cancel_check):
                self._emit_log(
                    log_callback,
                    f"Batch extraction cancelled after {idx}/{total_jobs} videos.",
                )
                break

            target_csv = csv_root / f"{label}_{video_path.stem}.csv"
            if not overwrite and target_csv.exists():
                self._emit_log(
                    log_callback,
                    f"[{idx + 1}/{total_jobs}] Skipping existing CSV: {target_csv.name}",
                )
                self._emit_progress(
                    progress_callback,
                    idx + 1,
                    total_jobs,
                    f"[{idx + 1}/{total_jobs}] Skipped {video_path.name}",
                )
                continue

            def _video_progress(
                frame_cur: int,
                frame_tot: int,
                msg: str,
                _idx: int = idx,
            ) -> None:
                if progress_callback is None:
                    return
                if total_jobs == 1:
                    progress_callback(frame_cur, frame_tot, f"[1/1] {msg}")
                    return
                fraction = (frame_cur / frame_tot) if frame_tot > 0 else 0.0
                scaled_current = int(round((_idx + fraction) * 1000))
                scaled_total = total_jobs * 1000
                progress_callback(scaled_current, scaled_total, f"[{_idx + 1}/{total_jobs}] {msg}")

            result = self.extract_video_to_csv(
                video_path=video_path,
                output_csv_path=target_csv,
                dance_label=label,
                progress_callback=_video_progress,
                frame_callback=frame_callback,
                cancel_check=cancel_check,
                cancel_event=cancel_event,
                log_callback=log_callback,
            )
            results.append(result)

            if result.cancelled or self._is_cancelled(cancel_event, cancel_check):
                break

        return results

    def close(self) -> None:
        """Release underlying video, YOLO, and MediaPipe resources."""
        if self._pose_landmarker is not None:
            try:
                self._pose_landmarker.close()
            except Exception:
                pass
            self._pose_landmarker = None
        self._yolo_model = None


def download_youtube_video(
    url: str,
    output_dir: Path,
    progress_callback: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Download a reference dance video into output_dir using yt-dlp."""
    clean_url = url.strip()
    if not clean_url:
        raise ValueError("Video URL cannot be empty.")

    try:
        import yt_dlp  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("yt-dlp is required to download reference videos.") from exc

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded_paths: list[Path] = []

    def _progress_hook(status: dict[str, Any]) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ExtractionCancelledError("Video download cancelled by user.")

        state = str(status.get("status", ""))
        if state == "downloading":
            total_bytes = status.get("total_bytes") or status.get("total_bytes_estimate") or 0
            downloaded_bytes = status.get("downloaded_bytes") or 0
            pct = (float(downloaded_bytes) / float(total_bytes) * 100.0) if total_bytes else 0.0
            if progress_callback is not None:
                progress_callback(pct, f"Downloading ({pct:.1f}%)...")
        elif state == "finished":
            filename = status.get("filename")
            if filename:
                downloaded_paths.append(Path(filename))
            if progress_callback is not None:
                progress_callback(100.0, "Download complete; finalizing file...")

    ydl_opts: dict[str, Any] = {
        "outtmpl": str(target_dir / "%(title).80s_%(id)s.%(ext)s"),
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_progress_hook],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=True)
        prepared = Path(ydl.prepare_filename(info))

    merged_mp4 = prepared.with_suffix(".mp4")
    if merged_mp4.is_file():
        return merged_mp4
    if prepared.is_file():
        return prepared
    if downloaded_paths and downloaded_paths[-1].is_file():
        return downloaded_paths[-1]
    raise FileNotFoundError(
        f"Download completed but output video file was not found in {target_dir}."
    )
