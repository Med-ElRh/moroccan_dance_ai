"""Kinematics bridge converting 33-landmark 3D pose sequences to QtQuick3D joint transforms."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
import statistics
from typing import Any, Sequence

from PySide6.QtGui import QQuaternion, QVector3D

JOINT_NAMES: tuple[str, ...] = (
    "Hips",
    "Spine",
    "Chest",
    "Neck",
    "Head",
    "LeftUpperArm",
    "LeftLowerArm",
    "RightUpperArm",
    "RightLowerArm",
    "LeftThigh",
    "LeftShin",
    "RightThigh",
    "RightShin",
)

# MediaPipe 33-landmark indices used across pose preview and kinematics
NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5
LEFT_EAR = 7
RIGHT_EAR = 8
MOUTH_LEFT = 9
MOUTH_RIGHT = 10
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

# Clean anatomical edges for 2D/3D skeleton visualization
POSE_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    # Face / head
    (NOSE, LEFT_EYE),
    (NOSE, RIGHT_EYE),
    (LEFT_EYE, LEFT_EAR),
    (RIGHT_EYE, RIGHT_EAR),
    # Torso
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    # Left arm
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (LEFT_WRIST, LEFT_INDEX),
    # Right arm
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (RIGHT_WRIST, RIGHT_INDEX),
    # Left leg
    (LEFT_HIP, LEFT_KNEE),
    (LEFT_KNEE, LEFT_ANKLE),
    (LEFT_ANKLE, LEFT_HEEL),
    (LEFT_ANKLE, LEFT_FOOT_INDEX),
    # Right leg
    (RIGHT_HIP, RIGHT_KNEE),
    (RIGHT_KNEE, RIGHT_ANKLE),
    (RIGHT_ANKLE, RIGHT_HEEL),
    (RIGHT_ANKLE, RIGHT_FOOT_INDEX),
)

_REST_UP = QVector3D(0.0, 1.0, 0.0)
_REST_DOWN = QVector3D(0.0, -1.0, 0.0)
_BASE_HIPS_HEIGHT_CM = 92.0
_DEFAULT_TORSO_HEIGHT_CM = 52.0


@dataclass(slots=True)
class KinematicsSmoothingConfig:
    """Temporal One-Euro + visibility gating configuration for 3D rig kinematics."""

    enabled: bool = True
    visibility_threshold: float = 0.5
    min_visibility_blend: float = 0.15
    one_euro_min_cutoff_xy: float = 1.6
    one_euro_min_cutoff_z: float = 0.75
    one_euro_beta_xy: float = 0.06
    one_euro_beta_z: float = 0.015
    one_euro_d_cutoff: float = 1.0
    max_z_step_m: float = 0.12
    root_min_cutoff_xy: float = 1.2
    root_min_cutoff_z: float = 0.55
    root_beta: float = 0.03
    rotation_slerp_alpha: float = 0.65


class _OneEuroScalarFilter:
    """Pure-Python 1D One-Euro low-pass filter for jitter-free real-time smoothing."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = max(1e-4, float(min_cutoff))
        self.beta = max(0.0, float(beta))
        self.d_cutoff = max(1e-4, float(d_cutoff))
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-5, dt))

    def filter(self, value: float, dt: float) -> float:
        x = float(value)
        if not math.isfinite(x):
            return self._x_prev if self._x_prev is not None else 0.0
        if self._x_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            return x

        safe_dt = max(1e-4, float(dt))
        dx = (x - self._x_prev) / safe_dt
        a_d = self._alpha(self.d_cutoff, safe_dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a_x = self._alpha(cutoff, safe_dt)
        x_hat = a_x * x + (1.0 - a_x) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


@dataclass(slots=True)
class PoseFrame:
    """Single 3D character rig pose frame for QtQuick3D."""

    root_position: tuple[float, float, float]
    joint_rotations: dict[str, QQuaternion]
    landmarks_3d: tuple[tuple[float, float, float], ...] | None = None


@dataclass(slots=True)
class KinematicsSequence:
    """Time-series character animation ready for synchronized 2D/3D playback."""

    frames: list[PoseFrame]
    fps: float = 30.0
    dance_label: str = "idle"
    source_name: str = ""
    confidence_scores: dict[str, float] = field(default_factory=dict)
    movement_tags: tuple[str, ...] = ()
    raw_frames: list[PoseFrame] = field(default_factory=list)
    smoothed_frames: list[PoseFrame] = field(default_factory=list)

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def duration_seconds(self) -> float:
        if self.fps <= 0.0 or not self.frames:
            return 0.0
        return len(self.frames) / self.fps


@dataclass(slots=True)
class LoadedPoseCSV:
    """Parsed MediaPipe 3D pose CSV payload ready for kinematics smoothing and replay."""

    csv_path: Path
    landmarks_world: list[list[tuple[float, float, float]]]
    visibilities: list[list[float]]
    fps: float = 30.0
    dance_label: str = "unknown"
    total_frames: int = 0
    detected_frames: int = 0
    landmarks_2d: list[list[tuple[float, float, float, float]] | None] = field(default_factory=list)


def _parse_detected_flag(raw_value: Any) -> bool:
    """Parse CSV `detected` value cleanly, treating missing column as True."""
    if raw_value is None:
        return True
    text = str(raw_value).strip().lower()
    if text in {"", "0", "0.0", "false", "no", "none", "nan"}:
        return False
    try:
        return int(float(text)) != 0
    except (TypeError, ValueError):
        return text in {"true", "yes"}


def _infer_fps_from_timestamps(
    frame_timestamps_ms: dict[int, float],
    default_fps: float,
) -> float:
    """Infer frame rate from consecutive frame timestamps with a safe fallback."""
    fallback = float(default_fps) if default_fps > 0.0 and math.isfinite(default_fps) else 30.0
    if len(frame_timestamps_ms) < 2:
        return fallback

    ordered = sorted(frame_timestamps_ms.items(), key=lambda item: item[0])
    valid_dt_ms: list[float] = []
    for (f0, ts0), (f1, ts1) in zip(ordered, ordered[1:]):
        frame_delta = f1 - f0
        if frame_delta <= 0 or ts1 <= ts0:
            continue
        dt_ms = (ts1 - ts0) / float(frame_delta)
        if 1.0 <= dt_ms <= 1000.0:
            valid_dt_ms.append(dt_ms)

    if not valid_dt_ms:
        return fallback

    median_dt_ms = statistics.median(valid_dt_ms)
    if median_dt_ms <= 0.0:
        return fallback

    inferred = 1000.0 / median_dt_ms
    if 1.0 <= inferred <= 240.0 and math.isfinite(inferred):
        return round(inferred, 3)
    return fallback


def load_pose_csv(
    csv_path: Path | str,
    *,
    default_fps: float = 30.0,
) -> LoadedPoseCSV:
    """Load an exported pose CSV into dense `(T, 33, 3)` world coords, visibilities, and FPS."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Pose CSV file not found: {path}")

    required_columns = {"frame_idx", "landmark_id", "world_x", "world_y", "world_z"}
    observed_frames: set[int] = set()
    frame_timestamps_ms: dict[int, float] = {}
    label_counts: dict[str, int] = {}
    world_by_frame: dict[int, dict[int, tuple[float, float, float]]] = {}
    vis_by_frame: dict[int, dict[int, float]] = {}
    raw_2d_by_frame: dict[int, dict[int, tuple[float, float, float, float]]] = {}

    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Pose CSV has no header columns: {path}")

        header_map = {
            name.strip(): name
            for name in reader.fieldnames
            if name is not None and name.strip()
        }
        missing = sorted(required_columns - set(header_map))
        if missing:
            raise ValueError(
                f"Pose CSV '{path.name}' is missing required column(s): {', '.join(missing)}"
            )

        has_detected = "detected" in header_map
        has_timestamp = "timestamp_ms" in header_map
        has_label = "dance_label" in header_map
        has_visibility = "visibility" in header_map
        has_2d = all(col in header_map for col in ("x", "y"))
        has_z = "z" in header_map

        for raw_row in reader:
            row = {
                clean_key: raw_row.get(orig_key)
                for clean_key, orig_key in header_map.items()
            }
            try:
                frame_idx = int(float(str(row.get("frame_idx", "")).strip()))
                lm_id = int(float(str(row.get("landmark_id", "")).strip()))
            except (TypeError, ValueError):
                continue

            if frame_idx < 0:
                continue
            observed_frames.add(frame_idx)

            if has_timestamp and frame_idx not in frame_timestamps_ms:
                ts_raw = row.get("timestamp_ms")
                if ts_raw is not None and str(ts_raw).strip() != "":
                    try:
                        ts_val = float(ts_raw)
                        if math.isfinite(ts_val):
                            frame_timestamps_ms[frame_idx] = ts_val
                    except (TypeError, ValueError):
                        pass

            if has_label:
                lbl_raw = str(row.get("dance_label") or "").strip()
                if lbl_raw and lbl_raw.lower() not in {"none", "nan", "null"}:
                    label_counts[lbl_raw] = label_counts.get(lbl_raw, 0) + 1

            is_detected = _parse_detected_flag(row.get("detected")) if has_detected else True
            if not is_detected or not (0 <= lm_id < 33):
                continue

            try:
                wx = float(row.get("world_x"))  # type: ignore[arg-type]
                wy = float(row.get("world_y"))  # type: ignore[arg-type]
                wz = float(row.get("world_z"))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue

            if not (math.isfinite(wx) and math.isfinite(wy) and math.isfinite(wz)):
                continue

            vis = 1.0
            if has_visibility:
                vis_raw = row.get("visibility")
                if vis_raw is not None and str(vis_raw).strip() != "":
                    try:
                        parsed_vis = float(vis_raw)
                        vis = max(0.0, min(1.0, parsed_vis)) if math.isfinite(parsed_vis) else 0.0
                    except (TypeError, ValueError):
                        vis = 0.0

            world_by_frame.setdefault(frame_idx, {})[lm_id] = (wx, wy, wz)
            vis_by_frame.setdefault(frame_idx, {})[lm_id] = vis

            if has_2d:
                try:
                    nx = float(row.get("x"))  # type: ignore[arg-type]
                    ny = float(row.get("y"))  # type: ignore[arg-type]
                    nz = float(row.get("z")) if has_z and row.get("z") not in (None, "") else 0.0  # type: ignore[arg-type]
                    if math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz):
                        raw_2d_by_frame.setdefault(frame_idx, {})[lm_id] = (nx, ny, nz, vis)
                except (TypeError, ValueError):
                    pass

    if not observed_frames:
        raise ValueError(f"No valid frame indices found in pose CSV: {path}")

    detected_frames = sum(1 for pts in world_by_frame.values() if pts)
    if detected_frames == 0:
        raise ValueError(f"No detected pose landmarks (detected=1) found in pose CSV: {path}")

    start_frame = 0 if 0 in observed_frames else min(observed_frames)
    end_frame = max(observed_frames)
    total_frames = end_frame - start_frame + 1

    dense_world: list[list[tuple[float, float, float]]] = [
        [(0.0, 0.0, 0.0)] * 33 for _ in range(total_frames)
    ]
    dense_vis: list[list[float]] = [[0.0] * 33 for _ in range(total_frames)]

    for joint_idx in range(33):
        valid_timeline: list[tuple[int, tuple[float, float, float], float]] = []
        for t in range(total_frames):
            frame_idx = start_frame + t
            pt = world_by_frame.get(frame_idx, {}).get(joint_idx)
            if pt is not None:
                vis = vis_by_frame.get(frame_idx, {}).get(joint_idx, 1.0)
                valid_timeline.append((t, pt, vis))

        if not valid_timeline:
            continue

        # Leading hold
        first_t, first_pt, _ = valid_timeline[0]
        for t in range(first_t):
            dense_world[t][joint_idx] = first_pt

        # Detected values and interior linear gap interpolation
        for idx, (t0, pt0, vis0) in enumerate(valid_timeline):
            dense_world[t0][joint_idx] = pt0
            dense_vis[t0][joint_idx] = vis0
            if idx + 1 < len(valid_timeline):
                t1, pt1, _ = valid_timeline[idx + 1]
                span = t1 - t0
                if span > 1:
                    for t in range(t0 + 1, t1):
                        alpha = (t - t0) / float(span)
                        dense_world[t][joint_idx] = (
                            pt0[0] + (pt1[0] - pt0[0]) * alpha,
                            pt0[1] + (pt1[1] - pt0[1]) * alpha,
                            pt0[2] + (pt1[2] - pt0[2]) * alpha,
                        )

        # Trailing hold
        last_t, last_pt, _ = valid_timeline[-1]
        for t in range(last_t + 1, total_frames):
            dense_world[t][joint_idx] = last_pt

    landmarks_2d: list[list[tuple[float, float, float, float]] | None] = []
    for t in range(total_frames):
        frame_idx = start_frame + t
        frame_2d = raw_2d_by_frame.get(frame_idx)
        if frame_2d and len(frame_2d) >= 33:
            landmarks_2d.append([frame_2d[j] for j in range(33)])
        else:
            landmarks_2d.append(None)

    fps = _infer_fps_from_timestamps(frame_timestamps_ms, default_fps=default_fps)
    dance_label = max(label_counts.items(), key=lambda item: item[1])[0] if label_counts else "unknown"

    return LoadedPoseCSV(
        csv_path=path,
        landmarks_world=dense_world,
        visibilities=dense_vis,
        fps=fps,
        dance_label=dance_label,
        total_frames=total_frames,
        detected_frames=detected_frames,
        landmarks_2d=landmarks_2d,
    )


def _to_studio_vector(point: Sequence[Any]) -> QVector3D:
    """Convert MediaPipe world coordinates (X-left, Y-down, Z-back) to QtQuick3D (Y-up, Z-front)."""
    return QVector3D(float(point[0]), -float(point[1]), -float(point[2]))


def _safe_normalized(vec: QVector3D, fallback: QVector3D) -> QVector3D:
    """Normalize vector safely, returning fallback if near-zero length."""
    if vec.lengthSquared() < 1e-8:
        return QVector3D(fallback)
    return vec.normalized()


def _basis_to_quaternion(x_axis: QVector3D, y_axis: QVector3D, z_axis: QVector3D) -> QQuaternion:
    """Build a unit QQuaternion from an orthonormal right-handed 3x3 basis (columns X, Y, Z)."""
    m00, m01, m02 = x_axis.x(), y_axis.x(), z_axis.x()
    m10, m11, m12 = x_axis.y(), y_axis.y(), z_axis.y()
    m20, m21, m22 = x_axis.z(), y_axis.z(), z_axis.z()

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s

    quat = QQuaternion(qw, qx, qy, qz)
    if quat.lengthSquared() < 1e-8:
        return QQuaternion()
    return quat.normalized()


def _orthonormal_frame(
    up_vec: QVector3D,
    left_hint: QVector3D,
    fallback_up: QVector3D = _REST_UP,
) -> QQuaternion:
    """Construct a right-handed world rotation from a primary up axis and lateral left hint."""
    y_axis = _safe_normalized(up_vec, fallback_up)
    z_axis = QVector3D.crossProduct(left_hint, y_axis)
    if z_axis.lengthSquared() < 1e-7:
        z_axis = QVector3D(0.0, 0.0, 1.0)
    else:
        z_axis.normalize()
    x_axis = _safe_normalized(QVector3D.crossProduct(y_axis, z_axis), QVector3D(1.0, 0.0, 0.0))
    z_axis = _safe_normalized(QVector3D.crossProduct(x_axis, y_axis), QVector3D(0.0, 0.0, 1.0))
    return _basis_to_quaternion(x_axis, y_axis, z_axis)


def _clamp_swing(quat: QQuaternion) -> QQuaternion:
    """Normalize a quaternion cleanly."""
    if quat.lengthSquared() < 1e-8:
        return QQuaternion()
    return quat.normalized()


def _align_quaternion_hemisphere(prev_q: QQuaternion, curr_q: QQuaternion) -> QQuaternion:
    """Keep consecutive quaternions on the same hemisphere to avoid 360-degree flips."""
    q0 = _clamp_swing(prev_q)
    q1 = _clamp_swing(curr_q)
    if QQuaternion.dotProduct(q0, q1) < 0.0:
        return QQuaternion(-q1.scalar(), -q1.x(), -q1.y(), -q1.z())
    return q1


def _slerp_shortest(q0: QQuaternion, q1: QQuaternion, t: float) -> QQuaternion:
    """Shortest-arc spherical linear interpolation between two quaternions."""
    clamped_t = max(0.0, min(1.0, float(t)))
    aligned_q1 = _align_quaternion_hemisphere(q0, q1)
    return _clamp_swing(QQuaternion.slerp(_clamp_swing(q0), aligned_q1, clamped_t))


def blend_pose_frames(
    raw_frame: PoseFrame,
    smooth_frame: PoseFrame,
    amount: float,
) -> PoseFrame:
    """Blend linearly/spherically between raw per-frame pose and smoothed pose (`0.0..1.0`)."""
    s = max(0.0, min(1.0, float(amount)))
    if s <= 1e-6:
        return raw_frame
    if s >= 1.0 - 1e-6:
        return smooth_frame

    rx0, ry0, rz0 = raw_frame.root_position
    rx1, ry1, rz1 = smooth_frame.root_position
    blended_root = (
        rx0 + (rx1 - rx0) * s,
        ry0 + (ry1 - ry0) * s,
        rz0 + (rz1 - rz0) * s,
    )
    blended_rots = {
        joint: _slerp_shortest(
            raw_frame.joint_rotations.get(joint, QQuaternion()),
            smooth_frame.joint_rotations.get(joint, QQuaternion()),
            s,
        )
        for joint in JOINT_NAMES
    }
    return PoseFrame(
        root_position=blended_root,
        joint_rotations=blended_rots,
        landmarks_3d=smooth_frame.landmarks_3d or raw_frame.landmarks_3d,
    )


def _resolve_point_visibility(
    point: Sequence[Any],
    frame_visibilities: Sequence[float] | None,
    joint_idx: int,
) -> float:
    """Resolve landmark visibility from explicit visibility list or 4th point coordinate."""
    if frame_visibilities is not None and joint_idx < len(frame_visibilities):
        raw = float(frame_visibilities[joint_idx])
    elif len(point) >= 4:
        raw = float(point[3])
    else:
        return 1.0
    if not math.isfinite(raw):
        return 0.0
    return max(0.0, min(1.0, raw))


def smooth_landmark_sequence(
    landmarks_seq: Sequence[Sequence[Sequence[float]]],
    *,
    visibilities: Sequence[Sequence[float]] | None = None,
    fps: float = 30.0,
    config: KinematicsSmoothingConfig | None = None,
) -> list[list[tuple[float, float, float]]]:
    """Visibility-gate and temporally One-Euro smooth `(T, 33, 3)` 3D landmarks."""
    if not landmarks_seq:
        return []

    cfg = config or KinematicsSmoothingConfig()
    num_frames = len(landmarks_seq)
    if num_frames == 1 or not cfg.enabled:
        return [
            [
                (
                    float(pt[0]) if math.isfinite(float(pt[0])) else 0.0,
                    float(pt[1]) if math.isfinite(float(pt[1])) else 0.0,
                    float(pt[2]) if math.isfinite(float(pt[2])) else 0.0,
                )
                for pt in frame[:33]
            ]
            for frame in landmarks_seq
        ]

    dt = 1.0 / max(1.0, float(fps))
    min_vis = max(0.0, min(cfg.visibility_threshold - 1e-4, float(cfg.min_visibility_blend)))
    vis_thresh = max(min_vis + 1e-4, float(cfg.visibility_threshold))
    max_z_step = max(0.01, float(cfg.max_z_step_m))

    # Pre-pass: seed each joint with its first finite, sufficiently visible sample.
    last_good: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0) for _ in range(33)]
    for joint_idx in range(33):
        fallback_finite: tuple[float, float, float] | None = None
        for t in range(num_frames):
            frame = landmarks_seq[t]
            if joint_idx >= len(frame):
                continue
            pt = frame[joint_idx]
            x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                continue
            if fallback_finite is None:
                fallback_finite = (x, y, z)
            frame_vis = visibilities[t] if (visibilities is not None and t < len(visibilities)) else None
            vis = _resolve_point_visibility(pt, frame_vis, joint_idx)
            if vis >= min_vis:
                last_good[joint_idx] = (x, y, z)
                break
        else:
            if fallback_finite is not None:
                last_good[joint_idx] = fallback_finite

    filters: list[tuple[_OneEuroScalarFilter, _OneEuroScalarFilter, _OneEuroScalarFilter]] = [
        (
            _OneEuroScalarFilter(cfg.one_euro_min_cutoff_xy, cfg.one_euro_beta_xy, cfg.one_euro_d_cutoff),
            _OneEuroScalarFilter(cfg.one_euro_min_cutoff_xy, cfg.one_euro_beta_xy, cfg.one_euro_d_cutoff),
            _OneEuroScalarFilter(cfg.one_euro_min_cutoff_z, cfg.one_euro_beta_z, cfg.one_euro_d_cutoff),
        )
        for _ in range(33)
    ]

    prev_z: list[float | None] = [None] * 33
    smoothed_frames: list[list[tuple[float, float, float]]] = []

    for t in range(num_frames):
        frame = landmarks_seq[t]
        if len(frame) < 33:
            raise ValueError(f"Expected 33 landmarks at frame {t}, got {len(frame)}")
        frame_vis = visibilities[t] if (visibilities is not None and t < len(visibilities)) else None

        out_frame: list[tuple[float, float, float]] = []
        for joint_idx in range(33):
            pt = frame[joint_idx]
            rx, ry, rz = float(pt[0]), float(pt[1]), float(pt[2])
            vis = _resolve_point_visibility(pt, frame_vis, joint_idx)
            finite = math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz)

            gx, gy, gz = last_good[joint_idx]
            if not finite or vis < min_vis:
                cx, cy, cz = gx, gy, gz
            elif vis < vis_thresh:
                alpha = ((vis - min_vis) / (vis_thresh - min_vis)) ** 2
                cx = gx + alpha * (rx - gx)
                cy = gy + alpha * (ry - gy)
                cz = gz + alpha * (rz - gz)
                last_good[joint_idx] = (cx, cy, cz)
            else:
                cx, cy, cz = rx, ry, rz
                last_good[joint_idx] = (cx, cy, cz)

            # Guard against single-frame monocular depth spikes before One-Euro filtering.
            pz = prev_z[joint_idx]
            if t > 0 and pz is not None:
                dz = cz - pz
                if dz > max_z_step:
                    cz = pz + max_z_step
                elif dz < -max_z_step:
                    cz = pz - max_z_step

            fx, fy, fz = filters[joint_idx]
            sx = fx.filter(cx, dt)
            sy = fy.filter(cy, dt)
            sz = fz.filter(cz, dt)
            prev_z[joint_idx] = sz
            out_frame.append((sx, sy, sz))

        smoothed_frames.append(out_frame)

    return smoothed_frames


class SkeletonKinematics:
    """Stateless & lightweight solver mapping 33 landmarks -> 13 named QtQuick3D rig joints."""

    def __init__(
        self,
        torso_height_cm: float = _DEFAULT_TORSO_HEIGHT_CM,
        smoothing_config: KinematicsSmoothingConfig | None = None,
    ) -> None:
        self.torso_height_cm = float(torso_height_cm)
        self.smoothing_config = smoothing_config or KinematicsSmoothingConfig()

    def landmarks_frame_to_pose(self, landmarks_33x3: Sequence[Sequence[float]]) -> PoseFrame:
        """Convert one `(33, 3)` landmark frame into root translation and local joint quaternions."""
        if len(landmarks_33x3) < 33:
            raise ValueError(f"Expected 33 landmarks, got {len(landmarks_33x3)}")

        raw_pts = tuple(
            (
                float(p[0]) if math.isfinite(float(p[0])) else 0.0,
                float(p[1]) if math.isfinite(float(p[1])) else 0.0,
                float(p[2]) if math.isfinite(float(p[2])) else 0.0,
            )
            for p in landmarks_33x3[:33]
        )
        pts = [_to_studio_vector(p) for p in raw_pts]

        hip_center = (pts[LEFT_HIP] + pts[RIGHT_HIP]) * 0.5
        shoulder_center = (pts[LEFT_SHOULDER] + pts[RIGHT_SHOULDER]) * 0.5
        torso_vec = shoulder_center - hip_center
        torso_len = torso_vec.length()
        scale_cm = self.torso_height_cm / torso_len if torso_len > 1e-4 else 100.0

        # Keep feet cleanly grounded relative to a standing hip height while preserving bounce/sway
        lowest_ankle_y = min(pts[LEFT_ANKLE].y(), pts[RIGHT_ANKLE].y())
        pelvis_height_cm = (hip_center.y() - lowest_ankle_y) * scale_cm
        if pelvis_height_cm < 30.0 or pelvis_height_cm > 130.0:
            pelvis_height_cm = _BASE_HIPS_HEIGHT_CM
        root_pos = (
            hip_center.x() * scale_cm,
            pelvis_height_cm + 5.0,
            hip_center.z() * scale_cm,
        )

        pelvis_left = pts[LEFT_HIP] - pts[RIGHT_HIP]
        shoulder_left = pts[LEFT_SHOULDER] - pts[RIGHT_SHOULDER]

        hips_world = _orthonormal_frame(torso_vec, pelvis_left)
        spine_mid_up = _safe_normalized((torso_vec * 0.65) + QVector3D(0.0, 0.35 * max(torso_len, 0.2), 0.0), _REST_UP)
        spine_world = _orthonormal_frame(spine_mid_up, (pelvis_left + shoulder_left) * 0.5)
        chest_world = _orthonormal_frame(torso_vec, shoulder_left)

        ear_mid = (pts[LEFT_EAR] + pts[RIGHT_EAR]) * 0.5
        head_center = (pts[NOSE] + ear_mid) * 0.5
        neck_vec = head_center - shoulder_center
        head_left = pts[LEFT_EAR] - pts[RIGHT_EAR]
        neck_world = _orthonormal_frame(neck_vec, (shoulder_left + head_left) * 0.5)
        head_world = _orthonormal_frame(neck_vec, head_left)

        # Arms & legs rest-down in QML rig -> swing parent_world -> world segment
        l_upper_dir = _safe_normalized(pts[LEFT_ELBOW] - pts[LEFT_SHOULDER], _REST_DOWN)
        l_lower_dir = _safe_normalized(pts[LEFT_WRIST] - pts[LEFT_ELBOW], l_upper_dir)
        r_upper_dir = _safe_normalized(pts[RIGHT_ELBOW] - pts[RIGHT_SHOULDER], _REST_DOWN)
        r_lower_dir = _safe_normalized(pts[RIGHT_WRIST] - pts[RIGHT_ELBOW], r_upper_dir)

        l_thigh_dir = _safe_normalized(pts[LEFT_KNEE] - pts[LEFT_HIP], _REST_DOWN)
        l_shin_dir = _safe_normalized(pts[LEFT_ANKLE] - pts[LEFT_KNEE], l_thigh_dir)
        r_thigh_dir = _safe_normalized(pts[RIGHT_KNEE] - pts[RIGHT_HIP], _REST_DOWN)
        r_shin_dir = _safe_normalized(pts[RIGHT_ANKLE] - pts[RIGHT_KNEE], r_thigh_dir)

        l_upper_world = QQuaternion.rotationTo(_REST_DOWN, l_upper_dir)
        l_lower_world = QQuaternion.rotationTo(_REST_DOWN, l_lower_dir)
        r_upper_world = QQuaternion.rotationTo(_REST_DOWN, r_upper_dir)
        r_lower_world = QQuaternion.rotationTo(_REST_DOWN, r_lower_dir)

        l_thigh_world = QQuaternion.rotationTo(_REST_DOWN, l_thigh_dir)
        l_shin_world = QQuaternion.rotationTo(_REST_DOWN, l_shin_dir)
        r_thigh_world = QQuaternion.rotationTo(_REST_DOWN, r_thigh_dir)
        r_shin_world = QQuaternion.rotationTo(_REST_DOWN, r_shin_dir)

        rotations: dict[str, QQuaternion] = {
            "Hips": _clamp_swing(hips_world),
            "Spine": _clamp_swing(hips_world.inverted() * spine_world),
            "Chest": _clamp_swing(spine_world.inverted() * chest_world),
            "Neck": _clamp_swing(chest_world.inverted() * neck_world),
            "Head": _clamp_swing(neck_world.inverted() * head_world),
            "LeftUpperArm": _clamp_swing(chest_world.inverted() * l_upper_world),
            "LeftLowerArm": _clamp_swing(l_upper_world.inverted() * l_lower_world),
            "RightUpperArm": _clamp_swing(chest_world.inverted() * r_upper_world),
            "RightLowerArm": _clamp_swing(r_upper_world.inverted() * r_lower_world),
            "LeftThigh": _clamp_swing(hips_world.inverted() * l_thigh_world),
            "LeftShin": _clamp_swing(l_thigh_world.inverted() * l_shin_world),
            "RightThigh": _clamp_swing(hips_world.inverted() * r_thigh_world),
            "RightShin": _clamp_swing(r_thigh_world.inverted() * r_shin_world),
        }

        return PoseFrame(
            root_position=root_pos,
            joint_rotations=rotations,
            landmarks_3d=raw_pts,
        )

    def landmarks_sequence_to_kinematics(
        self,
        landmarks_seq: Sequence[Sequence[Sequence[float]]],
        fps: float = 30.0,
        dance_label: str = "unknown",
        source_name: str = "",
        confidence_scores: dict[str, float] | None = None,
        movement_tags: tuple[str, ...] = (),
        *,
        visibilities: Sequence[Sequence[float]] | None = None,
        smooth: bool = True,
        smoothing_config: KinematicsSmoothingConfig | None = None,
    ) -> KinematicsSequence:
        """Convert a `(T, 33, 3)` pose sequence into raw & smoothed `KinematicsSequence`."""
        cfg = smoothing_config or self.smoothing_config
        raw_pose_frames = [self.landmarks_frame_to_pose(frame) for frame in landmarks_seq]

        if len(landmarks_seq) > 1 and cfg.enabled:
            smoothed_landmarks = smooth_landmark_sequence(
                landmarks_seq,
                visibilities=visibilities,
                fps=fps,
                config=cfg,
            )
            raw_smooth_frames = [self.landmarks_frame_to_pose(frame) for frame in smoothed_landmarks]

            dt = 1.0 / max(1.0, float(fps))
            root_fx = _OneEuroScalarFilter(cfg.root_min_cutoff_xy, cfg.root_beta, cfg.one_euro_d_cutoff)
            root_fy = _OneEuroScalarFilter(cfg.root_min_cutoff_xy, cfg.root_beta, cfg.one_euro_d_cutoff)
            root_fz = _OneEuroScalarFilter(cfg.root_min_cutoff_z, cfg.root_beta, cfg.one_euro_d_cutoff)
            rot_alpha = max(0.05, min(1.0, float(cfg.rotation_slerp_alpha)))

            smoothed_pose_frames: list[PoseFrame] = []
            prev_rotations: dict[str, QQuaternion] | None = None
            for frame in raw_smooth_frames:
                rx, ry, rz = frame.root_position
                smooth_root = (
                    root_fx.filter(rx, dt),
                    root_fy.filter(ry, dt),
                    root_fz.filter(rz, dt),
                )

                if prev_rotations is None:
                    smooth_rots = {
                        joint: _clamp_swing(frame.joint_rotations.get(joint, QQuaternion()))
                        for joint in JOINT_NAMES
                    }
                else:
                    smooth_rots = {}
                    for joint in JOINT_NAMES:
                        prev_q = prev_rotations[joint]
                        curr_q = frame.joint_rotations.get(joint, QQuaternion())
                        smooth_rots[joint] = _slerp_shortest(prev_q, curr_q, rot_alpha)

                prev_rotations = smooth_rots
                smoothed_pose_frames.append(
                    PoseFrame(
                        root_position=smooth_root,
                        joint_rotations=smooth_rots,
                        landmarks_3d=frame.landmarks_3d,
                    )
                )
        else:
            smoothed_pose_frames = list(raw_pose_frames)

        primary_frames = (
            smoothed_pose_frames
            if (smooth and cfg.enabled and len(landmarks_seq) > 1)
            else list(raw_pose_frames)
        )

        return KinematicsSequence(
            frames=primary_frames,
            fps=float(fps),
            dance_label=dance_label,
            source_name=source_name,
            confidence_scores=dict(confidence_scores or {}),
            movement_tags=tuple(movement_tags),
            raw_frames=raw_pose_frames,
            smoothed_frames=smoothed_pose_frames,
        )

    def load_csv_to_kinematics(
        self,
        csv_path: Path | str,
        *,
        default_fps: float = 30.0,
        smooth: bool = True,
        smoothing_config: KinematicsSmoothingConfig | None = None,
        confidence_scores: dict[str, float] | None = None,
        movement_tags: tuple[str, ...] = (),
    ) -> tuple[LoadedPoseCSV, KinematicsSequence]:
        """Parse an exported pose CSV and convert it into a smoothed `KinematicsSequence`."""
        loaded = load_pose_csv(csv_path, default_fps=default_fps)
        sequence = self.landmarks_sequence_to_kinematics(
            landmarks_seq=loaded.landmarks_world,
            fps=loaded.fps,
            dance_label=loaded.dance_label,
            source_name=loaded.csv_path.name,
            confidence_scores=confidence_scores,
            movement_tags=movement_tags,
            visibilities=loaded.visibilities,
            smooth=smooth,
            smoothing_config=smoothing_config,
        )
        return loaded, sequence

    @staticmethod
    def generate_sample_dance_landmarks(
        dance_style: str,
        num_frames: int = 120,
        fps: float = 30.0,
    ) -> list[list[tuple[float, float, float]]]:
        """Generate smooth synthetic `(T, 33, 3)` MediaPipe world landmarks for studio previewing."""
        style = dance_style.strip().lower()
        frames: list[list[tuple[float, float, float]]] = []

        for idx in range(max(1, num_frames)):
            t = idx / max(fps, 1.0)
            pts = [[0.0, 0.0, 0.0] for _ in range(33)]

            # Base neutral standing coordinates in MediaPipe world space (Y-down, meters)
            hip_x = 0.0
            hip_y = 0.0
            hip_z = 0.0
            torso_lean_z = 0.0
            torso_twist = 0.0
            shoulder_shimmer_y = 0.0
            head_nod_y = 0.0
            head_turn_x = 0.0

            l_knee_fwd = 0.03
            r_knee_fwd = 0.03
            l_foot_lift = 0.0
            r_foot_lift = 0.0

            l_elbow_pos = [0.26, -0.20, -0.06]
            r_elbow_pos = [-0.26, -0.20, -0.06]
            l_wrist_pos = [0.24, 0.04, -0.14]
            r_wrist_pos = [-0.24, 0.04, -0.14]

            if style == "ahidous":
                # Collective Amazigh shoulder shimmer, gentle lateral sway, rhythmic clapping forearms
                beat = 2.0 * math.pi * 1.6 * t
                shimmer = 2.0 * math.pi * 4.8 * t
                hip_x = 0.07 * math.sin(beat)
                hip_y = 0.025 * abs(math.sin(beat))
                torso_twist = 0.08 * math.sin(beat)
                shoulder_shimmer_y = 0.022 * math.sin(shimmer)
                clap = 0.5 + 0.5 * math.sin(beat * 2.0)
                l_elbow_pos = [0.25, -0.22 + 0.02 * math.sin(beat), -0.10]
                r_elbow_pos = [-0.25, -0.22 - 0.02 * math.sin(beat), -0.10]
                l_wrist_pos = [0.06 + 0.14 * clap, -0.27, -0.27]
                r_wrist_pos = [-0.06 - 0.14 * clap, -0.27, -0.27]
                l_knee_fwd = 0.06 + 0.03 * math.sin(beat)
                r_knee_fwd = 0.06 - 0.03 * math.sin(beat)
                l_foot_lift = max(0.0, 0.05 * math.sin(beat))
                r_foot_lift = max(0.0, -0.05 * math.sin(beat))

            elif style == "gnawa":
                # Grounded trance dip, torso forward inclination, rhythmic karkabou hand arcs & head swing
                beat = 2.0 * math.pi * 1.45 * t
                dip = 0.5 + 0.5 * math.sin(beat * 2.0)
                hip_x = 0.05 * math.sin(beat)
                hip_y = 0.065 * dip
                torso_lean_z = -0.08 - 0.04 * dip
                torso_twist = 0.12 * math.sin(beat)
                head_nod_y = 0.04 * math.sin(beat * 2.0 + 0.4)
                head_turn_x = 0.04 * math.sin(beat)
                l_elbow_pos = [0.27, -0.18 + 0.04 * math.sin(beat), -0.14]
                r_elbow_pos = [-0.27, -0.18 - 0.04 * math.sin(beat), -0.14]
                l_wrist_pos = [0.19, -0.26 + 0.09 * math.sin(beat * 2.0), -0.32]
                r_wrist_pos = [-0.19, -0.26 - 0.09 * math.sin(beat * 2.0), -0.32]
                l_knee_fwd = 0.14 + 0.06 * dip
                r_knee_fwd = 0.14 + 0.06 * dip
                l_foot_lift = max(0.0, 0.08 * math.sin(beat))
                r_foot_lift = max(0.0, -0.08 * math.sin(beat))

            elif style == "reggada":
                # Energetic eastern warrior dance: sharp rapid shoulder vibrations + strong knee stomp
                stomp = 2.0 * math.pi * 2.1 * t
                vib = 2.0 * math.pi * 6.5 * t
                hip_x = 0.035 * math.sin(stomp)
                hip_y = 0.045 * (0.5 + 0.5 * math.cos(stomp * 2.0))
                shoulder_shimmer_y = 0.036 * math.sin(vib)
                torso_lean_z = -0.05
                torso_twist = 0.10 * math.sin(stomp)
                l_elbow_pos = [0.32, -0.33 + 0.025 * math.sin(vib), -0.12]
                r_elbow_pos = [-0.32, -0.33 - 0.025 * math.sin(vib), -0.12]
                l_wrist_pos = [0.24, -0.52 + 0.03 * math.cos(vib), -0.18]
                r_wrist_pos = [-0.24, -0.52 - 0.03 * math.cos(vib), -0.18]
                l_knee_fwd = 0.11 + 0.10 * max(0.0, math.sin(stomp))
                r_knee_fwd = 0.11 + 0.10 * max(0.0, -math.sin(stomp))
                l_foot_lift = max(0.0, 0.14 * math.sin(stomp))
                r_foot_lift = max(0.0, -0.14 * math.sin(stomp))

            else:
                # Subtle idle stance breathing + slight weight shift
                breath = 2.0 * math.pi * 0.35 * t
                hip_x = 0.012 * math.sin(breath)
                shoulder_shimmer_y = 0.005 * math.sin(breath * 2.0)
                l_elbow_pos = [0.24, -0.18, -0.04]
                r_elbow_pos = [-0.24, -0.18, -0.04]
                l_wrist_pos = [0.22, 0.06, -0.09]
                r_wrist_pos = [-0.22, 0.06, -0.09]

            # Hips (left=+x, right=-x)
            pts[LEFT_HIP] = [hip_x + 0.11, hip_y, hip_z + 0.02 * torso_twist]
            pts[RIGHT_HIP] = [hip_x - 0.11, hip_y, hip_z - 0.02 * torso_twist]

            # Shoulders
            pts[LEFT_SHOULDER] = [
                hip_x + 0.19,
                hip_y - 0.50 + shoulder_shimmer_y,
                hip_z + torso_lean_z + 0.10 * torso_twist,
            ]
            pts[RIGHT_SHOULDER] = [
                hip_x - 0.19,
                hip_y - 0.50 - shoulder_shimmer_y,
                hip_z + torso_lean_z - 0.10 * torso_twist,
            ]

            # Head & facial landmarks
            head_x = hip_x + head_turn_x
            head_y = hip_y - 0.72 + head_nod_y
            head_z = hip_z + torso_lean_z - 0.04
            pts[NOSE] = [head_x, head_y, head_z - 0.08]
            pts[LEFT_EYE] = [head_x + 0.03, head_y - 0.03, head_z - 0.06]
            pts[RIGHT_EYE] = [head_x - 0.03, head_y - 0.03, head_z - 0.06]
            pts[LEFT_EAR] = [head_x + 0.075, head_y - 0.01, head_z + 0.01]
            pts[RIGHT_EAR] = [head_x - 0.075, head_y - 0.01, head_z + 0.01]
            pts[MOUTH_LEFT] = [head_x + 0.025, head_y + 0.03, head_z - 0.06]
            pts[MOUTH_RIGHT] = [head_x - 0.025, head_y + 0.03, head_z - 0.06]

            # Arms
            pts[LEFT_ELBOW] = [hip_x + l_elbow_pos[0], hip_y + l_elbow_pos[1], hip_z + l_elbow_pos[2]]
            pts[RIGHT_ELBOW] = [hip_x + r_elbow_pos[0], hip_y + r_elbow_pos[1], hip_z + r_elbow_pos[2]]
            pts[LEFT_WRIST] = [hip_x + l_wrist_pos[0], hip_y + l_wrist_pos[1], hip_z + l_wrist_pos[2]]
            pts[RIGHT_WRIST] = [hip_x + r_wrist_pos[0], hip_y + r_wrist_pos[1], hip_z + r_wrist_pos[2]]
            pts[LEFT_INDEX] = [pts[LEFT_WRIST][0] + 0.01, pts[LEFT_WRIST][1] + 0.04, pts[LEFT_WRIST][2] - 0.04]
            pts[RIGHT_INDEX] = [pts[RIGHT_WRIST][0] - 0.01, pts[RIGHT_WRIST][1] + 0.04, pts[RIGHT_WRIST][2] - 0.04]

            # Legs
            pts[LEFT_KNEE] = [hip_x + 0.12, hip_y + 0.42 - 0.45 * l_foot_lift, hip_z - l_knee_fwd]
            pts[RIGHT_KNEE] = [hip_x - 0.12, hip_y + 0.42 - 0.45 * r_foot_lift, hip_z - r_knee_fwd]
            pts[LEFT_ANKLE] = [hip_x + 0.12, 0.86 - l_foot_lift, hip_z + 0.02]
            pts[RIGHT_ANKLE] = [hip_x - 0.12, 0.86 - r_foot_lift, hip_z + 0.02]
            pts[LEFT_HEEL] = [pts[LEFT_ANKLE][0], pts[LEFT_ANKLE][1] + 0.03, pts[LEFT_ANKLE][2] + 0.05]
            pts[RIGHT_HEEL] = [pts[RIGHT_ANKLE][0], pts[RIGHT_ANKLE][1] + 0.03, pts[RIGHT_ANKLE][2] + 0.05]
            pts[LEFT_FOOT_INDEX] = [pts[LEFT_ANKLE][0], pts[LEFT_ANKLE][1] + 0.03, pts[LEFT_ANKLE][2] - 0.11]
            pts[RIGHT_FOOT_INDEX] = [pts[RIGHT_ANKLE][0], pts[RIGHT_ANKLE][1] + 0.03, pts[RIGHT_ANKLE][2] - 0.11]

            frames.append([(float(p[0]), float(p[1]), float(p[2])) for p in pts])

        return frames

    def generate_sample_sequence(
        self,
        dance_style: str,
        num_frames: int = 120,
        fps: float = 30.0,
    ) -> KinematicsSequence:
        """Build a full `KinematicsSequence` with demo classification metadata."""
        style = dance_style.strip().lower()
        landmarks = self.generate_sample_dance_landmarks(style, num_frames=num_frames, fps=fps)

        metadata: dict[str, tuple[dict[str, float], tuple[str, ...], str]] = {
            "ahidous": (
                {"ahidous": 0.94, "gnawa": 0.03, "reggada": 0.03},
                ("Shoulder Shimmer", "Synchronized Clap", "Lateral Group Sway"),
                "Ahidous (Demo)",
            ),
            "gnawa": (
                {"ahidous": 0.04, "gnawa": 0.92, "reggada": 0.04},
                ("Grounded Knee Dip", "Karkabou Forearm Pulse", "Rhythmic Head Swing"),
                "Gnawa (Demo)",
            ),
            "reggada": (
                {"ahidous": 0.05, "gnawa": 0.03, "reggada": 0.92},
                ("Rapid Shoulder Pulse", "Earth Stomp Cadence", "Raised Warrior Elbows"),
                "Reggada (Demo)",
            ),
        }

        scores, tags, source_name = metadata.get(
            style,
            (
                {"ahidous": 0.34, "gnawa": 0.33, "reggada": 0.33},
                ("Neutral Stance", "Breathing Idle"),
                "Idle Stance",
            ),
        )
        return self.landmarks_sequence_to_kinematics(
            landmarks_seq=landmarks,
            fps=fps,
            dance_label=style if style in {"ahidous", "gnawa", "reggada"} else "idle",
            source_name=source_name,
            confidence_scores=scores,
            movement_tags=tags,
            smooth=False,
        )


__all__ = [
    "JOINT_NAMES",
    "KinematicsSequence",
    "KinematicsSmoothingConfig",
    "LoadedPoseCSV",
    "POSE_SKELETON_EDGES",
    "PoseFrame",
    "SkeletonKinematics",
    "blend_pose_frames",
    "load_pose_csv",
    "smooth_landmark_sequence",
]
