"""Biovision Hierarchy (.bvh) skeleton definition, smoothing, Euler solver, and exporter."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from core.blender_retarget import (
    BlenderLaunchConfig,
    build_blender_cli_command,
    find_blender_executable,
    launch_blender_retarget,
)

DEFAULT_BVH_EXPORT_DIR = Path("exports/bvh")

# Exact 13-joint hierarchy matching core/skeleton_kinematics.py & ui/qml/CharacterScene.qml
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

# MediaPipe 33-landmark indices
NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

_BASE_HIPS_HEIGHT_CM = 92.0
_DEFAULT_TORSO_HEIGHT_CM = 52.0
_REST_UP = (0.0, 1.0, 0.0)
_REST_DOWN = (0.0, -1.0, 0.0)

_ROTATION_CHANNELS: dict[str, tuple[str, str, str]] = {
    "ZXY": ("Zrotation", "Xrotation", "Yrotation"),
    "XYZ": ("Xrotation", "Yrotation", "Zrotation"),
    "YXZ": ("Yrotation", "Xrotation", "Zrotation"),
}

# Tree structure: joint -> (base offset in cm, tuple of children, optional End Site offset in cm)
_SKELETON_TREE: dict[str, tuple[tuple[float, float, float], tuple[str, ...], tuple[float, float, float] | None]] = {
    "Hips": ((0.0, 0.0, 0.0), ("Spine", "LeftThigh", "RightThigh"), None),
    "Spine": ((0.0, 18.0, 0.0), ("Chest",), None),
    "Chest": ((0.0, 22.0, 0.0), ("Neck", "LeftUpperArm", "RightUpperArm"), None),
    "Neck": ((0.0, 12.0, 0.0), ("Head",), None),
    "Head": ((0.0, 10.0, 0.0), (), (0.0, 16.0, 0.0)),
    "LeftUpperArm": ((19.0, 10.0, 0.0), ("LeftLowerArm",), None),
    "LeftLowerArm": ((0.0, -28.0, 0.0), (), (0.0, -25.0, 0.0)),
    "RightUpperArm": ((-19.0, 10.0, 0.0), ("RightLowerArm",), None),
    "RightLowerArm": ((0.0, -28.0, 0.0), (), (0.0, -25.0, 0.0)),
    "LeftThigh": ((11.0, -4.0, 0.0), ("LeftShin",), None),
    "LeftShin": ((0.0, -43.0, 0.0), (), (0.0, -42.0, 0.0)),
    "RightThigh": ((-11.0, -4.0, 0.0), ("RightShin",), None),
    "RightShin": ((0.0, -43.0, 0.0), (), (0.0, -42.0, 0.0)),
}


@dataclass(frozen=True)
class BVHExportConfig:
    """Export parameters for converting 3D pose landmarks into .bvh motion files."""

    fps: float = 30.0
    scale_cm: float = 100.0
    rotation_order: str = "ZXY"
    root_joint_name: str = "Hips"
    smooth_method: str = "savgol"
    smooth_window: int = 7
    smooth_polyorder: int = 2
    gaussian_sigma: float = 1.2
    torso_height_cm: float = _DEFAULT_TORSO_HEIGHT_CM


@dataclass(frozen=True)
class BVHExportResult:
    """Summary of a completed .bvh animation export."""

    output_bvh_path: Path
    frame_count: int
    frame_time: float
    joint_count: int


# ---------------------------------------------------------------------------
# Pure-Python 3D vector, quaternion & Euler helpers (Qt-free)
# ---------------------------------------------------------------------------

def _to_studio_vec(point: Sequence[Any]) -> tuple[float, float, float]:
    """Convert MediaPipe world coordinates (Y-down) to studio Y-up (+Z front, +X left)."""
    return (float(point[0]), -float(point[1]), -float(point[2]))


def _v_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_len_sq(a: tuple[float, float, float]) -> float:
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]


def _v_len(a: tuple[float, float, float]) -> float:
    return math.sqrt(_v_len_sq(a))


def _v_norm(a: tuple[float, float, float], fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    lsq = _v_len_sq(a)
    if lsq < 1e-8:
        return fallback
    inv = 1.0 / math.sqrt(lsq)
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def _q_norm(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    lsq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]
    if lsq < 1e-10:
        return (1.0, 0.0, 0.0, 0.0)
    inv = 1.0 / math.sqrt(lsq)
    return (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv)


def _q_conj(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (q[0], -q[1], -q[2], -q[3])


def _q_mul(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _q_dot(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]


def _basis_to_quat(
    x_axis: tuple[float, float, float],
    y_axis: tuple[float, float, float],
    z_axis: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    """Convert right-handed 3x3 basis columns (X, Y, Z) into a unit (w, x, y, z) quaternion."""
    m00, m01, m02 = x_axis[0], y_axis[0], z_axis[0]
    m10, m11, m12 = x_axis[1], y_axis[1], z_axis[1]
    m20, m21, m22 = x_axis[2], y_axis[2], z_axis[2]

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
    return _q_norm((qw, qx, qy, qz))


def _orthonormal_frame(
    up_vec: tuple[float, float, float],
    left_hint: tuple[float, float, float],
    fallback_up: tuple[float, float, float] = _REST_UP,
) -> tuple[float, float, float, float]:
    """Construct a world rotation quaternion matching core/skeleton_kinematics.py."""
    y_axis = _v_norm(up_vec, fallback_up)
    z_axis = _v_cross(left_hint, y_axis)
    if _v_len_sq(z_axis) < 1e-7:
        z_axis = (0.0, 0.0, 1.0)
    else:
        z_axis = _v_norm(z_axis, (0.0, 0.0, 1.0))
    x_axis = _v_norm(_v_cross(y_axis, z_axis), (1.0, 0.0, 0.0))
    z_axis = _v_norm(_v_cross(x_axis, y_axis), (0.0, 0.0, 1.0))
    return _basis_to_quat(x_axis, y_axis, z_axis)


def _rotation_between(
    v_from: tuple[float, float, float],
    v_to: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    """Shortest-arc unit quaternion rotating v_from onto v_to."""
    a = _v_norm(v_from, _REST_DOWN)
    b = _v_norm(v_to, _REST_DOWN)
    dot = max(-1.0, min(1.0, _v_dot(a, b)))
    if dot > 0.999999:
        return (1.0, 0.0, 0.0, 0.0)
    if dot < -0.999999:
        axis = _v_cross((1.0, 0.0, 0.0), a)
        if _v_len_sq(axis) < 1e-6:
            axis = _v_cross((0.0, 0.0, 1.0), a)
        axis = _v_norm(axis, (0.0, 0.0, 1.0))
        return (0.0, axis[0], axis[1], axis[2])
    s = math.sqrt((1.0 + dot) * 2.0)
    inv_s = 1.0 / s
    c = _v_cross(a, b)
    return _q_norm((0.5 * s, c[0] * inv_s, c[1] * inv_s, c[2] * inv_s))


def _quat_to_matrix(
    q: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Convert unit quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    w, x, y, z = _q_norm(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def _clamp_unit(val: float) -> float:
    return max(-1.0, min(1.0, val))


def _quat_to_euler_deg(
    q: tuple[float, float, float, float],
    order: str = "ZXY",
) -> tuple[float, float, float]:
    """Extract intrinsic Euler angles in degrees matching the BVH channel order."""
    r = _quat_to_matrix(q)
    order_upper = order.upper()

    if order_upper == "ZXY":
        # R = Rz(z) @ Rx(x) @ Ry(y)
        sx = _clamp_unit(r[2][1])
        rx = math.asin(sx)
        if abs(sx) < 0.99999:
            rz = math.atan2(-r[0][1], r[1][1])
            ry = math.atan2(-r[2][0], r[2][2])
        else:
            rz = math.atan2(r[1][0], r[0][0])
            ry = 0.0
        return (math.degrees(rz), math.degrees(rx), math.degrees(ry))

    if order_upper == "XYZ":
        # R = Rx(x) @ Ry(y) @ Rz(z)
        sy = _clamp_unit(r[0][2])
        ry = math.asin(sy)
        if abs(sy) < 0.99999:
            rx = math.atan2(-r[1][2], r[2][2])
            rz = math.atan2(-r[0][1], r[0][0])
        else:
            rx = math.atan2(r[2][1], r[1][1])
            rz = 0.0
        return (math.degrees(rx), math.degrees(ry), math.degrees(rz))

    if order_upper == "YXZ":
        # R = Ry(y) @ Rx(x) @ Rz(z)
        sx = _clamp_unit(-r[1][2])
        rx = math.asin(sx)
        if abs(sx) < 0.99999:
            ry = math.atan2(r[0][2], r[2][2])
            rz = math.atan2(r[1][0], r[1][1])
        else:
            ry = math.atan2(-r[2][0], r[0][0])
            rz = 0.0
        return (math.degrees(ry), math.degrees(rx), math.degrees(rz))

    raise ValueError(f"Unsupported BVH rotation order '{order}'. Supported orders: ZXY, XYZ, YXZ.")


def _unwrap_angle_series(series: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Unwrap degree triplets across time to prevent +/-360 deg discontinuities."""
    if len(series) <= 1:
        return series
    out: list[tuple[float, float, float]] = [series[0]]
    prev = list(series[0])
    for angles in series[1:]:
        curr = []
        for idx, angle in enumerate(angles):
            diff = angle - prev[idx]
            while diff > 180.0:
                angle -= 360.0
                diff -= 360.0
            while diff < -180.0:
                angle += 360.0
                diff += 360.0
            curr.append(angle)
        prev = curr
        out.append((curr[0], curr[1], curr[2]))
    return out


# ---------------------------------------------------------------------------
# Trajectory smoothing
# ---------------------------------------------------------------------------

def _moving_average_pure(
    seq: list[list[tuple[float, float, float]]],
    window: int,
) -> list[list[tuple[float, float, float]]]:
    """Pure-Python centered moving average along the temporal axis."""
    t_len = len(seq)
    if t_len < 3 or window <= 1:
        return seq
    radius = max(1, window // 2)
    smoothed: list[list[tuple[float, float, float]]] = []
    for t in range(t_len):
        lo = max(0, t - radius)
        hi = min(t_len, t + radius + 1)
        count = float(hi - lo)
        frame_pts: list[tuple[float, float, float]] = []
        for lm_idx in range(33):
            sx = sum(seq[k][lm_idx][0] for k in range(lo, hi)) / count
            sy = sum(seq[k][lm_idx][1] for k in range(lo, hi)) / count
            sz = sum(seq[k][lm_idx][2] for k in range(lo, hi)) / count
            frame_pts.append((sx, sy, sz))
        smoothed.append(frame_pts)
    return smoothed


def smooth_landmarks(
    landmarks_xyz: Any,
    method: str = "savgol",
    window: int = 7,
    polyorder: int = 2,
    sigma: float = 1.2,
) -> list[list[tuple[float, float, float]]]:
    """Smooth `(T, 33, 3)` 3D landmark trajectories along time using SciPy/NumPy when available."""
    raw_seq: list[list[tuple[float, float, float]]] = []
    for frame in landmarks_xyz:
        if len(frame) < 33:
            raise ValueError(f"Expected 33 landmarks per frame, got {len(frame)}")
        raw_seq.append([(float(p[0]), float(p[1]), float(p[2])) for p in frame[:33]])

    t_len = len(raw_seq)
    normalized_method = method.strip().lower()
    if t_len < 3 or normalized_method in {"none", "off"}:
        return raw_seq

    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        return _moving_average_pure(raw_seq, window)

    arr = np.asarray(raw_seq, dtype=np.float64)

    if normalized_method == "savgol":
        try:
            from scipy.signal import savgol_filter  # type: ignore[import-not-found]

            win = min(max(3, int(window)), t_len)
            if win % 2 == 0:
                win -= 1
            if win > polyorder and win >= 3:
                arr = savgol_filter(arr, window_length=win, polyorder=int(polyorder), axis=0, mode="interp")
                return [
                    [(float(p[0]), float(p[1]), float(p[2])) for p in frame]
                    for frame in arr
                ]
        except ImportError:
            pass
    elif normalized_method == "gaussian":
        try:
            from scipy.ndimage import gaussian_filter1d  # type: ignore[import-not-found]

            arr = gaussian_filter1d(arr, sigma=max(0.1, float(sigma)), axis=0, mode="nearest")
            return [
                [(float(p[0]), float(p[1]), float(p[2])) for p in frame]
                for frame in arr
            ]
        except ImportError:
            pass

    return _moving_average_pure(raw_seq, window)


# ---------------------------------------------------------------------------
# CSV loader with temporal gap interpolation
# ---------------------------------------------------------------------------

def _load_landmarks_from_csv(csv_path: Path) -> list[list[tuple[float, float, float]]]:
    """Load `(T, 33, 3)` world landmarks from an extracted CSV, interpolating `detected == 0` gaps."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    frames_map: dict[int, tuple[int, list[tuple[float, float, float]]]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV file: {path}")
        required = {"frame_idx", "detected", "landmark_id", "world_x", "world_y", "world_z"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV missing required columns {sorted(missing)}: {path}")

        for row in reader:
            f_idx = int(row["frame_idx"])
            lm_id = int(row["landmark_id"])
            if lm_id < 0 or lm_id >= 33:
                continue
            detected = int(float(row["detected"]))
            if f_idx not in frames_map:
                frames_map[f_idx] = (detected, [(0.0, 0.0, 0.0)] * 33)
            cur_det, pts = frames_map[f_idx]
            frames_map[f_idx] = (
                max(cur_det, detected),
                pts,
            )
            pts[lm_id] = (
                float(row["world_x"]),
                float(row["world_y"]),
                float(row["world_z"]),
            )

    if not frames_map:
        raise ValueError(f"No frames found in CSV: {path}")

    sorted_indices = sorted(frames_map.keys())
    valid_positions = [i for i, f_idx in enumerate(sorted_indices) if frames_map[f_idx][0] > 0]
    if not valid_positions:
        raise ValueError(f"CSV contains no detected pose frames (all detected == 0): {path}")

    # Fill/interpolate missing frames linearly along time
    seq: list[list[tuple[float, float, float]]] = [list(frames_map[f_idx][1]) for f_idx in sorted_indices]
    first_valid = valid_positions[0]
    last_valid = valid_positions[-1]

    for i in range(first_valid):
        seq[i] = list(seq[first_valid])
    for i in range(last_valid + 1, len(seq)):
        seq[i] = list(seq[last_valid])

    for v_idx in range(len(valid_positions) - 1):
        left = valid_positions[v_idx]
        right = valid_positions[v_idx + 1]
        span = right - left
        if span <= 1:
            continue
        for step in range(1, span):
            alpha = step / float(span)
            inv = 1.0 - alpha
            seq[left + step] = [
                (
                    seq[left][lm][0] * inv + seq[right][lm][0] * alpha,
                    seq[left][lm][1] * inv + seq[right][lm][1] * alpha,
                    seq[left][lm][2] * inv + seq[right][lm][2] * alpha,
                )
                for lm in range(33)
            ]

    return seq


# ---------------------------------------------------------------------------
# Hierarchy traversal & BVHExporter
# ---------------------------------------------------------------------------

def _iter_hierarchy_dfs(root_name: str = "Hips") -> list[str]:
    """Return joints in exact depth-first BVH hierarchy order."""
    order: list[str] = []

    def _visit(node: str) -> None:
        order.append(node)
        _, children, _ = _SKELETON_TREE[node]
        for child in children:
            _visit(child)

    _visit(root_name)
    return order


_DFS_JOINT_ORDER = _iter_hierarchy_dfs("Hips")


class BVHExporter:
    """Converts 33-landmark 3D sequences into hierarchical joint rotations and .bvh files."""

    def __init__(self, config: BVHExportConfig | None = None) -> None:
        """Initialize exporter settings with default BVH hierarchy options."""
        self.config = config or BVHExportConfig()
        order_upper = self.config.rotation_order.upper()
        if order_upper not in _ROTATION_CHANNELS:
            raise ValueError(
                f"Unsupported rotation_order '{self.config.rotation_order}'. "
                f"Choose from {tuple(_ROTATION_CHANNELS.keys())}."
            )

    def _compute_frame_kinematics(
        self,
        landmarks_33x3: Sequence[Sequence[float]],
    ) -> tuple[tuple[float, float, float], dict[str, tuple[float, float, float, float]]]:
        """Compute one frame's scaled root translation and local joint quaternions."""
        pts = [_to_studio_vec(p) for p in landmarks_33x3[:33]]

        hip_center = _v_scale(_v_add(pts[LEFT_HIP], pts[RIGHT_HIP]), 0.5)
        shoulder_center = _v_scale(_v_add(pts[LEFT_SHOULDER], pts[RIGHT_SHOULDER]), 0.5)
        torso_vec = _v_sub(shoulder_center, hip_center)
        torso_len = _v_len(torso_vec)

        unit_scale = float(self.config.scale_cm) / 100.0
        torso_target = float(self.config.torso_height_cm) * unit_scale
        pose_scale = torso_target / torso_len if torso_len > 1e-4 else float(self.config.scale_cm)

        lowest_ankle_y = min(pts[LEFT_ANKLE][1], pts[RIGHT_ANKLE][1])
        pelvis_height = (hip_center[1] - lowest_ankle_y) * pose_scale
        min_h = 30.0 * unit_scale
        max_h = 130.0 * unit_scale
        if pelvis_height < min_h or pelvis_height > max_h:
            pelvis_height = _BASE_HIPS_HEIGHT_CM * unit_scale

        root_pos = (
            hip_center[0] * pose_scale,
            pelvis_height + 5.0 * unit_scale,
            hip_center[2] * pose_scale,
        )

        pelvis_left = _v_sub(pts[LEFT_HIP], pts[RIGHT_HIP])
        shoulder_left = _v_sub(pts[LEFT_SHOULDER], pts[RIGHT_SHOULDER])

        hips_world = _orthonormal_frame(torso_vec, pelvis_left)
        spine_mid_up = _v_norm(
            _v_add(_v_scale(torso_vec, 0.65), (0.0, 0.35 * max(torso_len, 0.2), 0.0)),
            _REST_UP,
        )
        spine_world = _orthonormal_frame(spine_mid_up, _v_scale(_v_add(pelvis_left, shoulder_left), 0.5))
        chest_world = _orthonormal_frame(torso_vec, shoulder_left)

        ear_mid = _v_scale(_v_add(pts[LEFT_EAR], pts[RIGHT_EAR]), 0.5)
        head_center = _v_scale(_v_add(pts[NOSE], ear_mid), 0.5)
        neck_vec = _v_sub(head_center, shoulder_center)
        head_left = _v_sub(pts[LEFT_EAR], pts[RIGHT_EAR])
        neck_world = _orthonormal_frame(neck_vec, _v_scale(_v_add(shoulder_left, head_left), 0.5))
        head_world = _orthonormal_frame(neck_vec, head_left)

        l_upper_dir = _v_norm(_v_sub(pts[LEFT_ELBOW], pts[LEFT_SHOULDER]), _REST_DOWN)
        l_lower_dir = _v_norm(_v_sub(pts[LEFT_WRIST], pts[LEFT_ELBOW]), l_upper_dir)
        r_upper_dir = _v_norm(_v_sub(pts[RIGHT_ELBOW], pts[RIGHT_SHOULDER]), _REST_DOWN)
        r_lower_dir = _v_norm(_v_sub(pts[RIGHT_WRIST], pts[RIGHT_ELBOW]), r_upper_dir)

        l_thigh_dir = _v_norm(_v_sub(pts[LEFT_KNEE], pts[LEFT_HIP]), _REST_DOWN)
        l_shin_dir = _v_norm(_v_sub(pts[LEFT_ANKLE], pts[LEFT_KNEE]), l_thigh_dir)
        r_thigh_dir = _v_norm(_v_sub(pts[RIGHT_KNEE], pts[RIGHT_HIP]), _REST_DOWN)
        r_shin_dir = _v_norm(_v_sub(pts[RIGHT_ANKLE], pts[RIGHT_KNEE]), r_thigh_dir)

        l_upper_world = _rotation_between(_REST_DOWN, l_upper_dir)
        l_lower_world = _rotation_between(_REST_DOWN, l_lower_dir)
        r_upper_world = _rotation_between(_REST_DOWN, r_upper_dir)
        r_lower_world = _rotation_between(_REST_DOWN, r_lower_dir)

        l_thigh_world = _rotation_between(_REST_DOWN, l_thigh_dir)
        l_shin_world = _rotation_between(_REST_DOWN, l_shin_dir)
        r_thigh_world = _rotation_between(_REST_DOWN, r_thigh_dir)
        r_shin_world = _rotation_between(_REST_DOWN, r_shin_dir)

        local_quats: dict[str, tuple[float, float, float, float]] = {
            "Hips": _q_norm(hips_world),
            "Spine": _q_norm(_q_mul(_q_conj(hips_world), spine_world)),
            "Chest": _q_norm(_q_mul(_q_conj(spine_world), chest_world)),
            "Neck": _q_norm(_q_mul(_q_conj(chest_world), neck_world)),
            "Head": _q_norm(_q_mul(_q_conj(neck_world), head_world)),
            "LeftUpperArm": _q_norm(_q_mul(_q_conj(chest_world), l_upper_world)),
            "LeftLowerArm": _q_norm(_q_mul(_q_conj(l_upper_world), l_lower_world)),
            "RightUpperArm": _q_norm(_q_mul(_q_conj(chest_world), r_upper_world)),
            "RightLowerArm": _q_norm(_q_mul(_q_conj(r_upper_world), r_lower_world)),
            "LeftThigh": _q_norm(_q_mul(_q_conj(hips_world), l_thigh_world)),
            "LeftShin": _q_norm(_q_mul(_q_conj(l_thigh_world), l_shin_world)),
            "RightThigh": _q_norm(_q_mul(_q_conj(hips_world), r_thigh_world)),
            "RightShin": _q_norm(_q_mul(_q_conj(r_thigh_world), r_shin_world)),
        }
        return root_pos, local_quats

    def compute_joint_euler_angles(self, landmarks_xyz: Any) -> dict[str, Any]:
        """Smooth `(T, 33, 3)` landmarks and derive per-frame root positions & Euler rotations."""
        smoothed = smooth_landmarks(
            landmarks_xyz,
            method=self.config.smooth_method,
            window=self.config.smooth_window,
            polyorder=self.config.smooth_polyorder,
            sigma=self.config.gaussian_sigma,
        )
        if not smoothed:
            raise ValueError("Cannot export empty landmark sequence to BVH.")

        root_positions: list[tuple[float, float, float]] = []
        raw_eulers: dict[str, list[tuple[float, float, float]]] = {name: [] for name in JOINT_NAMES}
        prev_quats: dict[str, tuple[float, float, float, float]] = {}
        order = self.config.rotation_order.upper()

        for frame in smoothed:
            root_pos, local_quats = self._compute_frame_kinematics(frame)
            root_positions.append(root_pos)
            for name in JOINT_NAMES:
                q = local_quats[name]
                if name in prev_quats and _q_dot(prev_quats[name], q) < 0.0:
                    q = (-q[0], -q[1], -q[2], -q[3])
                prev_quats[name] = q
                raw_eulers[name].append(_quat_to_euler_deg(q, order=order))

        joint_rotations = {name: _unwrap_angle_series(vals) for name, vals in raw_eulers.items()}
        return {
            "root_positions": root_positions,
            "joint_rotations": joint_rotations,
        }

    def build_hierarchy_section(self) -> str:
        """Generate the BVH HIERARCHY block defining bone offsets and rotation channels."""
        rot_channels = " ".join(_ROTATION_CHANNELS[self.config.rotation_order.upper()])
        unit_scale = float(self.config.scale_cm) / 100.0
        lines: list[str] = ["HIERARCHY"]

        def _format_joint(joint_name: str, depth: int, is_root: bool = False) -> None:
            indent = "  " * depth
            inner = "  " * (depth + 1)
            offset_cm, children, end_site_cm = _SKELETON_TREE[joint_name]
            ox, oy, oz = (c * unit_scale for c in offset_cm)
            display_name = self.config.root_joint_name if is_root else joint_name
            keyword = "ROOT" if is_root else "JOINT"

            lines.append(f"{indent}{keyword} {display_name}")
            lines.append(f"{indent}{{")
            lines.append(f"{inner}OFFSET {ox:.4f} {oy:.4f} {oz:.4f}")
            if is_root:
                lines.append(
                    f"{inner}CHANNELS 6 Xposition Yposition Zposition {rot_channels}"
                )
            else:
                lines.append(f"{inner}CHANNELS 3 {rot_channels}")

            for child in children:
                _format_joint(child, depth + 1, is_root=False)

            if not children and end_site_cm is not None:
                ex, ey, ez = (c * unit_scale for c in end_site_cm)
                lines.append(f"{inner}End Site")
                lines.append(f"{inner}{{")
                lines.append(f"{inner}  OFFSET {ex:.4f} {ey:.4f} {ez:.4f}")
                lines.append(f"{inner}}}")

            lines.append(f"{indent}}}")

        _format_joint("Hips", 0, is_root=True)
        return "\n".join(lines)

    def build_motion_section(
        self,
        root_positions: Any,
        joint_rotations: dict[str, Any],
    ) -> str:
        """Format the BVH MOTION block with frame count, frame time, and channel values."""
        frame_count = len(root_positions)
        if frame_count == 0:
            raise ValueError("Cannot build BVH MOTION section with 0 frames.")

        fps = float(self.config.fps) if self.config.fps > 0 else 30.0
        frame_time = 1.0 / fps
        lines: list[str] = [
            "MOTION",
            f"Frames: {frame_count}",
            f"Frame Time: {frame_time:.6f}",
        ]

        for frame_idx in range(frame_count):
            rx, ry, rz = root_positions[frame_idx]
            row_values: list[str] = [f"{float(rx):.4f}", f"{float(ry):.4f}", f"{float(rz):.4f}"]
            for joint_name in _DFS_JOINT_ORDER:
                a0, a1, a2 = joint_rotations[joint_name][frame_idx]
                row_values.extend((f"{float(a0):.4f}", f"{float(a1):.4f}", f"{float(a2):.4f}"))
            lines.append(" ".join(row_values))

        return "\n".join(lines)

    def export_from_landmarks(
        self,
        landmarks_xyz: Any,
        output_bvh_path: Path,
    ) -> BVHExportResult:
        """Export an in-memory `(T, 33, 3)` landmark sequence to a valid `.bvh` file."""
        motion_data = self.compute_joint_euler_angles(landmarks_xyz)
        root_positions = motion_data["root_positions"]
        joint_rotations = motion_data["joint_rotations"]

        hierarchy_text = self.build_hierarchy_section()
        motion_text = self.build_motion_section(root_positions, joint_rotations)
        bvh_content = f"{hierarchy_text}\n{motion_text}\n"

        out_path = Path(output_bvh_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(bvh_content, encoding="utf-8")

        fps = float(self.config.fps) if self.config.fps > 0 else 30.0
        return BVHExportResult(
            output_bvh_path=out_path,
            frame_count=len(root_positions),
            frame_time=1.0 / fps,
            joint_count=len(JOINT_NAMES),
        )

    def export_from_csv(
        self,
        csv_path: Path,
        output_bvh_path: Path,
    ) -> BVHExportResult:
        """Load a pose landmark CSV and export its motion to a valid `.bvh` file."""
        landmarks_seq = _load_landmarks_from_csv(csv_path)
        return self.export_from_landmarks(landmarks_seq, output_bvh_path)


def export_sequence_to_bvh(
    landmarks_xyz: Any,
    output_bvh_path: Path | str | None = None,
    *,
    fps: float = 30.0,
    dance_label: str = "dance",
    config: BVHExportConfig | None = None,
    output_dir: Path | str = DEFAULT_BVH_EXPORT_DIR,
) -> Path:
    """Export a `(T, 33, 3)` pose landmark sequence to `.bvh` and return its output `Path`."""
    effective_config = config or BVHExportConfig(fps=float(fps))
    exporter = BVHExporter(effective_config)

    if output_bvh_path is None:
        safe_label = "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in dance_label.lower()).strip("_")
        if not safe_label:
            safe_label = "dance"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_path = Path(output_dir) / f"{safe_label}_{timestamp}.bvh"
    else:
        target_path = Path(output_bvh_path)

    result = exporter.export_from_landmarks(landmarks_xyz, target_path)
    return result.output_bvh_path


__all__ = [
    "BVHExportConfig",
    "BVHExportResult",
    "BVHExporter",
    "BlenderLaunchConfig",
    "DEFAULT_BVH_EXPORT_DIR",
    "JOINT_NAMES",
    "build_blender_cli_command",
    "export_sequence_to_bvh",
    "find_blender_executable",
    "launch_blender_retarget",
    "smooth_landmarks",
]
