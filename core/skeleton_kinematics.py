"""Headless kinematics solver retargeting 33 MediaPipe 3D landmarks to the Mixamo Dancer rig."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import statistics
from typing import Any, Sequence, TypeAlias

import numpy as np

QuatTuple: TypeAlias = tuple[float, float, float, float]
Vec3Tuple: TypeAlias = tuple[float, float, float]

IDENTITY_QUAT: QuatTuple = (1.0, 0.0, 0.0, 0.0)

# Driven Mixamo bone keys in topological (parent-before-child) order matching Dancer.qml `joints`
JOINT_NAMES: tuple[str, ...] = (
    "hips",
    "spine",
    "spine1",
    "spine2",
    "neck",
    "head",
    "leftShoulder",
    "leftArm",
    "leftForeArm",
    "leftHand",
    "rightShoulder",
    "rightArm",
    "rightForeArm",
    "rightHand",
    "leftUpLeg",
    "leftLeg",
    "leftFoot",
    "rightUpLeg",
    "rightLeg",
    "rightFoot",
)

BONE_PARENTS: dict[str, str | None] = {
    "hips": None,
    "spine": "hips",
    "spine1": "spine",
    "spine2": "spine1",
    "neck": "spine2",
    "head": "neck",
    "leftShoulder": "spine2",
    "leftArm": "leftShoulder",
    "leftForeArm": "leftArm",
    "leftHand": "leftForeArm",
    "rightShoulder": "spine2",
    "rightArm": "rightShoulder",
    "rightForeArm": "rightArm",
    "rightHand": "rightForeArm",
    "leftUpLeg": "hips",
    "leftLeg": "leftUpLeg",
    "leftFoot": "leftLeg",
    "rightUpLeg": "hips",
    "rightLeg": "rightUpLeg",
    "rightFoot": "rightLeg",
}

# Exact rest-pose local translations (cm) and quaternions (w, x, y, z) from ui/qml/dancer/Dancer.qml
BIND_HIPS_POSITION_CM: Vec3Tuple = (0.0, 94.751, 1.11975)

BIND_LOCAL_QUATERNIONS: dict[str, QuatTuple] = {
    "hips": (1.0, 0.0, 0.0, 0.0),
    "spine": (0.999249, -0.0387489, 0.0, 0.0),
    "spine1": (1.0, 0.0, 0.0, 0.0),
    "spine2": (1.0, 0.0, 0.0, 0.0),
    "neck": (0.999249, 0.0387489, 0.0, 0.0),
    "head": (1.0, 0.0, 0.0, 0.0),
    "leftShoulder": (-0.432662, -0.551001, -0.44073, 0.561212),
    "leftArm": (0.994901, -0.0993063, 0.00174989, -0.0175312),
    "leftForeArm": (0.997946, -0.0328729, -0.00181048, 0.0549619),
    "leftHand": (0.99467, 0.0521618, 0.0888837, -0.00329875),
    "rightShoulder": (0.432448, 0.550681, -0.440986, 0.56149),
    "rightArm": (0.994942, -0.0991876, -0.00157375, 0.0157862),
    "rightForeArm": (0.998152, -0.0331443, 0.00169001, -0.0508953),
    "rightHand": (0.99496, 0.0527862, -0.085154, -0.00421839),
    "leftUpLeg": (-0.0412233, -0.00142799, -0.03459, 0.99855),
    "leftLeg": (0.99991, 0.0130084, -4.26795e-05, -0.00328063),
    "leftFoot": (0.862776, 0.505562, -0.0043146, 0.00252823),
    "rightUpLeg": (0.0412244, 0.00142149, -0.0344318, 0.998555),
    "rightLeg": (0.999856, 0.0166382, 5.42811e-05, 0.00326197),
    "rightFoot": (0.870469, 0.492196, 0.00445911, -0.00252135),
}

# Exact leg segment offsets in Dancer.qml (cm) used for FK sole-clearance floor grounding
_LEFT_UPLEG_OFFSET_CM = np.array([8.76464, -5.8876, 0.268688], dtype=np.float64)
_RIGHT_UPLEG_OFFSET_CM = np.array([-8.76464, -5.8876, 0.434882], dtype=np.float64)
_LEFT_THIGH_LEN_CM = 40.9192
_LEFT_SHIN_LEN_CM = 37.9605
_LEFT_FOOT_LEN_CM = 16.7742
_LEFT_HEEL_DROP_CM = 10.3653
_LEFT_TOE_DROP_CM = 1.5748
_RIGHT_THIGH_LEN_CM = 40.9183
_RIGHT_SHIN_LEN_CM = 37.9492
_RIGHT_FOOT_LEN_CM = 16.1696
_RIGHT_HEEL_DROP_CM = 10.3800
_RIGHT_TOE_DROP_CM = 1.7870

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
LEFT_PINKY = 17
RIGHT_PINKY = 18
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_THUMB = 21
RIGHT_THUMB = 22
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

_WORLD_X = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_WORLD_Y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
_WORLD_Z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
_WORLD_DOWN = np.array([0.0, -1.0, 0.0], dtype=np.float64)
_IDENTITY_Q_NP = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

_DEFAULT_TORSO_HEIGHT_CM = 52.0
_MIN_HIPS_Y_CM = 45.0
_MAX_HIPS_Y_CM = 122.0
_MAX_STAGE_XZ_CM = 85.0


# ---------------------------------------------------------------------------
# Pure-NumPy Quaternion & Orthonormal Frame Algebra
# ---------------------------------------------------------------------------


def _vec_norm(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8 or not math.isfinite(n):
        return fallback.copy()
    return v / n


def _orth_unit(v: np.ndarray, axis: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    """Project `v` orthogonal to unit `axis` and normalize safely."""
    proj = v - float(np.dot(v, axis)) * axis
    n = float(np.linalg.norm(proj))
    if n >= 1e-7 and math.isfinite(n):
        return proj / n
    if fallback is not None:
        fb_proj = fallback - float(np.dot(fallback, axis)) * axis
        fb_n = float(np.linalg.norm(fb_proj))
        if fb_n >= 1e-7:
            return fb_proj / fb_n
    # Guaranteed orthogonal fallback
    cand = np.cross(_WORLD_X if abs(float(axis[0])) < 0.85 else _WORLD_Y, axis)
    return cand / max(1e-9, float(np.linalg.norm(cand)))


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-9 or not math.isfinite(n):
        return _IDENTITY_Q_NP.copy()
    return q / n


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bw, bx, by, bz = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return _quat_normalize(
        np.array(
            [
                aw * bw - ax * bx - ay * by - az * bz,
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
            ],
            dtype=np.float64,
        )
    )


def _quat_to_mat3(q: np.ndarray) -> np.ndarray:
    qn = _quat_normalize(q)
    w, x, y, z = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _mat3_to_quat(m: np.ndarray) -> np.ndarray:
    """Convert a right-handed 3x3 rotation matrix to a unit `[w, x, y, z]` quaternion."""
    m00, m01, m02 = float(m[0, 0]), float(m[0, 1]), float(m[0, 2])
    m10, m11, m12 = float(m[1, 0]), float(m[1, 1]), float(m[1, 2])
    m20, m21, m22 = float(m[2, 0]), float(m[2, 1]), float(m[2, 2])

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s

    return _quat_normalize(np.array([qw, qx, qy, qz], dtype=np.float64))


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector `v` by unit quaternion `q`."""
    q_vec = q[1:4]
    uv = np.cross(q_vec, v)
    uuv = np.cross(q_vec, uv)
    return v + 2.0 * (float(q[0]) * uv + uuv)


def _quat_from_two_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Shortest-arc quaternion rotating unit vector `u` onto unit vector `v`."""
    u_n = _vec_norm(u, _WORLD_Y)
    v_n = _vec_norm(v, u_n)
    dot = max(-1.0, min(1.0, float(np.dot(u_n, v_n))))
    if dot > 1.0 - 1e-8:
        return _IDENTITY_Q_NP.copy()
    if dot < -1.0 + 1e-7:
        ortho = _orth_unit(_WORLD_Z if abs(float(u_n[2])) < 0.85 else _WORLD_X, u_n)
        return np.array([0.0, float(ortho[0]), float(ortho[1]), float(ortho[2])], dtype=np.float64)
    axis = np.cross(u_n, v_n)
    q = np.array([1.0 + dot, float(axis[0]), float(axis[1]), float(axis[2])], dtype=np.float64)
    return _quat_normalize(q)


def _align_quat_hemisphere(prev_q: np.ndarray, curr_q: np.ndarray) -> np.ndarray:
    q0 = _quat_normalize(prev_q)
    q1 = _quat_normalize(curr_q)
    if float(np.dot(q0, q1)) < 0.0:
        return -q1
    return q1


def _quat_slerp_shortest(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Shortest-path spherical linear interpolation (`dot < 0` -> negate `q1`)."""
    clamped_t = max(0.0, min(1.0, float(t)))
    a = _quat_normalize(q0)
    b = _align_quat_hemisphere(a, q1)
    if clamped_t <= 1e-7:
        return a
    if clamped_t >= 1.0 - 1e-7:
        return b

    dot = max(-1.0, min(1.0, float(np.dot(a, b))))
    if dot > 0.9995:
        return _quat_normalize(a + clamped_t * (b - a))

    omega = math.acos(dot)
    sin_omega = math.sin(omega)
    if abs(sin_omega) < 1e-8:
        return _quat_normalize(a + clamped_t * (b - a))

    w0 = math.sin((1.0 - clamped_t) * omega) / sin_omega
    w1 = math.sin(clamped_t * omega) / sin_omega
    return _quat_normalize(w0 * a + w1 * b)


def quat_slerp_shortest_tuple(q0: Sequence[float], q1: Sequence[float], t: float) -> QuatTuple:
    """Shortest-path quaternion SLERP accepting and returning `(w, x, y, z)` 4-tuples."""
    clamped_t = max(0.0, min(1.0, float(t)))
    aw, ax, ay, az = float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3])
    an = math.sqrt(aw * aw + ax * ax + ay * ay + az * az)
    if an < 1e-9 or not math.isfinite(an):
        aw, ax, ay, az = 1.0, 0.0, 0.0, 0.0
    else:
        inv_an = 1.0 / an
        aw, ax, ay, az = aw * inv_an, ax * inv_an, ay * inv_an, az * inv_an

    bw, bx, by, bz = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    bn = math.sqrt(bw * bw + bx * bx + by * by + bz * bz)
    if bn < 1e-9 or not math.isfinite(bn):
        bw, bx, by, bz = 1.0, 0.0, 0.0, 0.0
    else:
        inv_bn = 1.0 / bn
        bw, bx, by, bz = bw * inv_bn, bx * inv_bn, by * inv_bn, bz * inv_bn

    dot = aw * bw + ax * bx + ay * by + az * bz
    if dot < 0.0:
        bw, bx, by, bz = -bw, -bx, -by, -bz
        dot = -dot

    if clamped_t <= 1e-7:
        return (aw, ax, ay, az)
    if clamped_t >= 1.0 - 1e-7:
        return (bw, bx, by, bz)

    if dot > 0.9995:
        ow = aw + clamped_t * (bw - aw)
        ox = ax + clamped_t * (bx - ax)
        oy = ay + clamped_t * (by - ay)
        oz = az + clamped_t * (bz - az)
    else:
        dot_c = max(-1.0, min(1.0, dot))
        omega = math.acos(dot_c)
        sin_omega = math.sin(omega)
        if abs(sin_omega) < 1e-8:
            ow = aw + clamped_t * (bw - aw)
            ox = ax + clamped_t * (bx - ax)
            oy = ay + clamped_t * (by - ay)
            oz = az + clamped_t * (bz - az)
        else:
            w0 = math.sin((1.0 - clamped_t) * omega) / sin_omega
            w1 = math.sin(clamped_t * omega) / sin_omega
            ow = w0 * aw + w1 * bw
            ox = w0 * ax + w1 * bx
            oy = w0 * ay + w1 * by
            oz = w0 * az + w1 * bz

    on = math.sqrt(ow * ow + ox * ox + oy * oy + oz * oz)
    if on < 1e-9 or not math.isfinite(on):
        return IDENTITY_QUAT
    inv_on = 1.0 / on
    return (ow * inv_on, ox * inv_on, oy * inv_on, oz * inv_on)


def _quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Unit quaternion `[w, x, y, z]` representing rotation by `angle_rad` around `axis`."""
    if abs(angle_rad) < 1e-8 or not math.isfinite(angle_rad):
        return _IDENTITY_Q_NP.copy()
    u = _vec_norm(axis, _WORLD_Y)
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    return _quat_normalize(
        np.array(
            [math.cos(half), float(u[0]) * s, float(u[1]) * s, float(u[2]) * s],
            dtype=np.float64,
        )
    )


def _clamp_quat_angle(q: np.ndarray, max_rad: float) -> np.ndarray:
    """Clamp rotation angle of unit quaternion `q` relative to identity to `<= max_rad`."""
    qn = _quat_normalize(q)
    if float(qn[0]) < 0.0:
        qn = -qn
    w = max(-1.0, min(1.0, float(qn[0])))
    half_angle = math.acos(w)
    max_half = 0.5 * max_rad
    if half_angle <= max_half or half_angle < 1e-7:
        return qn
    vec = qn[1:4]
    vec_norm = float(np.linalg.norm(vec))
    if vec_norm < 1e-8:
        return _IDENTITY_Q_NP.copy()
    axis = vec / vec_norm
    s = math.sin(max_half)
    return np.array([math.cos(max_half), float(axis[0]) * s, float(axis[1]) * s, float(axis[2]) * s], dtype=np.float64)


def _to_quat_tuple(q: np.ndarray) -> QuatTuple:
    qn = _quat_normalize(q)
    return (float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3]))


def _delta_mat_from_axes(
    d_bind: np.ndarray,
    h_bind: np.ndarray,
    d_live: np.ndarray,
    h_live: np.ndarray,
) -> np.ndarray:
    """World rotation matrix mapping orthonormal bind basis `[d_bind, h_bind, d x h]` -> live basis."""
    b0 = _vec_norm(d_bind, _WORLD_Y)
    b1 = _orth_unit(h_bind, b0)
    b2 = np.cross(b0, b1)
    bind_basis = np.column_stack((b0, b1, b2))

    l0 = _vec_norm(d_live, b0)
    l1 = _orth_unit(h_live, l0, fallback=b1)
    l2 = np.cross(l0, l1)
    live_basis = np.column_stack((l0, l1, l2))

    return live_basis @ bind_basis.T


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if x <= edge0:
        return 0.0
    if x >= edge1:
        return 1.0
    t = (x - edge0) / max(1e-8, edge1 - edge0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Precomputed Mixamo Bind-Pose World Rotations, Directions & Hinge Normals
# ---------------------------------------------------------------------------

_BIND_LOCAL_Q: dict[str, np.ndarray] = {
    name: _quat_normalize(np.array(q, dtype=np.float64))
    for name, q in BIND_LOCAL_QUATERNIONS.items()
}
_BIND_WORLD_Q: dict[str, np.ndarray] = {}
_BIND_WORLD_R: dict[str, np.ndarray] = {}
_BIND_WORLD_DIR: dict[str, np.ndarray] = {}

for _bone_name in JOINT_NAMES:
    _parent = BONE_PARENTS[_bone_name]
    if _parent is None:
        _BIND_WORLD_Q[_bone_name] = _BIND_LOCAL_Q[_bone_name].copy()
    else:
        _BIND_WORLD_Q[_bone_name] = _quat_mul(_BIND_WORLD_Q[_parent], _BIND_LOCAL_Q[_bone_name])
    _BIND_WORLD_R[_bone_name] = _quat_to_mat3(_BIND_WORLD_Q[_bone_name])
    # Each Mixamo bone's child lies along its local +Y axis
    _BIND_WORLD_DIR[_bone_name] = _vec_norm(_BIND_WORLD_R[_bone_name] @ _WORLD_Y, _WORLD_Y)

# Precompute anatomical bind-pose hinge normals (elbow / knee flexion plane normals)
_BIND_HINGE_NORMAL: dict[str, np.ndarray] = {
    "leftArm": _orth_unit(_WORLD_DOWN, _BIND_WORLD_DIR["leftArm"]),
    "leftForeArm": _orth_unit(_WORLD_DOWN, _BIND_WORLD_DIR["leftForeArm"]),
    "leftHand": _orth_unit(_WORLD_DOWN, _BIND_WORLD_DIR["leftHand"]),
    "rightArm": _orth_unit(_WORLD_Y, _BIND_WORLD_DIR["rightArm"]),
    "rightForeArm": _orth_unit(_WORLD_Y, _BIND_WORLD_DIR["rightForeArm"]),
    "rightHand": _orth_unit(_WORLD_Y, _BIND_WORLD_DIR["rightHand"]),
    "leftUpLeg": _orth_unit(_WORLD_X, _BIND_WORLD_DIR["leftUpLeg"]),
    "leftLeg": _orth_unit(_WORLD_X, _BIND_WORLD_DIR["leftLeg"]),
    "rightUpLeg": _orth_unit(_WORLD_X, _BIND_WORLD_DIR["rightUpLeg"]),
    "rightLeg": _orth_unit(_WORLD_X, _BIND_WORLD_DIR["rightLeg"]),
}

# Precompute horizontal bind-pose sole forward direction & lateral hinge for flat-floor boot grounding
_BIND_SOLE_DIR: dict[str, np.ndarray] = {
    "leftFoot": _vec_norm(
        np.array([_BIND_WORLD_DIR["leftFoot"][0], 0.0, _BIND_WORLD_DIR["leftFoot"][2]], dtype=np.float64),
        _WORLD_Z,
    ),
    "rightFoot": _vec_norm(
        np.array([_BIND_WORLD_DIR["rightFoot"][0], 0.0, _BIND_WORLD_DIR["rightFoot"][2]], dtype=np.float64),
        _WORLD_Z,
    ),
}
_BIND_SOLE_HINGE: dict[str, np.ndarray] = {
    "leftFoot": _orth_unit(np.cross(_WORLD_Y, _BIND_SOLE_DIR["leftFoot"]), _BIND_SOLE_DIR["leftFoot"]),
    "rightFoot": _orth_unit(np.cross(_WORLD_Y, _BIND_SOLE_DIR["rightFoot"]), _BIND_SOLE_DIR["rightFoot"]),
}

# Limb bone -> MediaPipe landmark endpoint pairs used for visibility gating (< 0.55)
_LIMB_BONE_ENDPOINTS: dict[str, tuple[int, int]] = {
    "leftShoulder": (LEFT_SHOULDER, LEFT_ELBOW),
    "leftArm": (LEFT_SHOULDER, LEFT_ELBOW),
    "leftForeArm": (LEFT_ELBOW, LEFT_WRIST),
    "leftHand": (LEFT_WRIST, LEFT_INDEX),
    "rightShoulder": (RIGHT_SHOULDER, RIGHT_ELBOW),
    "rightArm": (RIGHT_SHOULDER, RIGHT_ELBOW),
    "rightForeArm": (RIGHT_ELBOW, RIGHT_WRIST),
    "rightHand": (RIGHT_WRIST, RIGHT_INDEX),
    "leftUpLeg": (LEFT_HIP, LEFT_KNEE),
    "leftLeg": (LEFT_KNEE, LEFT_ANKLE),
    "leftFoot": (LEFT_ANKLE, LEFT_FOOT_INDEX),
    "rightUpLeg": (RIGHT_HIP, RIGHT_KNEE),
    "rightLeg": (RIGHT_KNEE, RIGHT_ANKLE),
    "rightFoot": (RIGHT_ANKLE, RIGHT_FOOT_INDEX),
}
_LEG_BONES: frozenset[str] = frozenset(
    {"leftUpLeg", "leftLeg", "leftFoot", "rightUpLeg", "rightLeg", "rightFoot"}
)
_ARM_BONES: frozenset[str] = frozenset(
    {
        "leftShoulder",
        "leftArm",
        "leftForeArm",
        "leftHand",
        "rightShoulder",
        "rightArm",
        "rightForeArm",
        "rightHand",
    }
)

# Neutral fallback local quaternions for occluded limbs:
# - Legs: exact Dancer.qml grounded neutral standing stance
# - Arms: natural relaxed A-pose (matching CharacterScene.qml idle stance)
_NEUTRAL_FALLBACK_LOCAL_Q: dict[str, np.ndarray] = {
    "leftShoulder": _quat_mul(
        _BIND_LOCAL_Q["leftShoulder"], _quat_from_axis_angle(_WORLD_X, math.radians(6.0))
    ),
    "leftArm": _quat_mul(
        _BIND_LOCAL_Q["leftArm"],
        _quat_mul(
            _quat_from_axis_angle(_WORLD_X, math.radians(64.0)),
            _quat_from_axis_angle(_WORLD_Z, math.radians(4.0)),
        ),
    ),
    "leftForeArm": _quat_mul(
        _BIND_LOCAL_Q["leftForeArm"], _quat_from_axis_angle(_WORLD_Z, math.radians(14.0))
    ),
    "leftHand": _BIND_LOCAL_Q["leftHand"].copy(),
    "rightShoulder": _quat_mul(
        _BIND_LOCAL_Q["rightShoulder"], _quat_from_axis_angle(_WORLD_X, math.radians(6.0))
    ),
    "rightArm": _quat_mul(
        _BIND_LOCAL_Q["rightArm"],
        _quat_mul(
            _quat_from_axis_angle(_WORLD_X, math.radians(64.0)),
            _quat_from_axis_angle(_WORLD_Z, math.radians(-4.0)),
        ),
    ),
    "rightForeArm": _quat_mul(
        _BIND_LOCAL_Q["rightForeArm"], _quat_from_axis_angle(_WORLD_Z, math.radians(-14.0))
    ),
    "rightHand": _BIND_LOCAL_Q["rightHand"].copy(),
    "leftUpLeg": _BIND_LOCAL_Q["leftUpLeg"].copy(),
    "leftLeg": _BIND_LOCAL_Q["leftLeg"].copy(),
    "leftFoot": _BIND_LOCAL_Q["leftFoot"].copy(),
    "rightUpLeg": _BIND_LOCAL_Q["rightUpLeg"].copy(),
    "rightLeg": _BIND_LOCAL_Q["rightLeg"].copy(),
    "rightFoot": _BIND_LOCAL_Q["rightFoot"].copy(),
}

# Forward Z-depth gain countering monocular depth flattening during chest claps
_ARM_FORWARD_Z_GAIN: float = 1.30
_LIMB_VISIBILITY_GATE_THRESHOLD: float = 0.55


# ---------------------------------------------------------------------------
# Temporal Filtering & Data Structures
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class KinematicsSmoothingConfig:
    """Temporal One-Euro + visibility gating configuration for 3D rig kinematics."""

    enabled: bool = True
    visibility_threshold: float = 0.5
    limb_visibility_threshold: float = _LIMB_VISIBILITY_GATE_THRESHOLD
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
    """Single 3D character rig pose frame for QtQuick3D (cm root position + `(w, x, y, z)` local quats)."""

    root_position: Vec3Tuple
    joint_rotations: dict[str, QuatTuple]
    landmarks_3d: tuple[Vec3Tuple, ...] | None = None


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
    landmarks_world: list[list[Vec3Tuple]]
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
    world_by_frame: dict[int, dict[int, Vec3Tuple]] = {}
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

    dense_world: list[list[Vec3Tuple]] = [
        [(0.0, 0.0, 0.0)] * 33 for _ in range(total_frames)
    ]
    dense_vis: list[list[float]] = [[0.0] * 33 for _ in range(total_frames)]

    for joint_idx in range(33):
        valid_timeline: list[tuple[int, Vec3Tuple, float]] = []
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
    blended_root: Vec3Tuple = (
        rx0 + (rx1 - rx0) * s,
        ry0 + (ry1 - ry0) * s,
        rz0 + (rz1 - rz0) * s,
    )
    blended_rots: dict[str, QuatTuple] = {
        joint: quat_slerp_shortest_tuple(
            raw_frame.joint_rotations.get(joint, BIND_LOCAL_QUATERNIONS[joint]),
            smooth_frame.joint_rotations.get(joint, BIND_LOCAL_QUATERNIONS[joint]),
            s,
        )
        for joint in JOINT_NAMES
    }
    return PoseFrame(
        root_position=blended_root,
        joint_rotations=blended_rots,
        landmarks_3d=smooth_frame.landmarks_3d or raw_frame.landmarks_3d,
    )


def _sanitize_vec3(
    pos: Sequence[float] | Any,
    fallback: Vec3Tuple = BIND_HIPS_POSITION_CM,
) -> Vec3Tuple:
    """Return a finite 3-float tuple, falling back safely on missing or non-finite values."""
    try:
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    except (TypeError, ValueError, IndexError):
        return fallback
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return fallback
    return (x, y, z)


def _sanitize_quat(
    q: Sequence[float] | Any,
    fallback: QuatTuple = IDENTITY_QUAT,
) -> QuatTuple:
    """Normalize a `(w, x, y, z)` sequence into a finite unit 4-float tuple."""
    try:
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    except (TypeError, ValueError, IndexError):
        return fallback
    if not (math.isfinite(w) and math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return fallback
    norm_sq = w * w + x * x + y * y + z * z
    if norm_sq <= 1e-8:
        return fallback
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return (w * inv_norm, x * inv_norm, y * inv_norm, z * inv_norm)


def serialize_pose_frame_json(frame: PoseFrame) -> str:
    """Serialize a single `PoseFrame` into the compact JSON payload expected by `applyPoseJson`."""
    rx, ry, rz = _sanitize_vec3(frame.root_position, BIND_HIPS_POSITION_CM)
    rotations: dict[str, list[float]] = {}
    jrots = frame.joint_rotations
    for joint_name in JOINT_NAMES:
        bind_q = BIND_LOCAL_QUATERNIONS[joint_name]
        w, x, y, z = _sanitize_quat(jrots.get(joint_name, bind_q), fallback=bind_q)
        rotations[joint_name] = [
            round(w, 5),
            round(x, 5),
            round(y, 5),
            round(z, 5),
        ]
    return json.dumps(
        {
            "hipsPosition": [round(rx, 4), round(ry, 4), round(rz, 4)],
            "rotations": rotations,
        },
        separators=(",", ":"),
        allow_nan=False,
    )


def _slerp_quat_arrays(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Vectorized shortest-path SLERP between unit quaternion arrays of shape `(..., 4)`."""
    clamped_t = max(0.0, min(1.0, float(t)))
    if clamped_t <= 1e-7:
        return q0.copy()
    if clamped_t >= 1.0 - 1e-7:
        return q1.copy()

    dots = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1_aligned = np.where(dots < 0.0, -q1, q1)
    abs_dots = np.clip(np.abs(dots), -1.0, 1.0)

    near_mask = abs_dots > 0.9995
    safe_dots = np.where(near_mask, 0.0, abs_dots)
    omega = np.arccos(safe_dots)
    sin_omega = np.sin(omega)
    small_sin = np.abs(sin_omega) < 1e-8
    safe_sin = np.where(small_sin, 1.0, sin_omega)

    w0 = np.sin((1.0 - clamped_t) * omega) / safe_sin
    w1 = np.sin(clamped_t * omega) / safe_sin

    slerp_out = w0 * q0 + w1 * q1_aligned
    lerp_out = q0 + clamped_t * (q1_aligned - q0)
    out = np.where(near_mask | small_sin, lerp_out, slerp_out)

    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 1e-9, norms, 1.0)
    return out / safe_norms


def extract_pose_arrays(frames: Sequence[PoseFrame]) -> tuple[np.ndarray, np.ndarray]:
    """Pack precomputed `PoseFrame`s into sanitized `(T, 3)` roots and `(T, J, 4)` unit quats."""
    num_frames = len(frames)
    num_joints = len(JOINT_NAMES)
    if num_frames == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, num_joints, 4), dtype=np.float64),
        )

    roots = np.empty((num_frames, 3), dtype=np.float64)
    quats = np.empty((num_frames, num_joints, 4), dtype=np.float64)
    bind_root = BIND_HIPS_POSITION_CM
    bind_quats = tuple(BIND_LOCAL_QUATERNIONS[j] for j in JOINT_NAMES)
    joint_names = JOINT_NAMES

    for i, frame in enumerate(frames):
        rx, ry, rz = _sanitize_vec3(frame.root_position, bind_root)
        roots[i, 0] = rx
        roots[i, 1] = ry
        roots[i, 2] = rz

        jrots = frame.joint_rotations
        for j_idx, j_name in enumerate(joint_names):
            q = jrots.get(j_name)
            if q is None:
                quats[i, j_idx] = bind_quats[j_idx]
            else:
                try:
                    quats[i, j_idx, 0] = float(q[0])
                    quats[i, j_idx, 1] = float(q[1])
                    quats[i, j_idx, 2] = float(q[2])
                    quats[i, j_idx, 3] = float(q[3])
                except (TypeError, ValueError, IndexError):
                    quats[i, j_idx] = bind_quats[j_idx]

    bind_q_arr = np.array(bind_quats, dtype=np.float64)[None, :, :]
    finite_mask = np.all(np.isfinite(quats), axis=-1, keepdims=True)
    norms = np.linalg.norm(np.where(finite_mask, quats, 0.0), axis=-1, keepdims=True)
    valid_mask = finite_mask & (norms > 1e-8)
    safe_norms = np.where(valid_mask, norms, 1.0)
    quats = np.where(valid_mask, quats / safe_norms, bind_q_arr)
    return roots, quats


def smooth_pose_arrays(
    raw_roots: np.ndarray,
    raw_quats: np.ndarray,
    *,
    fps: float = 30.0,
    config: KinematicsSmoothingConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth precomputed `(T, 3)` root & `(T, J, 4)` quaternion arrays without re-parsing landmarks."""
    num_frames = int(raw_roots.shape[0])
    if num_frames <= 1:
        return raw_roots.copy(), raw_quats.copy()

    cfg = config or KinematicsSmoothingConfig()
    dt = 1.0 / max(1.0, float(fps))
    root_fx = _OneEuroScalarFilter(cfg.root_min_cutoff_xy, cfg.root_beta, cfg.one_euro_d_cutoff)
    root_fy = _OneEuroScalarFilter(cfg.root_min_cutoff_xy, cfg.root_beta, cfg.one_euro_d_cutoff)
    root_fz = _OneEuroScalarFilter(cfg.root_min_cutoff_z, cfg.root_beta, cfg.one_euro_d_cutoff)
    rot_alpha = max(0.05, min(1.0, float(cfg.rotation_slerp_alpha)))

    smooth_roots = np.empty_like(raw_roots)
    smooth_quats = np.empty_like(raw_quats)
    smooth_quats[0] = raw_quats[0]

    for i in range(num_frames):
        smooth_roots[i, 0] = root_fx.filter(float(raw_roots[i, 0]), dt)
        smooth_roots[i, 1] = root_fy.filter(float(raw_roots[i, 1]), dt)
        smooth_roots[i, 2] = root_fz.filter(float(raw_roots[i, 2]), dt)
        if i > 0:
            q_out = _slerp_quat_arrays(smooth_quats[i - 1], raw_quats[i], rot_alpha)
            dots = np.sum(raw_quats[i] * q_out, axis=-1, keepdims=True)
            smooth_quats[i] = np.where(dots < 0.0, -q_out, q_out)

    return smooth_roots, smooth_quats


def smooth_pose_frames(
    raw_frames: Sequence[PoseFrame],
    *,
    fps: float = 30.0,
    config: KinematicsSmoothingConfig | None = None,
) -> list[PoseFrame]:
    """Smooth precomputed `PoseFrame`s directly in pose space without re-parsing landmarks."""
    if len(raw_frames) <= 1:
        return list(raw_frames)
    raw_roots, raw_quats = extract_pose_arrays(raw_frames)
    smooth_roots, smooth_quats = smooth_pose_arrays(raw_roots, raw_quats, fps=fps, config=config)
    roots_list = smooth_roots.tolist()
    quats_list = smooth_quats.tolist()
    joint_names = JOINT_NAMES
    return [
        PoseFrame(
            root_position=(float(roots_list[i][0]), float(roots_list[i][1]), float(roots_list[i][2])),
            joint_rotations={
                j_name: (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
                for j_name, q in zip(joint_names, quats_list[i])
            },
            landmarks_3d=raw_frames[i].landmarks_3d,
        )
        for i in range(len(raw_frames))
    ]


def build_pose_json_cache_from_arrays(
    raw_arrays: tuple[np.ndarray, np.ndarray],
    smooth_arrays: tuple[np.ndarray, np.ndarray] | None = None,
    *,
    smoothing_factor: float = 0.0,
    fps: float = 30.0,
) -> list[str]:
    """Build per-frame serialized JSON pose strings from cached raw & smoothed rig arrays."""
    raw_roots, raw_quats = raw_arrays
    num_frames = int(raw_roots.shape[0])
    if num_frames == 0:
        return []

    s = max(0.0, min(1.0, float(smoothing_factor)))
    if s <= 1e-6 or num_frames == 1:
        out_roots = raw_roots
        out_quats = raw_quats
    else:
        if smooth_arrays is not None and int(smooth_arrays[0].shape[0]) == num_frames:
            sm_roots, sm_quats = smooth_arrays
        else:
            sm_roots, sm_quats = smooth_pose_arrays(raw_roots, raw_quats, fps=fps)

        if s >= 1.0 - 1e-6:
            out_roots = sm_roots.copy()
            out_quats = sm_quats.copy()
        else:
            out_roots = raw_roots + (sm_roots - raw_roots) * s
            out_quats = _slerp_quat_arrays(raw_quats, sm_quats, s)

        if s > 0.5:
            # Gentle continuity damping (72 -> 26 Hz) baked into cache so playback stays O(1).
            t_high = (s - 0.5) / 0.5
            rate = 72.0 - 46.0 * t_high
            dt = 1.0 / max(1.0, float(fps))
            damp = 1.0 - math.exp(-dt * rate)
            for i in range(1, num_frames):
                out_roots[i] = out_roots[i - 1] + damp * (out_roots[i] - out_roots[i - 1])
                out_quats[i] = _slerp_quat_arrays(out_quats[i - 1], out_quats[i], damp)

    roots_list = np.round(out_roots, 4).tolist()
    quats_list = np.round(out_quats, 5).tolist()
    dumps = json.dumps
    joint_names = JOINT_NAMES
    return [
        dumps(
            {
                "hipsPosition": roots_list[i],
                "rotations": dict(zip(joint_names, quats_list[i])),
            },
            separators=(",", ":"),
            allow_nan=False,
        )
        for i in range(num_frames)
    ]


def build_pose_json_cache(
    raw_frames: Sequence[PoseFrame],
    smoothed_frames: Sequence[PoseFrame] | None = None,
    *,
    smoothing_factor: float = 0.0,
    fps: float = 30.0,
) -> list[str]:
    """Precompute serialized JSON pose strings (`list[str]`) from precomputed `PoseFrame`s."""
    if not raw_frames:
        return []
    raw_arrays = extract_pose_arrays(raw_frames)
    smooth_arrays: tuple[np.ndarray, np.ndarray] | None = None
    if (
        smoothed_frames is not None
        and len(smoothed_frames) == len(raw_frames)
        and smoothed_frames is not raw_frames
    ):
        smooth_arrays = extract_pose_arrays(smoothed_frames)
    return build_pose_json_cache_from_arrays(
        raw_arrays,
        smooth_arrays,
        smoothing_factor=smoothing_factor,
        fps=fps,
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
) -> list[list[Vec3Tuple]]:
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
    last_good: list[Vec3Tuple] = [(0.0, 0.0, 0.0) for _ in range(33)]
    for joint_idx in range(33):
        fallback_finite: Vec3Tuple | None = None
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
    smoothed_frames: list[list[Vec3Tuple]] = []

    for t in range(num_frames):
        frame = landmarks_seq[t]
        if len(frame) < 33:
            raise ValueError(f"Expected 33 landmarks at frame {t}, got {len(frame)}")
        frame_vis = visibilities[t] if (visibilities is not None and t < len(visibilities)) else None

        out_frame: list[Vec3Tuple] = []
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


# ---------------------------------------------------------------------------
# Hierarchical Mixamo Retargeting & Floor Grounding Helpers
# ---------------------------------------------------------------------------


def _build_body_frame(up_vec: np.ndarray, left_hint: np.ndarray, *, roll_from_left: float = 0.0) -> np.ndarray:
    """Build a right-handed `[x_left | y_up | z_fwd]` rotation matrix."""
    y_base = _vec_norm(up_vec, _WORLD_Y)
    x_raw = _vec_norm(left_hint, _WORLD_X)

    z_axis = np.cross(x_raw, y_base)
    z_norm = float(np.linalg.norm(z_axis))
    if z_norm < 1e-7:
        z_axis = _WORLD_Z.copy()
    else:
        z_axis = z_axis / z_norm

    # Orthogonalize: roll_from_left=1.0 locks lateral roll to left_hint; 0.0 locks up to y_base
    y_from_left = _vec_norm(np.cross(z_axis, x_raw), y_base)
    y_axis = _vec_norm((1.0 - roll_from_left) * y_base + roll_from_left * y_from_left, _WORLD_Y)
    x_axis = _vec_norm(np.cross(y_axis, z_axis), _WORLD_X)
    z_axis = _vec_norm(np.cross(x_axis, y_axis), _WORLD_Z)
    return np.column_stack((x_axis, y_axis, z_axis))


def _solve_two_bone_limb(
    upper_name: str,
    lower_name: str,
    u_upper: np.ndarray,
    u_lower: np.ndarray,
    parent_body_r: np.ndarray,
    *,
    is_leg: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute world delta quaternions `(dq_upper, dq_lower)` and live hinge normal with pole-plane alignment."""
    d_bind_1 = _BIND_WORLD_DIR[upper_name]
    d_bind_2 = _BIND_WORLD_DIR[lower_name]
    h_bind_1 = _BIND_HINGE_NORMAL[upper_name]
    h_bind_2 = _BIND_HINGE_NORMAL[lower_name]

    # Reference twist-free hinge normal transported from parent torso/pelvis via minimal swing
    q_swing_1 = _quat_from_two_vectors(parent_body_r @ d_bind_1, u_upper)
    h_ref_1 = _orth_unit(_quat_rotate(q_swing_1, parent_body_r @ h_bind_1), u_upper)

    # Pole-plane normal from elbow/knee flexion plane (u_upper x u_lower)
    bend_cross = np.cross(u_upper, u_lower)
    sin_bend = float(np.linalg.norm(bend_cross))
    w_pole = _smoothstep(0.16, 0.42, sin_bend)

    if w_pole > 1e-5 and sin_bend > 1e-6:
        pole_n = bend_cross / sin_bend
        alignment = float(np.dot(pole_n, h_ref_1))
        if is_leg:
            # Standing hips do not internally/externally rotate >85 deg; negative dot indicates Z-noise hyperextension
            if alignment < -0.10:
                w_pole = 0.0
            elif alignment < 0.15:
                w_pole *= (alignment + 0.10) / 0.25
        else:
            # Shoulders allow larger internal rotation (e.g. warrior elbows / hands on hips), clamp extreme >125 deg twist
            if alignment < -0.58:
                w_pole *= max(0.0, (alignment + 0.85) / 0.27)

        h_live_1 = _orth_unit((1.0 - w_pole) * h_ref_1 + w_pole * pole_n, u_upper, fallback=h_ref_1)
    else:
        h_live_1 = h_ref_1

    # Transport upper hinge normal smoothly onto lower segment so the hinge has zero axial twist step
    q_upper_to_lower = _quat_from_two_vectors(u_upper, u_lower)
    h_ref_2 = _orth_unit(_quat_rotate(q_upper_to_lower, h_live_1), u_lower)
    if w_pole > 1e-5 and sin_bend > 1e-6:
        h_live_2 = _orth_unit((1.0 - w_pole) * h_ref_2 + w_pole * (bend_cross / sin_bend), u_lower, fallback=h_ref_2)
    else:
        h_live_2 = h_ref_2

    dq_upper = _mat3_to_quat(_delta_mat_from_axes(d_bind_1, h_bind_1, u_upper, h_live_1))
    dq_lower = _mat3_to_quat(_delta_mat_from_axes(d_bind_2, h_bind_2, u_lower, h_live_2))
    return dq_upper, dq_lower, h_live_2


def _compute_fk_lowest_sole_rel_hips_y(
    q_world: dict[str, np.ndarray],
    dq_left_foot: np.ndarray,
    dq_right_foot: np.ndarray,
) -> float:
    """Compute exact lowest boot-sole Y coordinate (cm) relative to `Hips` via forward kinematics."""
    r_hips = _quat_to_mat3(q_world["hips"])

    # Left leg FK
    p_l_upleg = r_hips @ _LEFT_UPLEG_OFFSET_CM
    d_l_upleg = _quat_rotate(q_world["leftUpLeg"], _WORLD_Y)
    p_l_leg = p_l_upleg + _LEFT_THIGH_LEN_CM * d_l_upleg
    d_l_leg = _quat_rotate(q_world["leftLeg"], _WORLD_Y)
    p_l_foot = p_l_leg + _LEFT_SHIN_LEN_CM * d_l_leg
    d_l_foot = _quat_rotate(q_world["leftFoot"], _WORLD_Y)
    p_l_toe = p_l_foot + _LEFT_FOOT_LEN_CM * d_l_foot
    l_heel_y = float(p_l_foot[1] + _quat_rotate(dq_left_foot, np.array([0.0, -_LEFT_HEEL_DROP_CM, 0.0]))[1])
    l_toe_y = float(p_l_toe[1] + _quat_rotate(dq_left_foot, np.array([0.0, -_LEFT_TOE_DROP_CM, 0.0]))[1])

    # Right leg FK
    p_r_upleg = r_hips @ _RIGHT_UPLEG_OFFSET_CM
    d_r_upleg = _quat_rotate(q_world["rightUpLeg"], _WORLD_Y)
    p_r_leg = p_r_upleg + _RIGHT_THIGH_LEN_CM * d_r_upleg
    d_r_leg = _quat_rotate(q_world["rightLeg"], _WORLD_Y)
    p_r_foot = p_r_leg + _RIGHT_SHIN_LEN_CM * d_r_leg
    d_r_foot = _quat_rotate(q_world["rightFoot"], _WORLD_Y)
    p_r_toe = p_r_foot + _RIGHT_FOOT_LEN_CM * d_r_foot
    r_heel_y = float(p_r_foot[1] + _quat_rotate(dq_right_foot, np.array([0.0, -_RIGHT_HEEL_DROP_CM, 0.0]))[1])
    r_toe_y = float(p_r_toe[1] + _quat_rotate(dq_right_foot, np.array([0.0, -_RIGHT_TOE_DROP_CM, 0.0]))[1])

    return min(l_heel_y, l_toe_y, r_heel_y, r_toe_y)


def _extract_frame_visibilities(
    landmarks_33x3: Sequence[Sequence[float]],
    frame_visibilities: Sequence[float] | None = None,
) -> list[float] | None:
    """Extract 33 per-landmark visibilities when explicitly supplied or embedded as 4th coord."""
    if frame_visibilities is not None and len(frame_visibilities) >= 33:
        out: list[float] = []
        for idx in range(33):
            raw = float(frame_visibilities[idx])
            out.append(max(0.0, min(1.0, raw)) if math.isfinite(raw) else 0.0)
        return out
    if landmarks_33x3 and len(landmarks_33x3) >= 33 and len(landmarks_33x3[0]) >= 4:
        out = []
        for idx in range(33):
            pt = landmarks_33x3[idx]
            raw = float(pt[3]) if len(pt) >= 4 else 1.0
            out.append(max(0.0, min(1.0, raw)) if math.isfinite(raw) else 0.0)
        return out
    return None


def _recompute_world_quats(local_q: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Forward-propagate parent-local quaternions into world quaternions in topological order."""
    world_q: dict[str, np.ndarray] = {}
    for bone_name in JOINT_NAMES:
        parent_name = BONE_PARENTS[bone_name]
        if parent_name is None:
            world_q[bone_name] = _quat_normalize(local_q[bone_name])
        else:
            world_q[bone_name] = _quat_mul(world_q[parent_name], local_q[bone_name])
    return world_q


def _apply_arm_forward_z_gain(
    pts: np.ndarray,
    shoulder_center: np.ndarray,
    chest_fwd: np.ndarray,
    gain: float = _ARM_FORWARD_Z_GAIN,
) -> np.ndarray:
    """Boost forward Z-depth offsets of elbows/wrists/hands relative to shoulder midpoint."""
    if gain <= 1.0 + 1e-6:
        return pts
    boosted = pts.copy()
    extra = float(gain) - 1.0

    for elbow_idx in (LEFT_ELBOW, RIGHT_ELBOW):
        fwd = float(np.dot(pts[elbow_idx] - shoulder_center, chest_fwd))
        if fwd > 0.0:
            boosted[elbow_idx] = pts[elbow_idx] + (extra * fwd) * chest_fwd

    for wrist_idx, hand_children in (
        (LEFT_WRIST, (LEFT_INDEX, LEFT_PINKY, LEFT_THUMB)),
        (RIGHT_WRIST, (RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB)),
    ):
        fwd = float(np.dot(pts[wrist_idx] - shoulder_center, chest_fwd))
        if fwd > 0.0:
            shift = (extra * fwd) * chest_fwd
            boosted[wrist_idx] = pts[wrist_idx] + shift
            for child_idx in hand_children:
                boosted[child_idx] = pts[child_idx] + shift

    return boosted


class SkeletonKinematics:
    """Headless solver mapping 33 MediaPipe 3D landmarks -> Mixamo Dancer local joint quaternions."""

    def __init__(
        self,
        torso_height_cm: float = _DEFAULT_TORSO_HEIGHT_CM,
        smoothing_config: KinematicsSmoothingConfig | None = None,
    ) -> None:
        self.torso_height_cm = float(torso_height_cm)
        self.smoothing_config = smoothing_config or KinematicsSmoothingConfig()

    def landmarks_frame_to_pose(
        self,
        landmarks_33x3: Sequence[Sequence[float]],
        visibilities: Sequence[float] | None = None,
    ) -> PoseFrame:
        """Convert one `(33, 3)` MediaPipe world frame into Mixamo root cm position & local quaternions."""
        if len(landmarks_33x3) < 33:
            raise ValueError(f"Expected 33 landmarks, got {len(landmarks_33x3)}")

        frame_vis = _extract_frame_visibilities(landmarks_33x3, visibilities)
        limb_vis_thresh = float(self.smoothing_config.limb_visibility_threshold)

        def _pair_visible(idx_a: int, idx_b: int) -> bool:
            if frame_vis is None:
                return True
            return frame_vis[idx_a] >= limb_vis_thresh and frame_vis[idx_b] >= limb_vis_thresh

        raw_pts: tuple[Vec3Tuple, ...] = tuple(
            (
                float(p[0]) if math.isfinite(float(p[0])) else 0.0,
                float(p[1]) if math.isfinite(float(p[1])) else 0.0,
                float(p[2]) if math.isfinite(float(p[2])) else 0.0,
            )
            for p in landmarks_33x3[:33]
        )

        # Convert MediaPipe world space (+X viewer-right/subject-left, +Y down, -Z toward camera)
        # into right-handed QtQuick3D studio space (+X left, +Y up, +Z forward) with det = +1 (zero mirroring).
        pts = np.array([[p[0], -p[1], -p[2]] for p in raw_pts], dtype=np.float64)

        hip_center = 0.5 * (pts[LEFT_HIP] + pts[RIGHT_HIP])
        shoulder_center = 0.5 * (pts[LEFT_SHOULDER] + pts[RIGHT_SHOULDER])
        torso_vec = shoulder_center - hip_center
        torso_len = max(0.25, min(0.85, float(np.linalg.norm(torso_vec))))
        torso_up = _vec_norm(torso_vec, _WORLD_Y)

        pelvis_left = pts[LEFT_HIP] - pts[RIGHT_HIP]
        shoulder_left = pts[LEFT_SHOULDER] - pts[RIGHT_SHOULDER]

        # 1. Pelvis (Hips) & Upper-Torso (Spine -> Spine1 -> Spine2) orthonormal frames
        pelvis_up_hint = _vec_norm(0.45 * torso_up + 0.55 * _WORLD_Y, _WORLD_Y)
        r_hips_delta = _build_body_frame(pelvis_up_hint, pelvis_left, roll_from_left=0.75)
        r_chest_delta = _build_body_frame(torso_up, shoulder_left, roll_from_left=0.25)

        dq_hips = _mat3_to_quat(r_hips_delta)
        dq_chest = _mat3_to_quat(r_chest_delta)
        dq_spine = _quat_slerp_shortest(dq_hips, dq_chest, 1.0 / 3.0)
        dq_spine1 = _quat_slerp_shortest(dq_hips, dq_chest, 2.0 / 3.0)

        q_world: dict[str, np.ndarray] = {
            "hips": _quat_mul(dq_hips, _BIND_WORLD_Q["hips"]),
            "spine": _quat_mul(dq_spine, _BIND_WORLD_Q["spine"]),
            "spine1": _quat_mul(dq_spine1, _BIND_WORLD_Q["spine1"]),
            "spine2": _quat_mul(dq_chest, _BIND_WORLD_Q["spine2"]),
        }

        x_chest = r_chest_delta[:, 0]
        y_chest = r_chest_delta[:, 1]
        z_chest = r_chest_delta[:, 2]

        # 2. Neck & Head: calibrated cranial basis (ear-to-ear yaw/roll + level-calibrated pitch)
        ear_mid = 0.5 * (pts[LEFT_EAR] + pts[RIGHT_EAR])
        eye_mid = 0.5 * (pts[LEFT_EYE] + pts[RIGHT_EYE])
        ear_left_vec = pts[LEFT_EAR] - pts[RIGHT_EAR]
        eye_left_vec = pts[LEFT_EYE] - pts[RIGHT_EYE]
        ear_span = float(np.linalg.norm(ear_left_vec))
        eye_span = float(np.linalg.norm(eye_left_vec))

        if ear_span >= 1e-3 and eye_span >= 1e-3:
            head_left = _vec_norm(
                0.75 * (ear_left_vec / ear_span) + 0.25 * (eye_left_vec / eye_span),
                x_chest,
            )
        elif ear_span >= 1e-3:
            head_left = _vec_norm(ear_left_vec, x_chest)
        elif eye_span >= 1e-3:
            head_left = _vec_norm(eye_left_vec, x_chest)
        else:
            head_left = x_chest.copy()

        # Build zero-pitch level cranial reference frame from ear-to-ear axis & vertical up
        level_up_hint = _vec_norm(0.80 * _WORLD_Y + 0.20 * torso_up, _WORLD_Y)
        y_level = _orth_unit(level_up_hint, head_left, fallback=y_chest)
        z_level = _vec_norm(np.cross(head_left, y_level), z_chest)
        x_level = _vec_norm(np.cross(y_level, z_level), head_left)

        # Calibrated Frankfurt-plane face anchor (bridge between eye midpoint & nose tip)
        # sits level with ear_mid when looking straight ahead, avoiding MediaPipe nose drop.
        if eye_span >= 1e-3:
            face_anchor = 0.58 * eye_mid + 0.42 * pts[NOSE]
            neutral_pitch_bias = math.radians(0.0)
        else:
            face_anchor = pts[NOSE]
            neutral_pitch_bias = math.radians(-11.0)

        face_vec = face_anchor - ear_mid
        if float(np.linalg.norm(face_vec)) >= 1e-3:
            fwd_comp = float(np.dot(face_vec, z_level))
            up_comp = float(np.dot(face_vec, y_level))
            if fwd_comp > 1e-4:
                raw_pitch = math.atan2(up_comp, fwd_comp) - neutral_pitch_bias
                # Mild asymmetric anatomical pitch clamp: chin up (+38 deg), chin down (-32 deg)
                head_pitch = max(math.radians(-32.0), min(math.radians(38.0), raw_pitch))
            else:
                head_pitch = 0.0
        else:
            head_pitch = 0.0

        cos_p = math.cos(head_pitch)
        sin_p = math.sin(head_pitch)
        z_head = _vec_norm(cos_p * z_level + sin_p * y_level, z_level)
        y_head = _vec_norm(-sin_p * z_level + cos_p * y_level, y_level)
        dq_head_raw = _mat3_to_quat(np.column_stack((x_level, y_head, z_head)))

        rel_head = _clamp_quat_angle(_quat_mul(_quat_conj(dq_chest), dq_head_raw), math.radians(55.0))
        dq_head = _quat_mul(dq_chest, rel_head)
        dq_neck = _quat_slerp_shortest(dq_chest, dq_head, 0.42)

        q_world["neck"] = _quat_mul(dq_neck, _BIND_WORLD_Q["neck"])
        q_world["head"] = _quat_mul(dq_head, _BIND_WORLD_Q["head"])

        # 3 & 4. Clavicles (LeftShoulder / RightShoulder) + Arms (Arm -> ForeArm -> Hand)
        # Apply forward Z-depth gain (~1.30x) on elbows/wrists relative to shoulder_center
        # to counter MediaPipe monocular depth flattening during forward chest claps.
        arm_pts = _apply_arm_forward_z_gain(pts, shoulder_center, z_chest, gain=_ARM_FORWARD_Z_GAIN)
        half_sh_w = max(0.08, 0.5 * float(np.linalg.norm(shoulder_left)))
        # Offset MediaPipe's high acromion shoulder landmark ~4% torso length down to the
        # glenohumeral ball-joint center so horizontal arms map cleanly with zero droop.
        sh_socket_drop = 0.04 * torso_len * y_chest

        for (
            sign_x,
            sh_bone,
            arm_bone,
            fore_bone,
            hand_bone,
            sh_idx,
            elbow_idx,
            wrist_idx,
            idx_idx,
            pinky_idx,
        ) in (
            (
                1.0,
                "leftShoulder",
                "leftArm",
                "leftForeArm",
                "leftHand",
                LEFT_SHOULDER,
                LEFT_ELBOW,
                LEFT_WRIST,
                LEFT_INDEX,
                LEFT_PINKY,
            ),
            (
                -1.0,
                "rightShoulder",
                "rightArm",
                "rightForeArm",
                "rightHand",
                RIGHT_SHOULDER,
                RIGHT_ELBOW,
                RIGHT_WRIST,
                RIGHT_INDEX,
                RIGHT_PINKY,
            ),
        ):
            side_out = sign_x * x_chest
            sh_pivot = arm_pts[sh_idx] - sh_socket_drop
            u_arm = _vec_norm(arm_pts[elbow_idx] - sh_pivot, _WORLD_DOWN)
            u_fore = _vec_norm(arm_pts[wrist_idx] - arm_pts[elbow_idx], u_arm)

            # Drive ~28% of upper-arm elevation (ramping from -25 deg through horizontal & overhead)
            # and ~28% of forward protraction (plus chest-clap reach) onto the clavicle.
            arm_up = max(-1.0, min(1.0, float(np.dot(u_arm, y_chest))))
            arm_fwd = max(0.0, min(1.0, float(np.dot(u_arm, z_chest))))
            arm_elev_rad = math.asin(arm_up)
            lift_span = max(0.0, arm_elev_rad - math.radians(-25.0))

            sh_shimmer_y = float(np.dot(pts[sh_idx] - shoulder_center, y_chest))
            shimmer_rad = max(
                math.radians(-10.0),
                min(math.radians(10.0), math.atan2(sh_shimmer_y, half_sh_w)),
            )
            clav_elev_rad = min(
                math.radians(30.0),
                0.28 * lift_span + 0.50 * shimmer_rad,
            )

            u_sh_to_wrist = _vec_norm(arm_pts[wrist_idx] - sh_pivot, u_arm)
            wrist_fwd = max(0.0, float(np.dot(u_sh_to_wrist, z_chest)))
            wrist_inward = max(0.0, -float(np.dot(u_sh_to_wrist, side_out)))
            clap_protract_rad = (
                math.radians(18.0)
                * max(0.0, min(1.0, (wrist_fwd - 0.30) / 0.60))
                * (0.5 + 0.5 * wrist_inward)
            )
            arm_protract_rad = math.asin(arm_fwd)
            clav_protract_rad = min(
                math.radians(26.0),
                0.28 * arm_protract_rad + 0.40 * clap_protract_rad,
            )

            # Elevation rotates ±x_chest -> +y_chest around ±z_chest;
            # Protraction rotates ±x_chest -> +z_chest around ∓y_chest.
            q_clav_elev = _quat_from_axis_angle(sign_x * z_chest, clav_elev_rad)
            q_clav_protract = _quat_from_axis_angle(-sign_x * y_chest, clav_protract_rad)
            dq_shoulder = _quat_mul(q_clav_protract, _quat_mul(q_clav_elev, dq_chest))
            q_world[sh_bone] = _quat_mul(dq_shoulder, _BIND_WORLD_Q[sh_bone])
            r_shoulder_delta = _quat_to_mat3(dq_shoulder)

            # Solve upper arm & forearm from the updated clavicle world orientation
            dq_arm, dq_fore, h_fore = _solve_two_bone_limb(
                arm_bone, fore_bone, u_arm, u_fore, r_shoulder_delta, is_leg=False
            )
            q_world[arm_bone] = _quat_mul(dq_arm, _BIND_WORLD_Q[arm_bone])
            q_world[fore_bone] = _quat_mul(dq_fore, _BIND_WORLD_Q[fore_bone])

            # Hand orientation aligned along wrist -> index/pinky midpoint
            v_idx = arm_pts[idx_idx] - arm_pts[wrist_idx]
            v_pinky = arm_pts[pinky_idx] - arm_pts[wrist_idx]
            len_idx = float(np.linalg.norm(v_idx))
            len_pinky = float(np.linalg.norm(v_pinky))
            if 0.01 < len_idx < 0.35 and 0.01 < len_pinky < 0.35:
                raw_hand_dir = _vec_norm(0.5 * (v_idx + v_pinky), u_fore)
            elif 0.01 < len_idx < 0.35:
                raw_hand_dir = _vec_norm(v_idx, u_fore)
            else:
                raw_hand_dir = u_fore

            wrist_swing = _clamp_quat_angle(_quat_from_two_vectors(u_fore, raw_hand_dir), math.radians(40.0))
            u_hand = _vec_norm(_quat_rotate(_quat_slerp_shortest(_IDENTITY_Q_NP, wrist_swing, 0.65), u_fore), u_fore)
            h_hand = _orth_unit(_quat_rotate(_quat_from_two_vectors(u_fore, u_hand), h_fore), u_hand, fallback=h_fore)
            dq_hand = _mat3_to_quat(
                _delta_mat_from_axes(_BIND_WORLD_DIR[hand_bone], _BIND_HINGE_NORMAL[hand_bone], u_hand, h_hand)
            )
            q_world[hand_bone] = _quat_mul(dq_hand, _BIND_WORLD_Q[hand_bone])

        # 5. Left & Right Leg Chains (UpLeg -> Leg -> Foot) with knee pole-plane twist control
        u_l_thigh = _vec_norm(pts[LEFT_KNEE] - pts[LEFT_HIP], _WORLD_DOWN)
        u_l_shin = _vec_norm(pts[LEFT_ANKLE] - pts[LEFT_KNEE], u_l_thigh)
        dq_l_upleg, dq_l_leg, h_l_shin = _solve_two_bone_limb(
            "leftUpLeg", "leftLeg", u_l_thigh, u_l_shin, r_hips_delta, is_leg=True
        )
        q_world["leftUpLeg"] = _quat_mul(dq_l_upleg, _BIND_WORLD_Q["leftUpLeg"])
        q_world["leftLeg"] = _quat_mul(dq_l_leg, _BIND_WORLD_Q["leftLeg"])

        u_r_thigh = _vec_norm(pts[RIGHT_KNEE] - pts[RIGHT_HIP], _WORLD_DOWN)
        u_r_shin = _vec_norm(pts[RIGHT_ANKLE] - pts[RIGHT_KNEE], u_r_thigh)
        dq_r_upleg, dq_r_leg, h_r_shin = _solve_two_bone_limb(
            "rightUpLeg", "rightLeg", u_r_thigh, u_r_shin, r_hips_delta, is_leg=True
        )
        q_world["rightUpLeg"] = _quat_mul(dq_r_upleg, _BIND_WORLD_Q["rightUpLeg"])
        q_world["rightLeg"] = _quat_mul(dq_r_leg, _BIND_WORLD_Q["rightLeg"])

        # Feet: align horizontal bind sole vector to heel -> foot_index vector with ankle angle clamp
        dq_feet: dict[str, np.ndarray] = {}
        for foot_name, ankle_idx, heel_idx, toe_idx, u_shin, h_shin in (
            ("leftFoot", LEFT_ANKLE, LEFT_HEEL, LEFT_FOOT_INDEX, u_l_shin, h_l_shin),
            ("rightFoot", RIGHT_ANKLE, RIGHT_HEEL, RIGHT_FOOT_INDEX, u_r_shin, h_r_shin),
        ):
            sole_vec = pts[toe_idx] - pts[heel_idx]
            if float(np.linalg.norm(sole_vec)) < 0.02:
                sole_vec = pts[toe_idx] - pts[ankle_idx]
            shin_fwd = _vec_norm(np.cross(h_shin, -u_shin), r_hips_delta[:, 2])
            if float(np.linalg.norm(sole_vec)) >= 0.02:
                raw_sole_dir = _vec_norm(sole_vec, shin_fwd)
                ankle_swing = _clamp_quat_angle(_quat_from_two_vectors(shin_fwd, raw_sole_dir), math.radians(48.0))
                u_sole = _vec_norm(_quat_rotate(ankle_swing, shin_fwd), shin_fwd)
            else:
                u_sole = shin_fwd

            h_foot = _orth_unit(h_shin, u_sole, fallback=r_hips_delta[:, 0])
            dq_foot = _mat3_to_quat(
                _delta_mat_from_axes(_BIND_SOLE_DIR[foot_name], _BIND_SOLE_HINGE[foot_name], u_sole, h_foot)
            )
            dq_feet[foot_name] = dq_foot
            q_world[foot_name] = _quat_mul(dq_foot, _BIND_WORLD_Q[foot_name])

        # 6. Convert every world target rotation into parent-local space:
        #    Q_local,i = (Q_target,parent(i)^world)^-1 * Q_target,i^world
        local_q_np: dict[str, np.ndarray] = {}
        for bone_name in JOINT_NAMES:
            parent_name = BONE_PARENTS[bone_name]
            if parent_name is None:
                q_local = q_world[bone_name]
            else:
                q_local = _quat_mul(_quat_conj(q_world[parent_name]), q_world[bone_name])
            local_q_np[bone_name] = _quat_normalize(q_local)

        # Single-frame visibility gate fallback when visibility is present on this frame
        legs_visible = True
        if frame_vis is not None:
            gated_any_leg = False
            for bone_name, (ep_a, ep_b) in _LIMB_BONE_ENDPOINTS.items():
                if not _pair_visible(ep_a, ep_b):
                    local_q_np[bone_name] = _NEUTRAL_FALLBACK_LOCAL_Q[bone_name].copy()
                    if bone_name in _LEG_BONES:
                        gated_any_leg = True
            if gated_any_leg:
                legs_visible = False
                q_world = _recompute_world_quats(local_q_np)
                dq_feet["leftFoot"] = _quat_mul(q_world["leftFoot"], _quat_conj(_BIND_WORLD_Q["leftFoot"]))
                dq_feet["rightFoot"] = _quat_mul(q_world["rightFoot"], _quat_conj(_BIND_WORLD_Q["rightFoot"]))

        local_rotations: dict[str, QuatTuple] = {
            bone_name: _to_quat_tuple(local_q_np[bone_name])
            for bone_name in JOINT_NAMES
        }

        # 7. Floor grounding: lowest foot landmark relative to hip center (cm) blended with
        #    exact FK sole clearance (pure FK grounding when legs/feet are visibility-gated).
        fk_lowest_sole_y = _compute_fk_lowest_sole_rel_hips_y(
            q_world,
            dq_feet["leftFoot"],
            dq_feet["rightFoot"],
        )
        fk_grounded_y = -fk_lowest_sole_y

        if legs_visible:
            lowest_foot_y_m = min(
                float(pts[LEFT_HEEL, 1]),
                float(pts[RIGHT_HEEL, 1]),
                float(pts[LEFT_FOOT_INDEX, 1]),
                float(pts[RIGHT_FOOT_INDEX, 1]),
            )
            mp_hip_to_floor_cm = (float(hip_center[1]) - lowest_foot_y_m) * 100.0

            l_chain_m = (
                float(np.linalg.norm(pts[LEFT_KNEE] - pts[LEFT_HIP]))
                + float(np.linalg.norm(pts[LEFT_ANKLE] - pts[LEFT_KNEE]))
                + max(0.025, float(pts[LEFT_ANKLE, 1]) - min(float(pts[LEFT_HEEL, 1]), float(pts[LEFT_FOOT_INDEX, 1])))
            )
            r_chain_m = (
                float(np.linalg.norm(pts[RIGHT_KNEE] - pts[RIGHT_HIP]))
                + float(np.linalg.norm(pts[RIGHT_ANKLE] - pts[RIGHT_KNEE]))
                + max(0.025, float(pts[RIGHT_ANKLE, 1]) - min(float(pts[RIGHT_HEEL, 1]), float(pts[RIGHT_FOOT_INDEX, 1])))
            )
            subject_leg_cm = max(60.0, min(130.0, 50.0 * (l_chain_m + r_chain_m)))
            leg_scale = BIND_HIPS_POSITION_CM[1] / subject_leg_cm if subject_leg_cm > 1e-3 else 1.0
            leg_scale = max(0.75, min(1.40, leg_scale))

            if 25.0 <= mp_hip_to_floor_cm <= 135.0:
                scaled_mp_y = mp_hip_to_floor_cm * leg_scale
                hips_pos_y = max(fk_grounded_y, 0.55 * scaled_mp_y + 0.45 * fk_grounded_y)
            else:
                hips_pos_y = fk_grounded_y
        else:
            leg_scale = 1.0
            hips_pos_y = fk_grounded_y

        hips_pos_y = max(_MIN_HIPS_Y_CM, min(_MAX_HIPS_Y_CM, hips_pos_y))
        hips_pos_x = max(-_MAX_STAGE_XZ_CM, min(_MAX_STAGE_XZ_CM, float(hip_center[0]) * 100.0 * leg_scale))
        hips_pos_z = max(
            -_MAX_STAGE_XZ_CM,
            min(_MAX_STAGE_XZ_CM, float(hip_center[2]) * 100.0 * leg_scale + BIND_HIPS_POSITION_CM[2]),
        )

        return PoseFrame(
            root_position=(hips_pos_x, hips_pos_y, hips_pos_z),
            joint_rotations=local_rotations,
            landmarks_3d=raw_pts,
        )

    @staticmethod
    def _apply_temporal_limb_visibility_gating(
        frames: list[PoseFrame],
        landmarks_seq: Sequence[Sequence[Sequence[float]]],
        visibilities: Sequence[Sequence[float]] | None,
        *,
        fps: float,
        threshold: float,
    ) -> list[PoseFrame]:
        """Hold/decay last valid local quaternion for limb bones whose endpoints drop below `threshold`."""
        if not frames:
            return frames

        per_frame_vis: list[list[float] | None] = [
            _extract_frame_visibilities(
                landmarks_seq[t],
                visibilities[t] if (visibilities is not None and t < len(visibilities)) else None,
            )
            for t in range(len(frames))
        ]
        if not any(v is not None for v in per_frame_vis):
            return frames

        dt = 1.0 / max(1.0, float(fps))
        leg_hold_sec = 0.35
        leg_decay_tau = 0.80
        arm_hold_sec = 0.50
        arm_decay_tau = 1.50
        recovery_alpha = 1.0 - math.exp(-dt / 0.10)

        held_local: dict[str, np.ndarray | None] = {bone: None for bone in _LIMB_BONE_ENDPOINTS}
        occluded_sec: dict[str, float] = {bone: 0.0 for bone in _LIMB_BONE_ENDPOINTS}
        recover_steps: dict[str, int] = {bone: 0 for bone in _LIMB_BONE_ENDPOINTS}

        gated_frames: list[PoseFrame] = []
        for t, frame in enumerate(frames):
            f_vis = per_frame_vis[t]
            if f_vis is None:
                gated_frames.append(frame)
                continue

            local_q: dict[str, np.ndarray] = {
                bone: _quat_normalize(
                    np.array(frame.joint_rotations.get(bone, BIND_LOCAL_QUATERNIONS[bone]), dtype=np.float64)
                )
                for bone in JOINT_NAMES
            }

            any_leg_occluded = False
            for bone, (ep_a, ep_b) in _LIMB_BONE_ENDPOINTS.items():
                is_visible = f_vis[ep_a] >= threshold and f_vis[ep_b] >= threshold
                if is_visible:
                    curr_q = local_q[bone]
                    if occluded_sec[bone] > 0.0 and held_local[bone] is not None:
                        recover_steps[bone] = 5
                    occluded_sec[bone] = 0.0
                    if recover_steps[bone] > 0 and held_local[bone] is not None:
                        curr_q = _quat_slerp_shortest(held_local[bone], curr_q, recovery_alpha)
                        recover_steps[bone] -= 1
                    local_q[bone] = curr_q
                    held_local[bone] = curr_q
                else:
                    if bone in _LEG_BONES:
                        any_leg_occluded = True
                    occluded_sec[bone] += dt
                    recover_steps[bone] = 0
                    prev_q = held_local[bone]
                    neutral_q = _NEUTRAL_FALLBACK_LOCAL_Q[bone]
                    if prev_q is None:
                        out_q = neutral_q.copy()
                    else:
                        hold_limit = leg_hold_sec if bone in _LEG_BONES else arm_hold_sec
                        decay_tau = leg_decay_tau if bone in _LEG_BONES else arm_decay_tau
                        if occluded_sec[bone] <= hold_limit:
                            out_q = prev_q
                        else:
                            decay_alpha = 1.0 - math.exp(-dt / decay_tau)
                            out_q = _quat_slerp_shortest(prev_q, neutral_q, decay_alpha)
                    local_q[bone] = out_q
                    held_local[bone] = out_q

            root_x, root_y, root_z = frame.root_position
            if any_leg_occluded:
                q_world = _recompute_world_quats(local_q)
                dq_l_foot = _quat_mul(q_world["leftFoot"], _quat_conj(_BIND_WORLD_Q["leftFoot"]))
                dq_r_foot = _quat_mul(q_world["rightFoot"], _quat_conj(_BIND_WORLD_Q["rightFoot"]))
                fk_grounded_y = -_compute_fk_lowest_sole_rel_hips_y(q_world, dq_l_foot, dq_r_foot)
                root_y = max(_MIN_HIPS_Y_CM, min(_MAX_HIPS_Y_CM, fk_grounded_y))

            gated_frames.append(
                PoseFrame(
                    root_position=(root_x, root_y, root_z),
                    joint_rotations={bone: _to_quat_tuple(local_q[bone]) for bone in JOINT_NAMES},
                    landmarks_3d=frame.landmarks_3d,
                )
            )

        return gated_frames

    @staticmethod
    def _align_sequence_hemispheres(frames: list[PoseFrame]) -> list[PoseFrame]:
        """Keep consecutive quaternions on the same hemisphere so downstream interpolation never flips 360°."""
        if len(frames) <= 1:
            return frames
        aligned: list[PoseFrame] = [frames[0]]
        prev_np = {
            j: np.array(frames[0].joint_rotations[j], dtype=np.float64)
            for j in JOINT_NAMES
        }
        for frame in frames[1:]:
            curr_rots: dict[str, QuatTuple] = {}
            for j in JOINT_NAMES:
                q_curr = np.array(frame.joint_rotations.get(j, BIND_LOCAL_QUATERNIONS[j]), dtype=np.float64)
                q_aligned = _align_quat_hemisphere(prev_np[j], q_curr)
                prev_np[j] = q_aligned
                curr_rots[j] = _to_quat_tuple(q_aligned)
            aligned.append(
                PoseFrame(
                    root_position=frame.root_position,
                    joint_rotations=curr_rots,
                    landmarks_3d=frame.landmarks_3d,
                )
            )
        return aligned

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
        limb_vis_thresh = float(cfg.limb_visibility_threshold)
        raw_unfiltered = [self.landmarks_frame_to_pose(frame) for frame in landmarks_seq]
        raw_gated = self._apply_temporal_limb_visibility_gating(
            raw_unfiltered,
            landmarks_seq,
            visibilities,
            fps=fps,
            threshold=limb_vis_thresh,
        )
        raw_pose_frames = self._align_sequence_hemispheres(raw_gated)

        if len(landmarks_seq) > 1 and cfg.enabled:
            smoothed_landmarks = smooth_landmark_sequence(
                landmarks_seq,
                visibilities=visibilities,
                fps=fps,
                config=cfg,
            )
            raw_smooth_unfiltered = [self.landmarks_frame_to_pose(frame) for frame in smoothed_landmarks]
            raw_smooth_frames = self._apply_temporal_limb_visibility_gating(
                raw_smooth_unfiltered,
                landmarks_seq,
                visibilities,
                fps=fps,
                threshold=limb_vis_thresh,
            )

            dt = 1.0 / max(1.0, float(fps))
            root_fx = _OneEuroScalarFilter(cfg.root_min_cutoff_xy, cfg.root_beta, cfg.one_euro_d_cutoff)
            root_fy = _OneEuroScalarFilter(cfg.root_min_cutoff_xy, cfg.root_beta, cfg.one_euro_d_cutoff)
            root_fz = _OneEuroScalarFilter(cfg.root_min_cutoff_z, cfg.root_beta, cfg.one_euro_d_cutoff)
            rot_alpha = max(0.05, min(1.0, float(cfg.rotation_slerp_alpha)))

            smoothed_pose_frames: list[PoseFrame] = []
            prev_rotations: dict[str, np.ndarray] | None = None
            for idx, frame in enumerate(raw_smooth_frames):
                rx, ry, rz = frame.root_position
                smooth_root: Vec3Tuple = (
                    root_fx.filter(rx, dt),
                    root_fy.filter(ry, dt),
                    root_fz.filter(rz, dt),
                )

                raw_ref = raw_pose_frames[idx]
                smooth_rots: dict[str, QuatTuple] = {}
                next_prev: dict[str, np.ndarray] = {}
                for joint in JOINT_NAMES:
                    curr_q = np.array(
                        frame.joint_rotations.get(joint, BIND_LOCAL_QUATERNIONS[joint]),
                        dtype=np.float64,
                    )
                    if prev_rotations is None:
                        q_out = _quat_normalize(curr_q)
                    else:
                        q_out = _quat_slerp_shortest(prev_rotations[joint], curr_q, rot_alpha)
                    # Keep raw_frames[idx] and smoothed_frames[idx] on the same hemisphere for slider blending
                    raw_q = np.array(raw_ref.joint_rotations[joint], dtype=np.float64)
                    q_out = _align_quat_hemisphere(raw_q, q_out)
                    next_prev[joint] = q_out
                    smooth_rots[joint] = _to_quat_tuple(q_out)

                prev_rotations = next_prev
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
    ) -> list[list[Vec3Tuple]]:
        """Generate smooth synthetic `(T, 33, 3)` MediaPipe world landmarks for studio previewing."""
        style = dance_style.strip().lower()
        frames: list[list[Vec3Tuple]] = []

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
                # Subtle idle stance breathing + slight weight shift in relaxed A-pose
                breath = 2.0 * math.pi * 0.35 * t
                hip_x = 0.012 * math.sin(breath)
                shoulder_shimmer_y = 0.005 * math.sin(breath * 2.0)
                l_elbow_pos = [0.27, -0.19, -0.03]
                r_elbow_pos = [-0.27, -0.19, -0.03]
                l_wrist_pos = [0.26, 0.05, -0.10]
                r_wrist_pos = [-0.26, 0.05, -0.10]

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

            # Arms & coherent hand extensions along forearm axis
            pts[LEFT_ELBOW] = [hip_x + l_elbow_pos[0], hip_y + l_elbow_pos[1], hip_z + l_elbow_pos[2]]
            pts[RIGHT_ELBOW] = [hip_x + r_elbow_pos[0], hip_y + r_elbow_pos[1], hip_z + r_elbow_pos[2]]
            pts[LEFT_WRIST] = [hip_x + l_wrist_pos[0], hip_y + l_wrist_pos[1], hip_z + l_wrist_pos[2]]
            pts[RIGHT_WRIST] = [hip_x + r_wrist_pos[0], hip_y + r_wrist_pos[1], hip_z + r_wrist_pos[2]]

            for wrist_i, elbow_i, idx_i, pinky_i, thumb_i, sign_x in (
                (LEFT_WRIST, LEFT_ELBOW, LEFT_INDEX, LEFT_PINKY, LEFT_THUMB, 1.0),
                (RIGHT_WRIST, RIGHT_ELBOW, RIGHT_INDEX, RIGHT_PINKY, RIGHT_THUMB, -1.0),
            ):
                fx = pts[wrist_i][0] - pts[elbow_i][0]
                fy = pts[wrist_i][1] - pts[elbow_i][1]
                fz = pts[wrist_i][2] - pts[elbow_i][2]
                fn = max(1e-5, math.sqrt(fx * fx + fy * fy + fz * fz))
                ux, uy, uz = fx / fn, fy / fn, fz / fn
                pts[idx_i] = [pts[wrist_i][0] + 0.085 * ux, pts[wrist_i][1] + 0.085 * uy, pts[wrist_i][2] + 0.085 * uz - 0.01]
                pts[pinky_i] = [pts[wrist_i][0] + 0.08 * ux + 0.015 * sign_x, pts[wrist_i][1] + 0.08 * uy + 0.01, pts[wrist_i][2] + 0.08 * uz]
                pts[thumb_i] = [pts[wrist_i][0] + 0.05 * ux - 0.02 * sign_x, pts[wrist_i][1] + 0.05 * uy - 0.015, pts[wrist_i][2] + 0.05 * uz - 0.02]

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
    "BIND_HIPS_POSITION_CM",
    "BIND_LOCAL_QUATERNIONS",
    "BONE_PARENTS",
    "IDENTITY_QUAT",
    "JOINT_NAMES",
    "KinematicsSequence",
    "KinematicsSmoothingConfig",
    "LoadedPoseCSV",
    "POSE_SKELETON_EDGES",
    "PoseFrame",
    "QuatTuple",
    "SkeletonKinematics",
    "Vec3Tuple",
    "blend_pose_frames",
    "build_pose_json_cache",
    "build_pose_json_cache_from_arrays",
    "extract_pose_arrays",
    "load_pose_csv",
    "quat_slerp_shortest_tuple",
    "serialize_pose_frame_json",
    "smooth_landmark_sequence",
    "smooth_pose_arrays",
    "smooth_pose_frames",
]
