"""Pure-NumPy ExMR (SMPL-X) `.npz` importer for the Mixamo Dancer 3D rig."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from core.skeleton_kinematics import (
    BIND_LOCAL_QUATERNIONS,
    BONE_PARENTS,
    JOINT_NAMES,
    KinematicsSequence,
    PoseFrame,
    QuatTuple,
    Vec3Tuple,
)

# Driven Mixamo bone -> SMPL-X joint index (0 = global_orient, 1..21 = body_pose[:, idx - 1])
SMPLX_BONE_MAP: dict[str, int] = {
    "hips": 0,
    "spine": 3,
    "spine1": 6,
    "spine2": 9,
    "neck": 12,
    "head": 15,
    "leftShoulder": 13,
    "leftArm": 16,
    "leftForeArm": 18,
    "leftHand": 20,
    "rightShoulder": 14,
    "rightArm": 17,
    "rightForeArm": 19,
    "rightHand": 21,
    "leftUpLeg": 1,
    "leftLeg": 4,
    "leftFoot": 7,
    "rightUpLeg": 2,
    "rightLeg": 5,
    "rightFoot": 8,
}


# Exact bind local bone `position` offsets (cm) extracted from `ui/qml/dancer/Dancer.qml`
BIND_LOCAL_POSITIONS_CM: dict[str, Vec3Tuple] = {
    "hips": (0.0, 94.751, 1.11975),
    "spine": (0.0, 10.6008, -0.823398),
    "spine1": (0.0, 12.4049, -4.54186e-08),
    "spine2": (0.0, 14.177, -5.01522e-08),
    "leftShoulder": (7.11325, 14.2239, -0.13015),
    "leftArm": (1.11639e-08, 14.6638, 1.44481e-07),
    "leftForeArm": (-5.31072e-08, 25.2281, -6.92182e-09),
    "leftHand": (-4.28854e-08, 23.302, -1.86865e-08),
    "rightShoulder": (-7.11325, 14.2245, -0.137812),
    "rightArm": (-1.21999e-08, 14.6638, 1.44399e-07),
    "rightForeArm": (4.14299e-08, 25.2252, 1.28649e-08),
    "rightHand": (-4.13014e-08, 23.2949, -4.04361e-09),
}

_BIND_LOCAL_POS_NP: dict[str, np.ndarray] = {
    bone: np.asarray(pos, dtype=np.float64)
    for bone, pos in BIND_LOCAL_POSITIONS_CM.items()
}

_ARM_FK_CHAIN: tuple[str, ...] = (
    "hips",
    "spine",
    "spine1",
    "spine2",
    "leftShoulder",
    "leftArm",
    "leftForeArm",
    "leftHand",
    "rightShoulder",
    "rightArm",
    "rightForeArm",
    "rightHand",
)

# SMPL-X joints_global indices for left/right arm IK targets
_SMPLX_LEFT_SHOULDER = 16
_SMPLX_RIGHT_SHOULDER = 17
_SMPLX_LEFT_ELBOW = 18
_SMPLX_RIGHT_ELBOW = 19
_SMPLX_LEFT_WRIST = 20
_SMPLX_RIGHT_WRIST = 21

_ARM_IK_SIDES: tuple[tuple[str, str, int, int, int], ...] = (
    ("leftArm", "leftForeArm", _SMPLX_LEFT_SHOULDER, _SMPLX_LEFT_ELBOW, _SMPLX_LEFT_WRIST),
    ("rightArm", "rightForeArm", _SMPLX_RIGHT_SHOULDER, _SMPLX_RIGHT_ELBOW, _SMPLX_RIGHT_WRIST),
)
_ARM_HAND_BONE: dict[str, str] = {
    "leftArm": "leftHand",
    "rightArm": "rightHand",
}


@dataclass(slots=True)
class ExMRClip:
    """Loaded ExMR SMPL-X motion clip paired with a Mixamo `KinematicsSequence`."""

    sequence: KinematicsSequence
    fps: float
    joints_2d: np.ndarray       # (T, 76, 2)
    joints_global: np.ndarray   # (T, 76, 3)
    body_pose_aa: np.ndarray    # (T, 63)
    foot_contact: np.ndarray    # (T, 2)
    bbx_xyxy: np.ndarray        # (T, 4)
    joint_names: tuple[str, ...]


# ---------------------------------------------------------------------------
# Pure-NumPy Quaternion Utilities (w, x, y, z)
# ---------------------------------------------------------------------------


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize `(..., 4)` quaternions to unit length, defaulting zero-norm to identity."""
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    valid = np.isfinite(norms) & (norms > 1e-9)
    safe_norms = np.where(valid, norms, 1.0)
    normalized = q / safe_norms
    identity = np.zeros_like(normalized)
    identity[..., 0] = 1.0
    return np.where(valid, normalized, identity)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit quaternions) of `(..., 4)` `(w, x, y, z)` quaternions."""
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of broadcastable `(..., 4)` `(w, x, y, z)` quaternions."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    out = np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )
    return _quat_normalize(out)


def _axis_angle_to_quat(aa: np.ndarray) -> np.ndarray:
    """Convert `(..., 3)` axis-angle rotations (radians) to unit `(..., 4)` `(w, x, y, z)` quats."""
    aa_f64 = np.asarray(aa, dtype=np.float64)
    angle = np.linalg.norm(aa_f64, axis=-1, keepdims=True)
    half = 0.5 * angle
    large = angle > 1e-8
    safe_angle = np.where(large, angle, 1.0)
    scale = np.where(large, np.sin(half) / safe_angle, 0.5 - (angle * angle) / 48.0)
    w = np.cos(half)
    xyz = aa_f64 * scale
    return _quat_normalize(np.concatenate((w, xyz), axis=-1))


def _vec_normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Normalize `(..., 3)` vectors safely, substituting `fallback` when near-zero."""
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    valid = np.isfinite(norms) & (norms > 1e-9)
    safe_norms = np.where(valid, norms, 1.0)
    return np.where(valid, v / safe_norms, fallback)


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate `(..., 3)` vector(s) `v` by unit `(..., 4)` `(w, x, y, z)` quaternion(s) `q`."""
    q_w = q[..., 0:1]
    q_vec = q[..., 1:4]
    uv = np.cross(q_vec, v)
    uuv = np.cross(q_vec, uv)
    return v + 2.0 * (q_w * uv + uuv)


def _quat_from_two_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Shortest-arc unit `(..., 4)` `(w, x, y, z)` quaternion rotating unit `u` onto unit `v`."""
    default_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_n = _vec_normalize(u, default_axis)
    v_n = _vec_normalize(v, u_n)
    dot = np.clip(np.sum(u_n * v_n, axis=-1, keepdims=True), -1.0, 1.0)
    axis = np.cross(u_n, v_n)
    q_regular = _quat_normalize(np.concatenate((1.0 + dot, axis), axis=-1))

    # 180-degree rotation fallback when u and v are antiparallel
    ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ref_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ref = np.where(np.abs(u_n[..., 0:1]) < 0.85, ref_x, ref_y)
    ortho = _vec_normalize(np.cross(ref, u_n), ref_y)
    q_anti = np.concatenate((np.zeros_like(dot), ortho), axis=-1)

    return np.where(dot < -1.0 + 1e-6, q_anti, q_regular)


def _align_hemispheres(quats: np.ndarray) -> np.ndarray:
    """Ensure consecutive frames along axis 0 satisfy `dot(q[t-1], q[t]) >= 0`."""
    out = quats.copy()
    if out.shape[0] <= 1:
        return out
    dots = np.sum(out[:-1] * out[1:], axis=-1)
    flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
    out[1:] *= flips[:, None]
    return out


# ---------------------------------------------------------------------------
# Precomputed Mixamo Bind-Pose World Quaternions
# ---------------------------------------------------------------------------

_BIND_WORLD_Q: dict[str, np.ndarray] = {}
for _bone in JOINT_NAMES:
    _local_q = _quat_normalize(np.asarray(BIND_LOCAL_QUATERNIONS[_bone], dtype=np.float64))
    _parent = BONE_PARENTS[_bone]
    if _parent is None:
        _BIND_WORLD_Q[_bone] = _local_q
    else:
        _BIND_WORLD_Q[_bone] = _quat_mul(_BIND_WORLD_Q[_parent], _local_q)


# ---------------------------------------------------------------------------
# Analytical 2-Bone Arm IK (Proportional Retargeting onto Dancer.qml Rig)
# ---------------------------------------------------------------------------


def _compute_arm_fk_positions(
    world_q: dict[str, np.ndarray],
    pelvis_cm: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run FK down the torso+arm chain using world quats `(T, 4)` and `pelvis_cm (T, 3)`."""
    pos: dict[str, np.ndarray] = {"hips": pelvis_cm.copy()}
    for bone in _ARM_FK_CHAIN[1:]:
        parent = BONE_PARENTS[bone]
        assert parent is not None
        pos[bone] = pos[parent] + _quat_rotate(world_q[parent], _BIND_LOCAL_POS_NP[bone])
    return pos


def _solve_two_bone_ik(
    shoulder: np.ndarray,
    target_wrist: np.ndarray,
    pole_elbow: np.ndarray,
    fk_upper_dir: np.ndarray,
    l1: float,
    l2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve analytical law-of-cosines 2-bone IK -> unit world dirs `(u1, u2)` of shape `(T, 3)`."""
    to_tgt = target_wrist - shoulder
    d_raw = np.linalg.norm(to_tgt, axis=-1, keepdims=True)
    valid_d = d_raw > 1e-6
    fwd = _vec_normalize(np.where(valid_d, to_tgt, fk_upper_dir), fk_upper_dir)

    d_min = abs(l1 - l2) + 0.1
    d_max = (l1 + l2) * 0.999
    d = np.clip(d_raw, d_min, d_max)

    cos_alpha = np.clip((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0)
    sin_alpha = np.sqrt(np.maximum(0.0, 1.0 - cos_alpha * cos_alpha))

    # Orthonormal bend direction in the (S, W_tgt, E_pole) plane toward E_pole
    pole_vec = pole_elbow - shoulder
    pole_perp = pole_vec - np.sum(pole_vec * fwd, axis=-1, keepdims=True) * fwd
    pole_norm = np.linalg.norm(pole_perp, axis=-1, keepdims=True)

    fk_perp = fk_upper_dir - np.sum(fk_upper_dir * fwd, axis=-1, keepdims=True) * fwd
    fk_norm = np.linalg.norm(fk_perp, axis=-1, keepdims=True)

    ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ref_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ref = np.where(np.abs(fwd[..., 0:1]) < 0.85, ref_x, ref_y)
    orth_fb = _vec_normalize(np.cross(ref, fwd), ref_y)

    bend = np.where(
        pole_norm > 1e-5,
        pole_perp / np.where(pole_norm > 1e-5, pole_norm, 1.0),
        np.where(
            fk_norm > 1e-5,
            fk_perp / np.where(fk_norm > 1e-5, fk_norm, 1.0),
            orth_fb,
        ),
    )

    u1 = _vec_normalize(cos_alpha * fwd + sin_alpha * bend, fwd)
    elbow_ik = shoulder + l1 * u1
    wrist_ik = shoulder + d * fwd
    u2 = _vec_normalize(wrist_ik - elbow_ik, fwd)
    return u1, u2


def _apply_two_bone_arm_ik(
    mixamo_world: dict[str, np.ndarray],
    pelvis_cm: np.ndarray,
    joints_global_cm: np.ndarray,
) -> None:
    """Update `mixamo_world` arm/forearm quats in-place via swing-over-FK 2-bone arm IK."""
    fk_pos = _compute_arm_fk_positions(mixamo_world, pelvis_cm)
    m_mix = 0.5 * (fk_pos["leftArm"] + fk_pos["rightArm"])
    m_smplx = 0.5 * (
        joints_global_cm[:, _SMPLX_LEFT_SHOULDER, :]
        + joints_global_cm[:, _SMPLX_RIGHT_SHOULDER, :]
    )

    for arm_bone, fore_bone, s_idx, e_idx, w_idx in _ARM_IK_SIDES:
        hand_bone = _ARM_HAND_BONE[arm_bone]
        pos_fore = _BIND_LOCAL_POS_NP[fore_bone]
        pos_hand = _BIND_LOCAL_POS_NP[hand_bone]
        l1 = float(np.linalg.norm(pos_fore))
        l2 = float(np.linalg.norm(pos_hand))
        dir1 = pos_fore / l1
        dir2 = pos_hand / l2

        s_smplx = joints_global_cm[:, s_idx, :]
        e_smplx = joints_global_cm[:, e_idx, :]
        w_smplx = joints_global_cm[:, w_idx, :]
        smplx_arm_len = (
            np.linalg.norm(e_smplx - s_smplx, axis=-1, keepdims=True)
            + np.linalg.norm(w_smplx - e_smplx, axis=-1, keepdims=True)
        )
        scale = (l1 + l2) / np.maximum(smplx_arm_len, 1e-6)

        w_tgt = m_mix + scale * (w_smplx - m_smplx)
        e_pole = m_mix + scale * (e_smplx - m_smplx)

        s_mix = fk_pos[arm_bone]
        d1_fk = _vec_normalize(
            _quat_rotate(mixamo_world[arm_bone], dir1),
            np.array([0.0, -1.0, 0.0], dtype=np.float64),
        )
        u1, u2 = _solve_two_bone_ik(s_mix, w_tgt, e_pole, d1_fk, l1, l2)

        # Swing-over-FK preserving SMPL-X axial twist; leave hand world orientation unchanged
        dq1 = _quat_from_two_vectors(d1_fk, u1)
        q_arm = _quat_mul(dq1, mixamo_world[arm_bone])
        q_fore_tmp = _quat_mul(dq1, mixamo_world[fore_bone])
        d2_tmp = _vec_normalize(_quat_rotate(q_fore_tmp, dir2), u2)
        dq2 = _quat_from_two_vectors(d2_tmp, u2)
        q_fore = _quat_mul(dq2, q_fore_tmp)

        mixamo_world[arm_bone] = q_arm
        mixamo_world[fore_bone] = q_fore


def compute_mixamo_wrist_distances_cm(sequence: KinematicsSequence) -> np.ndarray:
    """Run Mixamo FK on `sequence` and return per-frame L/R wrist distance in cm."""
    num_frames = len(sequence.frames)
    if num_frames == 0:
        return np.empty((0,), dtype=np.float64)

    pelvis_cm = np.array([f.root_position for f in sequence.frames], dtype=np.float64)
    world_q: dict[str, np.ndarray] = {}
    for bone in _ARM_FK_CHAIN:
        local_q = _quat_normalize(
            np.array([f.joint_rotations[bone] for f in sequence.frames], dtype=np.float64)
        )
        parent = BONE_PARENTS[bone]
        if parent is None:
            world_q[bone] = local_q
        else:
            world_q[bone] = _quat_mul(world_q[parent], local_q)

    fk_pos = _compute_arm_fk_positions(world_q, pelvis_cm)
    return np.linalg.norm(fk_pos["leftHand"] - fk_pos["rightHand"], axis=-1)


# ---------------------------------------------------------------------------
# Public Loader API
# ---------------------------------------------------------------------------


def load_exmr_npz(
    npz_path: str | Path,
    *,
    dance_label: str = "unknown",
    center_xz: bool = True,
    arm_ik: bool = True,
) -> ExMRClip:
    """Load an ExMR SMPL-X `.npz` export and retarget it onto the Mixamo Dancer rig."""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"ExMR .npz file not found: {path}")

    with np.load(path, allow_pickle=True) as data:
        required_keys = (
            "smplx_global_global_orient",
            "smplx_global_body_pose",
            "joints_global",
            "joints_2d",
            "foot_contact",
            "bbx_xyxy",
            "fps",
            "joint_names",
        )
        missing = [k for k in required_keys if k not in data]
        if missing:
            raise KeyError(
                f"ExMR .npz '{path.name}' is missing required key(s): {', '.join(missing)}"
            )

        global_orient = np.asarray(data["smplx_global_global_orient"], dtype=np.float64)
        body_pose_aa = np.asarray(data["smplx_global_body_pose"], dtype=np.float32)
        joints_global = np.asarray(data["joints_global"], dtype=np.float32)
        joints_2d = np.asarray(data["joints_2d"], dtype=np.float32)
        foot_contact = np.asarray(data["foot_contact"])
        bbx_xyxy = np.asarray(data["bbx_xyxy"], dtype=np.float32)
        fps_val = float(np.asarray(data["fps"], dtype=np.float64).reshape(-1)[0])
        joint_names = tuple(str(name) for name in np.asarray(data["joint_names"]).tolist())

    if global_orient.ndim != 2 or global_orient.shape[1] != 3:
        raise ValueError(
            f"Expected smplx_global_global_orient shape (T, 3), got {global_orient.shape}"
        )
    num_frames = int(global_orient.shape[0])
    if body_pose_aa.shape != (num_frames, 63):
        raise ValueError(
            f"Expected smplx_global_body_pose shape ({num_frames}, 63), got {body_pose_aa.shape}"
        )
    if joints_global.ndim != 3 or joints_global.shape[0] != num_frames or joints_global.shape[2] != 3:
        raise ValueError(
            f"Expected joints_global shape ({num_frames}, J, 3), got {joints_global.shape}"
        )

    fps = fps_val if np.isfinite(fps_val) and fps_val > 0.0 else 30.0

    # Axis-angle (rad) -> unit (w, x, y, z) quaternions
    global_orient_q = _axis_angle_to_quat(global_orient)                      # (T, 4)
    body_pose_q = _axis_angle_to_quat(body_pose_aa.reshape(num_frames, 21, 3))  # (T, 21, 4)

    # Chain SMPL-X local quats via BONE_PARENTS -> smplx_world_delta[b]
    smplx_world_delta: dict[str, np.ndarray] = {}
    for bone in JOINT_NAMES:
        smplx_idx = SMPLX_BONE_MAP[bone]
        local_q = global_orient_q if smplx_idx == 0 else body_pose_q[:, smplx_idx - 1, :]
        parent = BONE_PARENTS[bone]
        if parent is None:
            smplx_world_delta[bone] = local_q
        else:
            smplx_world_delta[bone] = _quat_mul(smplx_world_delta[parent], local_q)

    # Retarget: mixamo_world[b] = smplx_world_delta[b] * _BIND_WORLD_Q[b]
    mixamo_world: dict[str, np.ndarray] = {
        bone: _quat_mul(smplx_world_delta[bone], _BIND_WORLD_Q[bone][None, :])
        for bone in JOINT_NAMES
    }

    # Root position in cm from pelvis (joint 0), optionally centered in X/Z at frame 0
    joints_global_cm = np.asarray(joints_global, dtype=np.float64) * 100.0
    root_pos_cm = joints_global_cm[:, 0, :].copy()
    if center_xz and num_frames > 0:
        root_pos_cm[:, 0] -= root_pos_cm[0, 0]
        root_pos_cm[:, 2] -= root_pos_cm[0, 2]

    # Analytical 2-bone arm IK (swing-over-FK) to match SMPL-X wrist contact proportions
    if arm_ik and num_frames > 0 and joints_global_cm.shape[1] > _SMPLX_RIGHT_WRIST:
        _apply_two_bone_arm_ik(mixamo_world, root_pos_cm, joints_global_cm)

    # Convert Mixamo world -> Mixamo local (conj(parent) * child) and align consecutive hemispheres
    mixamo_local: dict[str, np.ndarray] = {}
    for bone in JOINT_NAMES:
        parent = BONE_PARENTS[bone]
        if parent is None:
            local_q = mixamo_world[bone]
        else:
            local_q = _quat_mul(_quat_conj(mixamo_world[parent]), mixamo_world[bone])
        mixamo_local[bone] = _align_hemispheres(local_q)

    # Build PoseFrame list
    frames: list[PoseFrame] = []
    for t in range(num_frames):
        root_position: Vec3Tuple = (
            float(root_pos_cm[t, 0]),
            float(root_pos_cm[t, 1]),
            float(root_pos_cm[t, 2]),
        )
        joint_rotations: dict[str, QuatTuple] = {
            bone: (
                float(mixamo_local[bone][t, 0]),
                float(mixamo_local[bone][t, 1]),
                float(mixamo_local[bone][t, 2]),
                float(mixamo_local[bone][t, 3]),
            )
            for bone in JOINT_NAMES
        }
        frames.append(
            PoseFrame(
                root_position=root_position,
                joint_rotations=joint_rotations,
            )
        )

    sequence = KinematicsSequence(
        frames=frames,
        fps=fps,
        dance_label=dance_label,
        source_name=path.name,
        raw_frames=frames,
        smoothed_frames=frames,
    )

    return ExMRClip(
        sequence=sequence,
        fps=fps,
        joints_2d=joints_2d,
        joints_global=joints_global,
        body_pose_aa=body_pose_aa,
        foot_contact=foot_contact,
        bbx_xyxy=bbx_xyxy,
        joint_names=joint_names,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI previewer: load an ExMR `.npz`, print summary stats, and play in CharacterViewer3D."""
    parser = argparse.ArgumentParser(
        description="Load an ExMR SMPL-X .npz clip and preview it in CharacterViewer3D."
    )
    parser.add_argument("npz_path", type=Path, help="Path to the ExMR results .npz file.")
    parser.add_argument(
        "--dance-label",
        default="unknown",
        help="Optional dance label metadata (default: unknown).",
    )
    parser.add_argument(
        "--no-center-xz",
        action="store_true",
        help="Keep raw global X/Z root translation instead of centering frame 0 at X=Z=0.",
    )
    args = parser.parse_args(argv)

    clip = load_exmr_npz(
        args.npz_path,
        dance_label=args.dance_label,
        center_xz=not args.no_center_xz,
        arm_ik=True,
    )
    clip_fk = load_exmr_npz(
        args.npz_path,
        dance_label=args.dance_label,
        center_xz=not args.no_center_xz,
        arm_ik=False,
    )

    frame0_root = clip.sequence.frames[0].root_position if clip.sequence.frames else (0.0, 0.0, 0.0)
    print(f"Frames: {clip.sequence.num_frames}")
    print(f"FPS: {clip.fps:.3f}")
    print(
        f"Frame-0 root pos (cm): ({frame0_root[0]:.2f}, {frame0_root[1]:.2f}, {frame0_root[2]:.2f})"
    )

    if clip.sequence.num_frames > 0 and clip.joints_global.shape[1] > _SMPLX_RIGHT_WRIST:
        smplx_wrist_dist = (
            np.linalg.norm(
                clip.joints_global[:, _SMPLX_LEFT_WRIST, :]
                - clip.joints_global[:, _SMPLX_RIGHT_WRIST, :],
                axis=-1,
            )
            * 100.0
        )
        fk_dist_before = compute_mixamo_wrist_distances_cm(clip_fk.sequence)
        fk_dist_after = compute_mixamo_wrist_distances_cm(clip.sequence)
        min_frame = int(np.argmin(smplx_wrist_dist))
        print(
            f"Frame {min_frame} (min SMPL-X wrist dist = {smplx_wrist_dist[min_frame]:.2f} cm): "
            f"Mixamo FK wrist dist before IK = {fk_dist_before[min_frame]:.2f} cm -> "
            f"after IK = {fk_dist_after[min_frame]:.2f} cm"
        )

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from ui.theme import apply_theme
    from ui.viewer_3d import CharacterViewer3D

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    apply_theme(app)

    viewer = CharacterViewer3D()
    viewer.setWindowTitle(f"ExMR Preview — {clip.sequence.source_name}")
    viewer.resize(1100, 760)
    viewer.load_sequence(clip.sequence, auto_play=True)
    viewer.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
