"""Pose normalization (hip-centering, torso-scaling) and sliding-window dataset builder."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from core import (
    DEFAULT_RAW_VIDEOS_DIR,
    FALLBACK_DANCE_CLASSES,
    NUM_POSE_LANDMARKS,
    build_label_names_map,
    default_display_label,
    discover_dance_classes,
    normalize_class_key,
)

DEFAULT_EXTRACTED_CSV_DIR: Path = Path("data/extracted_csv")
DEFAULT_PROCESSED_TENSORS_DIR: Path = Path("data/processed_tensors")

LEFT_SHOULDER_IDX: int = 11
RIGHT_SHOULDER_IDX: int = 12
LEFT_HIP_IDX: int = 23
RIGHT_HIP_IDX: int = 24
FEATURE_DIM_XYZ: int = NUM_POSE_LANDMARKS * 3  # 99

REQUIRED_CSV_COLUMNS: tuple[str, ...] = (
    "frame_idx",
    "timestamp_ms",
    "dance_label",
    "detected",
    "landmark_id",
    "world_x",
    "world_y",
    "world_z",
)


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "NumPy is required for pose preprocessing. Install packages from requirements.txt."
        ) from exc
    return np


def _require_scipy() -> tuple[Any, Any]:
    try:
        from scipy import interpolate, signal
    except ImportError as exc:
        raise ImportError(
            "SciPy is required for pose interpolation and smoothing. Install packages from requirements.txt."
        ) from exc
    return interpolate, signal


def _try_import_pandas() -> Any | None:
    try:
        import pandas as pd
    except ImportError:
        return None
    return pd


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to save/load .pt tensor archives. Install packages from requirements.txt."
        ) from exc
    return torch


def _is_truthy_detected(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    text = str(value).strip().lower()
    return text in {"1", "true", "yes"}


def _to_float(value: Any) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _resolve_default_classes(
    raw_videos_dir: str | Path = DEFAULT_RAW_VIDEOS_DIR,
) -> tuple[str, ...]:
    return discover_dance_classes(raw_videos_dir) or FALLBACK_DANCE_CLASSES


@dataclass(frozen=True)
class PreprocessConfig:
    """Hyperparameters for spatial normalization and temporal sequence windowing."""

    sequence_length: int = 60
    stride: int = 15
    max_gap_frames: int = 10
    min_torso_length: float = 1e-6
    include_velocities: bool = False
    smooth_landmarks: bool = True
    smooth_window_length: int = 7
    smooth_polyorder: int = 2
    val_split: float = 0.2
    random_seed: int = 42
    class_names: tuple[str, ...] | None = None
    raw_videos_dir: Path = DEFAULT_RAW_VIDEOS_DIR
    output_format: str = "npz"


@dataclass(frozen=True)
class LoadedPoseSequence:
    """Raw 3D landmark time-series loaded from an extracted pose CSV."""

    csv_path: Path
    dance_label: str
    landmarks_xyz: Any
    detected_mask: Any
    frame_indices: Any
    timestamps_ms: Any
    visibility: Any | None = None


@dataclass(frozen=True)
class PreparedDataset:
    """Metadata and disk location for a processed sequence dataset."""

    output_path: Path
    num_train_windows: int
    num_val_windows: int
    feature_dim: int
    sequence_length: int
    class_names: tuple[str, ...] = field(default_factory=tuple)
    label_names: dict[str, str] = field(default_factory=dict)


def encode_label(label: str, class_names: Sequence[str] | None = None) -> int:
    """Map a dance label string to its integer class index."""
    resolved = class_names if class_names is not None else _resolve_default_classes()
    normalized = normalize_class_key(label)
    normalized_classes = [normalize_class_key(str(name)) for name in resolved]
    if normalized not in normalized_classes:
        raise ValueError(
            f"Unknown dance label {label!r}. Expected one of: {', '.join(normalized_classes)}."
        )
    return normalized_classes.index(normalized)


def decode_label(index: int, class_names: Sequence[str] | None = None) -> str:
    """Map an integer class index back to its dance label string."""
    resolved = class_names if class_names is not None else _resolve_default_classes()
    classes = tuple(normalize_class_key(str(name)) for name in resolved)
    if index < 0 or index >= len(classes):
        raise IndexError(f"Class index {index} out of range for {len(classes)} classes.")
    return classes[index]


def save_processed_dataset(
    output_path: str | Path,
    X_train: Any,
    y_train: Any,
    X_val: Any,
    y_val: Any,
    class_names: Sequence[str],
    seq_len: int,
    feature_dim: int,
    label_names: Mapping[str, str] | None = None,
) -> Path:
    """Save train/validation sequence arrays and label metadata to `.npz` or `.pt`."""
    np = _require_numpy()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    normalized_classes = tuple(
        normalize_class_key(str(c)) or str(c).strip().lower() for c in class_names
    )
    label_map: dict[str, str] = {}
    for cls_key, raw_name in zip(normalized_classes, class_names):
        display = ""
        if label_names is not None:
            raw_lookup = label_names.get(cls_key) or label_names.get(str(raw_name))
            if raw_lookup is not None:
                display = str(raw_lookup).strip()
        label_map[cls_key] = display or default_display_label(cls_key)

    x_train_arr = np.asarray(X_train, dtype=np.float32)
    y_train_arr = np.asarray(y_train, dtype=np.int64)
    x_val_arr = np.asarray(X_val, dtype=np.float32)
    y_val_arr = np.asarray(y_val, dtype=np.int64)
    classes_arr = np.asarray(list(normalized_classes), dtype=str)

    suffix = target.suffix.lower()
    if suffix == ".pt":
        torch = _require_torch()
        payload = {
            "X_train": torch.from_numpy(x_train_arr),
            "y_train": torch.from_numpy(y_train_arr),
            "X_val": torch.from_numpy(x_val_arr),
            "y_val": torch.from_numpy(y_val_arr),
            "classes": normalized_classes,
            "class_names": normalized_classes,
            "label_names": label_map,
            "seq_len": int(seq_len),
            "feature_dim": int(feature_dim),
        }
        torch.save(payload, target)
        return target

    if suffix != ".npz":
        target = target.with_suffix(".npz")

    np.savez_compressed(
        target,
        X_train=x_train_arr,
        y_train=y_train_arr,
        X_val=x_val_arr,
        y_val=y_val_arr,
        classes=classes_arr,
        class_names=classes_arr,
        label_names_json=np.asarray(json.dumps(label_map, ensure_ascii=False), dtype=str),
        seq_len=np.asarray(int(seq_len), dtype=np.int64),
        feature_dim=np.asarray(int(feature_dim), dtype=np.int64),
    )
    return target


def load_processed_dataset(dataset_path: str | Path) -> dict[str, Any]:
    """Load a processed `.npz` or `.pt` sequence dataset into NumPy arrays and metadata."""
    np = _require_numpy()
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Processed dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pt":
        torch = _require_torch()
        try:
            raw = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            raw = torch.load(path, map_location="cpu")
        x_train = np.asarray(
            raw["X_train"].detach().cpu().numpy() if hasattr(raw["X_train"], "detach") else raw["X_train"],
            dtype=np.float32,
        )
        y_train = np.asarray(
            raw["y_train"].detach().cpu().numpy() if hasattr(raw["y_train"], "detach") else raw["y_train"],
            dtype=np.int64,
        )
        x_val = np.asarray(
            raw["X_val"].detach().cpu().numpy() if hasattr(raw["X_val"], "detach") else raw["X_val"],
            dtype=np.float32,
        )
        y_val = np.asarray(
            raw["y_val"].detach().cpu().numpy() if hasattr(raw["y_val"], "detach") else raw["y_val"],
            dtype=np.int64,
        )
        raw_classes = raw.get("classes") or raw.get("class_names") or _resolve_default_classes()
        class_names = tuple(
            normalize_class_key(str(c)) or str(c).strip().lower() for c in raw_classes
        )
        raw_label_names = raw.get("label_names")
        overrides = raw_label_names if isinstance(raw_label_names, Mapping) else None
        label_names = build_label_names_map(class_names, overrides=overrides)
        seq_len = int(raw.get("seq_len", x_train.shape[1] if x_train.ndim >= 2 else 60))
        feature_dim = int(raw.get("feature_dim", x_train.shape[2] if x_train.ndim >= 3 else FEATURE_DIM_XYZ))
        return {
            "X_train": x_train,
            "y_train": y_train,
            "X_val": x_val,
            "y_val": y_val,
            "classes": class_names,
            "class_names": class_names,
            "label_names": label_names,
            "seq_len": seq_len,
            "feature_dim": feature_dim,
        }

    with np.load(path, allow_pickle=False) as archive:
        x_train = np.asarray(archive["X_train"], dtype=np.float32)
        y_train = np.asarray(archive["y_train"], dtype=np.int64)
        x_val = np.asarray(archive["X_val"], dtype=np.float32)
        y_val = np.asarray(archive["y_val"], dtype=np.int64)
        if "classes" in archive:
            raw_classes = archive["classes"].tolist()
        elif "class_names" in archive:
            raw_classes = archive["class_names"].tolist()
        else:
            raw_classes = list(_resolve_default_classes())
        class_names = tuple(
            normalize_class_key(str(c)) or str(c).strip().lower() for c in raw_classes
        )

        raw_label_map: dict[str, str] | None = None
        if "label_names_json" in archive:
            try:
                parsed = json.loads(str(archive["label_names_json"].item()))
                if isinstance(parsed, dict):
                    raw_label_map = {str(k): str(v) for k, v in parsed.items()}
            except (ValueError, TypeError):
                raw_label_map = None
        label_names = build_label_names_map(class_names, overrides=raw_label_map)

        seq_len = int(archive["seq_len"].item()) if "seq_len" in archive else (
            int(x_train.shape[1]) if x_train.ndim >= 2 else 60
        )
        feature_dim = int(archive["feature_dim"].item()) if "feature_dim" in archive else (
            int(x_train.shape[2]) if x_train.ndim >= 3 else FEATURE_DIM_XYZ
        )

    return {
        "X_train": x_train,
        "y_train": y_train,
        "X_val": x_val,
        "y_val": y_val,
        "classes": class_names,
        "class_names": class_names,
        "label_names": label_names,
        "seq_len": seq_len,
        "feature_dim": feature_dim,
    }


class PosePreprocessor:
    """Normalizes 33-landmark sequences and generates windowed tensors for LSTM training."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        """Initialize the preprocessor with optional configuration overrides."""
        self.config = config or PreprocessConfig()

    def load_landmark_csv(self, csv_path: str | Path) -> LoadedPoseSequence:
        """Load a per-video 33-landmark CSV into a structured array of shape (T, 33, 3)."""
        np = _require_numpy()
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Pose CSV file not found: {path}")

        pd = _try_import_pandas()
        if pd is not None:
            df = pd.read_csv(path)
            missing = [col for col in REQUIRED_CSV_COLUMNS if col not in df.columns]
            if missing:
                raise ValueError(f"CSV {path} is missing required columns: {', '.join(missing)}")
            if df.empty:
                return LoadedPoseSequence(
                    csv_path=path,
                    dance_label=self._infer_label_from_path(path),
                    landmarks_xyz=np.empty((0, NUM_POSE_LANDMARKS, 3), dtype=np.float32),
                    detected_mask=np.empty((0,), dtype=bool),
                    frame_indices=np.empty((0,), dtype=np.int64),
                    timestamps_ms=np.empty((0,), dtype=np.float64),
                    visibility=np.empty((0, NUM_POSE_LANDMARKS), dtype=np.float32),
                )

            frame_vals = pd.to_numeric(df["frame_idx"], errors="coerce")
            landmark_vals = pd.to_numeric(df["landmark_id"], errors="coerce")
            valid_row_mask = frame_vals.notna() & landmark_vals.notna()
            df = df.loc[valid_row_mask].copy()
            df["frame_idx"] = frame_vals.loc[valid_row_mask].astype("int64")
            df["landmark_id"] = landmark_vals.loc[valid_row_mask].astype("int64")
            df = df[(df["landmark_id"] >= 0) & (df["landmark_id"] < NUM_POSE_LANDMARKS)]
            df = df.sort_values(["frame_idx", "landmark_id"], kind="mergesort")

            unique_frames = np.sort(df["frame_idx"].unique().astype(np.int64))
            frame_pos = {int(f): idx for idx, f in enumerate(unique_frames)}
            num_frames = len(unique_frames)

            landmarks_xyz = np.full((num_frames, NUM_POSE_LANDMARKS, 3), np.nan, dtype=np.float32)
            visibility = np.zeros((num_frames, NUM_POSE_LANDMARKS), dtype=np.float32)
            timestamps_ms = np.zeros((num_frames,), dtype=np.float64)
            frame_detected_flags = np.ones((num_frames,), dtype=bool)
            seen_frame_flag = np.zeros((num_frames,), dtype=bool)

            labels = df["dance_label"].dropna().astype(str).map(normalize_class_key)
            labels = labels[labels != ""]
            dance_label = str(labels.iloc[0]) if not labels.empty else self._infer_label_from_path(path)

            f_ids = df["frame_idx"].to_numpy(dtype=np.int64)
            l_ids = df["landmark_id"].to_numpy(dtype=np.int64)
            wx = pd.to_numeric(df["world_x"], errors="coerce").to_numpy(dtype=np.float32)
            wy = pd.to_numeric(df["world_y"], errors="coerce").to_numpy(dtype=np.float32)
            wz = pd.to_numeric(df["world_z"], errors="coerce").to_numpy(dtype=np.float32)
            ts = pd.to_numeric(df["timestamp_ms"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            det = df["detected"].to_numpy()
            if "visibility" in df.columns:
                vis = pd.to_numeric(df["visibility"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            else:
                vis = np.ones(len(df), dtype=np.float32)

            for row_i in range(len(df)):
                t_idx = frame_pos[int(f_ids[row_i])]
                lm_idx = int(l_ids[row_i])
                if not seen_frame_flag[t_idx]:
                    timestamps_ms[t_idx] = float(ts[row_i])
                    seen_frame_flag[t_idx] = True
                if _is_truthy_detected(det[row_i]):
                    landmarks_xyz[t_idx, lm_idx, 0] = wx[row_i]
                    landmarks_xyz[t_idx, lm_idx, 1] = wy[row_i]
                    landmarks_xyz[t_idx, lm_idx, 2] = wz[row_i]
                    visibility[t_idx, lm_idx] = vis[row_i]
                else:
                    frame_detected_flags[t_idx] = False
        else:
            with path.open("r", newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                fieldnames = tuple(reader.fieldnames or ())
                missing = [col for col in REQUIRED_CSV_COLUMNS if col not in fieldnames]
                if missing:
                    raise ValueError(f"CSV {path} is missing required columns: {', '.join(missing)}")
                rows = list(reader)

            if not rows:
                return LoadedPoseSequence(
                    csv_path=path,
                    dance_label=self._infer_label_from_path(path),
                    landmarks_xyz=np.empty((0, NUM_POSE_LANDMARKS, 3), dtype=np.float32),
                    detected_mask=np.empty((0,), dtype=bool),
                    frame_indices=np.empty((0,), dtype=np.int64),
                    timestamps_ms=np.empty((0,), dtype=np.float64),
                    visibility=np.empty((0, NUM_POSE_LANDMARKS), dtype=np.float32),
                )

            frame_map: dict[int, list[dict[str, str]]] = {}
            dance_label = ""
            for row in rows:
                try:
                    f_idx = int(float(row["frame_idx"]))
                    lm_idx = int(float(row["landmark_id"]))
                except (TypeError, ValueError):
                    continue
                if lm_idx < 0 or lm_idx >= NUM_POSE_LANDMARKS:
                    continue
                if not dance_label:
                    raw_label = normalize_class_key(row.get("dance_label") or "")
                    if raw_label:
                        dance_label = raw_label
                frame_map.setdefault(f_idx, []).append(row)

            if not dance_label:
                dance_label = self._infer_label_from_path(path)

            unique_frames = np.asarray(sorted(frame_map.keys()), dtype=np.int64)
            num_frames = len(unique_frames)
            landmarks_xyz = np.full((num_frames, NUM_POSE_LANDMARKS, 3), np.nan, dtype=np.float32)
            visibility = np.zeros((num_frames, NUM_POSE_LANDMARKS), dtype=np.float32)
            timestamps_ms = np.zeros((num_frames,), dtype=np.float64)
            frame_detected_flags = np.ones((num_frames,), dtype=bool)

            for t_idx, f_idx in enumerate(unique_frames):
                f_rows = frame_map[int(f_idx)]
                timestamps_ms[t_idx] = _to_float(f_rows[0].get("timestamp_ms"))
                for row in f_rows:
                    lm_idx = int(float(row["landmark_id"]))
                    if not _is_truthy_detected(row.get("detected", 0)):
                        frame_detected_flags[t_idx] = False
                        continue
                    landmarks_xyz[t_idx, lm_idx, 0] = _to_float(row.get("world_x"))
                    landmarks_xyz[t_idx, lm_idx, 1] = _to_float(row.get("world_y"))
                    landmarks_xyz[t_idx, lm_idx, 2] = _to_float(row.get("world_z"))
                    vis_val = _to_float(row.get("visibility"))
                    visibility[t_idx, lm_idx] = 0.0 if np.isnan(vis_val) else vis_val

        finite_frames = np.all(np.isfinite(landmarks_xyz), axis=(1, 2))
        detected_mask = frame_detected_flags & finite_frames
        landmarks_xyz[~detected_mask] = np.nan

        return LoadedPoseSequence(
            csv_path=path,
            dance_label=dance_label,
            landmarks_xyz=landmarks_xyz,
            detected_mask=detected_mask,
            frame_indices=unique_frames,
            timestamps_ms=timestamps_ms,
            visibility=visibility,
        )

    def interpolate_missing_frames(
        self,
        landmarks_xyz: Any,
        detected_mask: Any,
        max_gap_frames: int | None = None,
    ) -> tuple[Any, Any]:
        """Linearly interpolate short interior tracking gaps along time; leave long gaps NaN."""
        np = _require_numpy()
        interpolate, _ = _require_scipy()

        xyz = np.asarray(landmarks_xyz, dtype=np.float32).copy()
        valid = np.asarray(detected_mask, dtype=bool).copy()
        gap_limit = self.config.max_gap_frames if max_gap_frames is None else int(max_gap_frames)

        num_frames = xyz.shape[0]
        if num_frames == 0:
            return xyz, valid

        valid &= np.all(np.isfinite(xyz), axis=(1, 2))
        valid_indices = np.flatnonzero(valid)
        if len(valid_indices) < 2 or gap_limit <= 0 or np.all(valid):
            xyz[~valid] = np.nan
            return xyz, valid

        flat = xyz.reshape(num_frames, -1)
        interp_fn = interpolate.interp1d(
            valid_indices.astype(np.float64),
            flat[valid_indices],
            kind="linear",
            axis=0,
            bounds_error=False,
            fill_value=np.nan,
            assume_sorted=True,
        )

        # Inspect interior missing spans strictly between valid frames.
        for pos in range(len(valid_indices) - 1):
            start_valid = int(valid_indices[pos])
            end_valid = int(valid_indices[pos + 1])
            gap_len = end_valid - start_valid - 1
            if 0 < gap_len <= gap_limit:
                fill_indices = np.arange(start_valid + 1, end_valid, dtype=np.int64)
                flat[fill_indices] = interp_fn(fill_indices.astype(np.float64)).astype(np.float32)
                valid[fill_indices] = True

        xyz = flat.reshape(num_frames, NUM_POSE_LANDMARKS, 3)
        xyz[~valid] = np.nan
        return xyz, valid

    def split_valid_segments(self, landmarks_xyz: Any, valid_mask: Any) -> list[Any]:
        """Drop unrecoverable missing frames and split into contiguous valid pose segments."""
        np = _require_numpy()
        xyz = np.asarray(landmarks_xyz, dtype=np.float32)
        valid = np.asarray(valid_mask, dtype=bool) & np.all(np.isfinite(xyz), axis=(1, 2))
        if xyz.shape[0] == 0 or not np.any(valid):
            return []

        segments: list[Any] = []
        start_idx: int | None = None
        for idx, is_ok in enumerate(valid):
            if is_ok and start_idx is None:
                start_idx = idx
            elif not is_ok and start_idx is not None:
                segments.append(xyz[start_idx:idx].copy())
                start_idx = None
        if start_idx is not None:
            segments.append(xyz[start_idx:].copy())
        return segments

    def normalize_hip_and_scale(self, landmarks_xyz: Any) -> Any:
        """Translate mid-hip origin to (0, 0, 0) and scale-normalize by torso height."""
        np = _require_numpy()
        arr = np.asarray(landmarks_xyz, dtype=np.float32)
        squeeze_single = False
        if arr.ndim == 2:
            if arr.shape != (NUM_POSE_LANDMARKS, 3):
                raise ValueError(
                    f"Expected shape ({NUM_POSE_LANDMARKS}, 3) or (T, {NUM_POSE_LANDMARKS}, 3), got {arr.shape}."
                )
            arr = arr[None, :, :]
            squeeze_single = True
        elif arr.ndim != 3 or arr.shape[1:] != (NUM_POSE_LANDMARKS, 3):
            raise ValueError(
                f"Expected shape (T, {NUM_POSE_LANDMARKS}, 3), got {arr.shape}."
            )

        if arr.shape[0] == 0:
            return arr.copy()

        mid_hip = 0.5 * (arr[:, LEFT_HIP_IDX, :] + arr[:, RIGHT_HIP_IDX, :])
        centered = arr - mid_hip[:, None, :]

        mid_shoulder = 0.5 * (arr[:, LEFT_SHOULDER_IDX, :] + arr[:, RIGHT_SHOULDER_IDX, :])
        torso_lengths = np.linalg.norm(mid_shoulder - mid_hip, axis=-1)

        eps = float(self.config.min_torso_length)
        valid_scale = np.isfinite(torso_lengths) & (torso_lengths > eps)
        fallback_scale = float(np.median(torso_lengths[valid_scale])) if np.any(valid_scale) else 1.0
        safe_scales = np.where(valid_scale, torso_lengths, fallback_scale)
        safe_scales = np.maximum(safe_scales, eps)

        normalized = centered / safe_scales[:, None, None]
        normalized = normalized.astype(np.float32, copy=False)
        return normalized[0] if squeeze_single else normalized

    def smooth_sequence(
        self,
        sequence: Any,
        window_length: int | None = None,
        polyorder: int | None = None,
    ) -> Any:
        """Apply Savitzky-Golay temporal smoothing across landmark trajectories."""
        np = _require_numpy()
        _, signal = _require_scipy()

        arr = np.asarray(sequence, dtype=np.float32)
        if arr.ndim < 2 or arr.shape[0] == 0:
            return arr

        win_len = int(self.config.smooth_window_length if window_length is None else window_length)
        poly = int(self.config.smooth_polyorder if polyorder is None else polyorder)
        num_frames = arr.shape[0]

        eff_win = min(win_len, num_frames)
        if eff_win % 2 == 0:
            eff_win -= 1
        if eff_win <= poly or eff_win < 3:
            return arr

        smoothed = signal.savgol_filter(arr, window_length=eff_win, polyorder=poly, axis=0, mode="interp")
        return np.asarray(smoothed, dtype=np.float32)

    def flatten_frames(self, normalized_xyz: Any) -> Any:
        """Flatten (T, 33, 3) landmarks into (T, 99) [or (T, 198) with velocities]."""
        np = _require_numpy()
        arr = np.asarray(normalized_xyz, dtype=np.float32)
        if arr.ndim == 2:
            return arr
        if arr.ndim != 3 or arr.shape[1:] != (NUM_POSE_LANDMARKS, 3):
            raise ValueError(
                f"Expected shape (T, {NUM_POSE_LANDMARKS}, 3) or (T, F), got {arr.shape}."
            )

        num_frames = arr.shape[0]
        flat = arr.reshape(num_frames, FEATURE_DIM_XYZ)
        if not self.config.include_velocities:
            return flat.astype(np.float32, copy=False)

        velocities = np.zeros_like(flat, dtype=np.float32)
        if num_frames > 1:
            velocities[1:] = flat[1:] - flat[:-1]
        return np.concatenate([flat, velocities], axis=-1).astype(np.float32, copy=False)

    def build_sliding_windows(
        self,
        normalized_frames: Any,
        seq_len: int | None = None,
        stride: int | None = None,
        pad_short: bool = False,
    ) -> Any:
        """Slice normalized frame features into fixed-length overlapping sequence windows."""
        np = _require_numpy()
        frames = np.asarray(normalized_frames, dtype=np.float32)
        if frames.ndim == 3:
            frames = self.flatten_frames(frames)
        if frames.ndim != 2:
            raise ValueError(f"Expected 2D frame features (T, F) or (T, 33, 3), got {frames.shape}.")

        target_len = int(self.config.sequence_length if seq_len is None else seq_len)
        step = max(1, int(self.config.stride if stride is None else stride))
        if target_len <= 0:
            raise ValueError(f"sequence_length must be positive, got {target_len}.")

        num_frames, feature_dim = frames.shape
        if num_frames == 0:
            return np.empty((0, target_len, feature_dim), dtype=np.float32)

        if num_frames < target_len:
            if not pad_short:
                return np.empty((0, target_len, feature_dim), dtype=np.float32)
            pad_count = target_len - num_frames
            last_frame = np.repeat(frames[-1:, :], pad_count, axis=0)
            padded = np.concatenate([frames, last_frame], axis=0)
            return padded[None, :, :].astype(np.float32, copy=False)

        windows = [
            frames[start : start + target_len]
            for start in range(0, num_frames - target_len + 1, step)
        ]
        return np.stack(windows, axis=0).astype(np.float32, copy=False)

    def preprocess_sequence(
        self,
        loaded: LoadedPoseSequence,
        pad_short: bool = False,
    ) -> Any:
        """Interpolate short gaps, hip-center/torso-scale, smooth, flatten, and window."""
        np = _require_numpy()
        feature_dim = FEATURE_DIM_XYZ * 2 if self.config.include_velocities else FEATURE_DIM_XYZ
        empty = np.empty((0, self.config.sequence_length, feature_dim), dtype=np.float32)

        if loaded.landmarks_xyz.shape[0] == 0:
            return empty

        interp_xyz, valid_mask = self.interpolate_missing_frames(
            loaded.landmarks_xyz,
            loaded.detected_mask,
        )
        segments = self.split_valid_segments(interp_xyz, valid_mask)
        if not segments:
            return empty

        all_windows: list[Any] = []
        for segment in segments:
            normalized = self.normalize_hip_and_scale(segment)
            if self.config.smooth_landmarks:
                normalized = self.smooth_sequence(normalized)
            features = self.flatten_frames(normalized)
            windows = self.build_sliding_windows(features, pad_short=pad_short)
            if windows.shape[0] > 0:
                all_windows.append(windows)

        if not all_windows and pad_short:
            longest = max(segments, key=lambda seg: seg.shape[0])
            normalized = self.normalize_hip_and_scale(longest)
            if self.config.smooth_landmarks:
                normalized = self.smooth_sequence(normalized)
            features = self.flatten_frames(normalized)
            padded = self.build_sliding_windows(features, pad_short=True)
            if padded.shape[0] > 0:
                all_windows.append(padded)

        if not all_windows:
            return empty
        return np.concatenate(all_windows, axis=0).astype(np.float32, copy=False)

    def preprocess_csv_for_inference(
        self,
        csv_path: str | Path,
        pad_short: bool = True,
    ) -> Any:
        """Load one extracted pose CSV and preprocess it into inference windows."""
        loaded = self.load_landmark_csv(csv_path)
        return self.preprocess_sequence(loaded, pad_short=pad_short)

    def prepare_dataset(
        self,
        csv_root: str | Path = DEFAULT_EXTRACTED_CSV_DIR,
        output_dir: str | Path = DEFAULT_PROCESSED_TENSORS_DIR,
        progress_callback: Callable[[int, int, str], None] | None = None,
        output_filename: str | None = None,
    ) -> PreparedDataset:
        """Convert extracted CSV files into normalized train/validation tensor archives."""
        np = _require_numpy()
        csv_dir = Path(csv_root)
        out_dir = Path(output_dir)
        if not csv_dir.is_dir():
            raise FileNotFoundError(f"Extracted CSV directory not found: {csv_dir}")

        csv_files = sorted(csv_dir.rglob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No extracted CSV files found under: {csv_dir}")

        configured_classes = self.config.class_names
        explicit_classes: tuple[str, ...] | None = None
        if configured_classes:
            cleaned = tuple(
                k for k in (normalize_class_key(str(c)) for c in configured_classes) if k
            )
            if cleaned:
                explicit_classes = cleaned

        feature_dim = FEATURE_DIM_XYZ * 2 if self.config.include_velocities else FEATURE_DIM_XYZ
        seq_len = int(self.config.sequence_length)

        # Group preprocessed video windows per canonical class key for stratified splitting.
        per_class_by_key: dict[str, list[Any]] = {}
        if explicit_classes is not None:
            for cls_name in explicit_classes:
                per_class_by_key[cls_name] = []

        total_files = len(csv_files)
        for idx, csv_path in enumerate(csv_files, start=1):
            if progress_callback is not None:
                progress_callback(idx - 1, total_files, f"Preprocessing {csv_path.name}...")

            loaded = self.load_landmark_csv(csv_path)
            label_key = normalize_class_key(loaded.dance_label)
            if not label_key:
                continue
            if explicit_classes is not None and label_key not in per_class_by_key:
                continue

            windows = self.preprocess_sequence(loaded, pad_short=False)
            if windows.shape[0] == 0:
                continue
            per_class_by_key.setdefault(label_key, []).append(windows)

        if explicit_classes is not None:
            class_names = explicit_classes
        else:
            class_names = tuple(
                sorted(key for key, win_list in per_class_by_key.items() if win_list)
            )
        if not class_names:
            raise ValueError(
                "No valid sliding-window sequences could be constructed from the extracted CSV files."
            )

        per_class_videos: dict[int, list[Any]] = {
            idx: per_class_by_key.get(cls_key, [])
            for idx, cls_key in enumerate(class_names)
        }

        if progress_callback is not None:
            progress_callback(total_files, total_files, "Splitting train/validation windows...")

        rng = np.random.default_rng(self.config.random_seed)
        train_x_parts: list[Any] = []
        train_y_parts: list[Any] = []
        val_x_parts: list[Any] = []
        val_y_parts: list[Any] = []

        for label_idx, video_windows_list in per_class_videos.items():
            if not video_windows_list:
                continue

            if len(video_windows_list) >= 2 and self.config.val_split > 0.0:
                order = rng.permutation(len(video_windows_list))
                n_val_videos = max(1, int(round(len(video_windows_list) * self.config.val_split)))
                n_val_videos = min(n_val_videos, len(video_windows_list) - 1)
                val_indices = set(int(i) for i in order[:n_val_videos])

                for v_i, win_arr in enumerate(video_windows_list):
                    labels_arr = np.full((win_arr.shape[0],), label_idx, dtype=np.int64)
                    if v_i in val_indices:
                        val_x_parts.append(win_arr)
                        val_y_parts.append(labels_arr)
                    else:
                        train_x_parts.append(win_arr)
                        train_y_parts.append(labels_arr)
            else:
                # Single-video class fallback: contiguous temporal split across windows.
                combined = np.concatenate(video_windows_list, axis=0)
                n_total = combined.shape[0]
                if n_total >= 2 and self.config.val_split > 0.0:
                    n_val = max(1, int(round(n_total * self.config.val_split)))
                    n_val = min(n_val, n_total - 1)
                    split_at = n_total - n_val
                    train_x_parts.append(combined[:split_at])
                    train_y_parts.append(np.full((split_at,), label_idx, dtype=np.int64))
                    val_x_parts.append(combined[split_at:])
                    val_y_parts.append(np.full((n_val,), label_idx, dtype=np.int64))
                else:
                    train_x_parts.append(combined)
                    train_y_parts.append(np.full((n_total,), label_idx, dtype=np.int64))

        if not train_x_parts:
            raise ValueError(
                "No valid sliding-window sequences could be constructed from the extracted CSV files."
            )

        X_train = np.concatenate(train_x_parts, axis=0).astype(np.float32, copy=False)
        y_train = np.concatenate(train_y_parts, axis=0).astype(np.int64, copy=False)

        if val_x_parts:
            X_val = np.concatenate(val_x_parts, axis=0).astype(np.float32, copy=False)
            y_val = np.concatenate(val_y_parts, axis=0).astype(np.int64, copy=False)
        else:
            X_val = np.empty((0, seq_len, feature_dim), dtype=np.float32)
            y_val = np.empty((0,), dtype=np.int64)

        train_perm = rng.permutation(X_train.shape[0])
        X_train = X_train[train_perm]
        y_train = y_train[train_perm]

        label_names = build_label_names_map(
            class_names,
            raw_videos_dir=self.config.raw_videos_dir,
        )
        ext = ".pt" if self.config.output_format.lower().lstrip(".") == "pt" else ".npz"
        filename = output_filename or f"dance_dataset{ext}"
        target_path = save_processed_dataset(
            out_dir / filename,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            class_names=class_names,
            seq_len=seq_len,
            feature_dim=feature_dim,
            label_names=label_names,
        )

        return PreparedDataset(
            output_path=target_path,
            num_train_windows=int(X_train.shape[0]),
            num_val_windows=int(X_val.shape[0]),
            feature_dim=feature_dim,
            sequence_length=seq_len,
            class_names=class_names,
            label_names=label_names,
        )

    def _infer_label_from_path(self, path: Path) -> str:
        known = (
            discover_dance_classes(self.config.raw_videos_dir)
            or (self.config.class_names or FALLBACK_DANCE_CLASSES)
        )
        stem = normalize_class_key(path.stem)
        parent = normalize_class_key(path.parent.name)
        if parent in known:
            return parent
        for cls_name in known:
            cls_key = normalize_class_key(cls_name)
            if cls_key and (stem.startswith(f"{cls_key}_") or cls_key in stem):
                return cls_key
        if "_" in stem:
            prefix = normalize_class_key(stem.split("_", 1)[0])
            if prefix:
                return prefix
        return parent
