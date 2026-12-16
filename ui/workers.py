"""Cancellable QThread background workers for extraction, training, analysis, and 3D export."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from core import DANCE_CLASSES
from core.blender_retarget import BlenderLaunchConfig, launch_blender_retarget
from core.bvh_exporter import (
    BVHExportConfig,
    DEFAULT_BVH_EXPORT_DIR,
    _load_landmarks_from_csv,
    export_sequence_to_bvh,
)
from core.lstm_model import (
    DEFAULT_CHECKPOINT_PATH,
    DancePredictor,
    EvaluationReport,
    PredictionResult,
    TrainingCancelledError,
    train_model,
)
from core.preprocessor import (
    DEFAULT_PROCESSED_TENSORS_DIR,
    PosePreprocessor,
    PreprocessConfig,
    PreparedDataset,
)
from core.skeleton_kinematics import (
    KinematicsSequence,
    LoadedPoseCSV,
    POSE_SKELETON_EDGES,
    SkeletonKinematics,
    load_pose_csv,
)
from core.tracker_extractor import (
    DancerTrackerExtractor,
    ExtractionCancelledError,
    ExtractionConfig,
    ExtractionResult,
    FramePreviewPayload,
    TrackedPerson,
)

MOVEMENT_TAGS_BY_DANCE: dict[str, tuple[str, ...]] = {
    "ahidous": ("Shoulder Shimmer", "Synchronized Clap", "Lateral Group Sway"),
    "gnawa": ("Grounded Knee Dip", "Karkabou Forearm Pulse", "Rhythmic Head Swing"),
    "reggada": ("Rapid Shoulder Pulse", "Earth Stomp Cadence", "Raised Warrior Elbows"),
}


@dataclass(slots=True)
class StudioAnalysisResult:
    """Complete Stage 1-3 payload returned to the Home / Studio workspace."""

    video_path: Path
    csv_path: Path
    fps: float
    total_frames: int
    detected_frames: int
    kinematics: KinematicsSequence
    landmarks_world_3d: list[list[tuple[float, float, float]]]
    landmarks_2d: list[list[tuple[float, float, float, float]] | None]
    prediction: PredictionResult | None
    model_missing: bool
    movement_tags: tuple[str, ...]


@dataclass(slots=True)
class CSVReplayResult:
    """Payload emitted after loading an exported pose CSV for direct 3D replay."""

    csv_path: Path
    loaded_csv: LoadedPoseCSV
    kinematics: KinematicsSequence
    movement_tags: tuple[str, ...]


def _bgr_frame_to_qimage(
    frame_bgr: Any,
    tracked_people: Sequence[TrackedPerson] | None = None,
    selected_track_id: int | None = None,
    crop_bbox: tuple[int, int, int, int] | None = None,
    landmarks_norm: Sequence[tuple[float, float, float, float]] | None = None,
) -> QImage:
    """Draw tracking boxes/skeleton overlays onto a BGR frame and return a detached QImage."""
    if frame_bgr is None:
        return QImage()

    import cv2  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    canvas = np.array(frame_bgr, copy=True)
    height, width = canvas.shape[:2]
    if height <= 0 or width <= 0:
        return QImage()

    if crop_bbox is not None:
        cx1, cy1, cx2, cy2 = crop_bbox
        cv2.rectangle(canvas, (int(cx1), int(cy1)), (int(cx2), int(cy2)), (92, 92, 255), 1)

    if tracked_people:
        for person in tracked_people:
            x1, y1, x2, y2 = person.bbox_xyxy
            is_selected = selected_track_id is not None and person.track_id == selected_track_id
            color = (129, 185, 16) if is_selected else (11, 158, 245)  # BGR: green vs amber
            thickness = 3 if is_selected else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            label = f"ID #{person.track_id} ({person.confidence:.2f})"
            text_y = max(20, y1 - 8)
            cv2.putText(
                canvas,
                label,
                (max(4, x1), text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    if landmarks_norm and len(landmarks_norm) >= 33:
        points: list[tuple[int, int, float]] = []
        for lm in landmarks_norm[:33]:
            px = int(round(float(lm[0]) * width))
            py = int(round(float(lm[1]) * height))
            vis = float(lm[3]) if len(lm) > 3 else 1.0
            points.append((px, py, vis))

        for start_idx, end_idx in POSE_SKELETON_EDGES:
            x1, y1, v1 = points[start_idx]
            x2, y2, v2 = points[end_idx]
            if v1 > 0.15 and v2 > 0.15:
                cv2.line(canvas, (x1, y1), (x2, y2), (255, 196, 124), 2, cv2.LINE_AA)

        for px, py, vis in points:
            if vis > 0.15:
                cv2.circle(canvas, (px, py), 3, (129, 185, 16), -1, cv2.LINE_AA)

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimage = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return qimage.copy()


def _load_dense_world_landmarks_for_replay(
    csv_path: Path,
    log_fn: Callable[[str, str], None] | None = None,
) -> list[list[tuple[float, float, float]]]:
    """Load `(T, 33, 3)` finite world landmarks for 3D playback, filling missing frames."""
    try:
        import numpy as np  # type: ignore[import-not-found]

        preprocessor = PosePreprocessor()
        loaded = preprocessor.load_landmark_csv(csv_path)
        num_frames = int(loaded.landmarks_xyz.shape[0])
        if num_frames == 0:
            raise ValueError(f"No frames recorded in extracted CSV: {csv_path}")

        try:
            xyz, valid = preprocessor.interpolate_missing_frames(
                loaded.landmarks_xyz,
                loaded.detected_mask,
                max_gap_frames=max(num_frames, 300),
            )
        except ImportError:
            if log_fn is not None:
                log_fn(
                    "SciPy unavailable; using linear fallback interpolation for 3D pose replay.",
                    "WARNING",
                )
            return _load_landmarks_from_csv(csv_path)

        valid_indices = np.flatnonzero(valid)
        if len(valid_indices) == 0:
            raise ValueError(f"No detected pose frames found in {csv_path.name}.")

        first_valid = int(valid_indices[0])
        last_valid = int(valid_indices[-1])
        filled = np.asarray(xyz, dtype=np.float32).copy()
        for idx in range(first_valid):
            filled[idx] = filled[first_valid]
        for idx in range(last_valid + 1, num_frames):
            filled[idx] = filled[last_valid]

        # Replace any lingering NaN values safely
        if not np.all(np.isfinite(filled)):
            return _load_landmarks_from_csv(csv_path)

        return [
            [(float(pt[0]), float(pt[1]), float(pt[2])) for pt in frame]
            for frame in filled
        ]
    except ImportError:
        return _load_landmarks_from_csv(csv_path)


def _load_landmark_visibilities_from_csv(
    csv_path: Path,
    num_frames: int,
) -> list[list[float]]:
    """Read `(T, 33)` MediaPipe visibility scores from CSV, defaulting missing frames to `0.0`."""
    grid: list[list[float]] = [[0.0] * 33 for _ in range(max(0, int(num_frames)))]
    if num_frames <= 0 or not Path(csv_path).is_file():
        return grid

    with Path(csv_path).open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            try:
                frame_idx = int(row.get("frame_idx", -1))
                detected = int(row.get("detected", 0))
                lm_id = int(row.get("landmark_id", -1))
                vis = float(row.get("visibility", 0.0))
            except (TypeError, ValueError):
                continue
            if detected == 1 and 0 <= frame_idx < num_frames and 0 <= lm_id < 33:
                grid[frame_idx][lm_id] = max(0.0, min(1.0, vis)) if math.isfinite(vis) else 0.0
    return grid


class BaseWorkerThread(QThread):
    """Base QThread providing thread-safe cancellation and typed progress/log signals."""

    progress = Signal(int, str)
    status_changed = Signal(str)
    log_message = Signal(str, str)
    error = Signal(str)
    cancelled = Signal()
    result_ready = Signal(object)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cooperative cancellation for the active background task."""
        self._cancel_event.set()
        self.log_message.emit("Cancellation requested...", "WARNING")

    def is_cancelled(self) -> bool:
        """Return whether cancellation has been requested."""
        return self._cancel_event.is_set() or self.isInterruptionRequested()

    @staticmethod
    def _to_percent(current: int, total: int) -> int:
        if total <= 0:
            return 0
        return max(0, min(100, int(round((current / float(total)) * 100.0))))


class DancerDetectionWorker(BaseWorkerThread):
    """Background worker that detects/tracks dancers in a single preview frame."""

    def __init__(
        self,
        video_path: Path,
        config: ExtractionConfig,
        frame_index: int = 0,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.video_path = Path(video_path)
        self.config = config
        self.frame_index = int(frame_index)

    def run(self) -> None:
        extractor = DancerTrackerExtractor(self.config)
        try:
            self.status_changed.emit(f"Detecting dancers in {self.video_path.name}...")
            self.log_message.emit(
                f"Running person detection on '{self.video_path.name}' (frame {self.frame_index})...",
                "INFO",
            )
            frame_bgr, tracked = extractor.detect_dancers_in_frame(
                self.video_path,
                frame_index=self.frame_index,
            )
            if self.is_cancelled():
                self.cancelled.emit()
                return

            selected_id = self.config.target_track_id
            if selected_id is None and tracked:
                selected_id = tracked[0].track_id

            qimage = _bgr_frame_to_qimage(
                frame_bgr,
                tracked_people=tracked,
                selected_track_id=selected_id,
            )
            self.log_message.emit(
                f"Detected {len(tracked)} dancer(s) in '{self.video_path.name}'.",
                "SUCCESS" if tracked else "WARNING",
            )
            self.result_ready.emit(
                {
                    "image": qimage,
                    "tracked_people": tracked,
                    "video_path": self.video_path,
                }
            )
        except Exception as exc:
            self.error.emit(str(exc))
            self.log_message.emit(f"Dancer detection failed: {exc}", "ERROR")
        finally:
            extractor.close()


class ExtractionWorker(BaseWorkerThread):
    """Background QThread running single-video or batch dataset pose extraction."""

    preview_frame = Signal(object)

    def __init__(
        self,
        config: ExtractionConfig,
        *,
        video_path: Path | None = None,
        output_csv_path: Path | None = None,
        dance_label: str | None = None,
        batch_raw_root: Path | None = None,
        batch_csv_root: Path | None = None,
        overwrite: bool = True,
        preview_emit_interval_sec: float = 0.08,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.video_path = Path(video_path) if video_path is not None else None
        self.output_csv_path = Path(output_csv_path) if output_csv_path is not None else None
        self.dance_label = dance_label
        self.batch_raw_root = Path(batch_raw_root) if batch_raw_root is not None else None
        self.batch_csv_root = Path(batch_csv_root) if batch_csv_root is not None else None
        self.overwrite = bool(overwrite)
        self.preview_emit_interval_sec = float(preview_emit_interval_sec)

    def run(self) -> None:
        extractor = DancerTrackerExtractor(self.config)
        last_preview_time = 0.0

        def _on_progress(current: int, total: int, message: str) -> None:
            pct = self._to_percent(current, total)
            self.progress.emit(pct, message)
            self.status_changed.emit(message)

        def _on_log(message: str) -> None:
            level = "WARNING" if "cancelled" in message.lower() else "INFO"
            self.log_message.emit(message, level)

        def _on_frame(payload: FramePreviewPayload) -> None:
            nonlocal last_preview_time
            now = time.monotonic()
            if (now - last_preview_time) < self.preview_emit_interval_sec:
                return
            last_preview_time = now
            qimage = _bgr_frame_to_qimage(
                payload.frame_bgr,
                tracked_people=payload.tracked_people,
                selected_track_id=payload.selected_track_id,
                crop_bbox=payload.crop_bbox_xyxy,
                landmarks_norm=payload.landmarks_norm,
            )
            if not qimage.isNull():
                self.preview_frame.emit(qimage)

        try:
            if self.batch_raw_root is not None:
                csv_root = self.batch_csv_root or Path("data/extracted_csv")
                self.status_changed.emit("Starting batch dataset pose extraction...")
                results = extractor.extract_dataset_batch(
                    raw_videos_root=self.batch_raw_root,
                    output_csv_root=csv_root,
                    progress_callback=_on_progress,
                    cancel_check=self.is_cancelled,
                    cancel_event=self._cancel_event,
                    frame_callback=_on_frame,
                    log_callback=_on_log,
                    overwrite=self.overwrite,
                )
                if self.is_cancelled() or any(res.cancelled for res in results):
                    self.cancelled.emit()
                    return
                self.progress.emit(100, f"Batch extraction completed ({len(results)} files).")
                self.log_message.emit(
                    f"Batch extraction completed: {len(results)} CSV sequence(s) generated.",
                    "SUCCESS",
                )
                self.result_ready.emit(results)
            else:
                if self.video_path is None or self.output_csv_path is None:
                    raise ValueError("video_path and output_csv_path are required for single extraction.")
                self.status_changed.emit(f"Extracting 3D pose for {self.video_path.name}...")
                result: ExtractionResult = extractor.extract_video_to_csv(
                    video_path=self.video_path,
                    output_csv_path=self.output_csv_path,
                    dance_label=self.dance_label,
                    progress_callback=_on_progress,
                    frame_callback=_on_frame,
                    cancel_check=self.is_cancelled,
                    cancel_event=self._cancel_event,
                    log_callback=_on_log,
                )
                if result.cancelled or self.is_cancelled():
                    self.cancelled.emit()
                    return
                self.progress.emit(100, f"Extracted {result.output_csv_path.name}")
                self.log_message.emit(
                    f"Pose extraction complete -> {result.output_csv_path}",
                    "SUCCESS",
                )
                self.result_ready.emit(result)
        except ExtractionCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.error.emit(str(exc))
            self.log_message.emit(f"Extraction error: {exc}", "ERROR")
        finally:
            extractor.close()


class TrainingWorker(BaseWorkerThread):
    """Background QThread running Stage 2 preprocessing and PyTorch LSTM training."""

    epoch_metrics = Signal(int, int, float, float, float, float)

    def __init__(
        self,
        csv_dir: Path,
        tensors_dir: Path = DEFAULT_PROCESSED_TENSORS_DIR,
        checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
        preprocess_config: PreprocessConfig | None = None,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        epochs: int = 40,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        bidirectional: bool = False,
        device: str = "auto",
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.csv_dir = Path(csv_dir)
        self.tensors_dir = Path(tensors_dir)
        self.checkpoint_path = Path(checkpoint_path)
        self.preprocess_config = preprocess_config or PreprocessConfig()
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.bidirectional = bool(bidirectional)
        self.device = device

    def run(self) -> None:
        try:
            self.status_changed.emit("Preprocessing extracted pose CSVs...")
            self.log_message.emit(
                (
                    f"Preprocessing CSV dataset in '{self.csv_dir}' "
                    f"(seq_len={self.preprocess_config.sequence_length}, "
                    f"stride={self.preprocess_config.stride})..."
                ),
                "INFO",
            )

            preprocessor = PosePreprocessor(self.preprocess_config)

            def _prep_progress(current: int, total: int, message: str) -> None:
                pct = int(round(0.20 * self._to_percent(current, total)))
                self.progress.emit(pct, message)
                self.status_changed.emit(message)

            prepared: PreparedDataset = preprocessor.prepare_dataset(
                csv_root=self.csv_dir,
                output_dir=self.tensors_dir,
                progress_callback=_prep_progress,
            )

            if self.is_cancelled():
                self.cancelled.emit()
                return

            self.log_message.emit(
                (
                    f"Dataset prepared: {prepared.num_train_windows} train windows, "
                    f"{prepared.num_val_windows} val windows -> {prepared.output_path.name}"
                ),
                "SUCCESS",
            )
            self.status_changed.emit(f"Training DanceLSTM for {self.epochs} epochs...")

            def _on_epoch(
                epoch: int,
                total_epochs: int,
                train_loss: float,
                val_loss: float,
                train_acc: float,
                val_acc: float,
            ) -> None:
                self.epoch_metrics.emit(
                    epoch,
                    total_epochs,
                    float(train_loss),
                    float(val_loss),
                    float(train_acc),
                    float(val_acc),
                )
                pct = 20 + int(round(80.0 * (epoch / float(max(1, total_epochs)))))
                msg = (
                    f"Epoch {epoch}/{total_epochs} • "
                    f"loss={train_loss:.4f}/{val_loss:.4f} • "
                    f"acc={train_acc * 100:.1f}%/{val_acc * 100:.1f}%"
                )
                self.progress.emit(min(99, pct), msg)
                self.status_changed.emit(msg)
                self.log_message.emit(msg, "INFO")

            report: EvaluationReport = train_model(
                dataset_path=prepared.output_path,
                checkpoint_path=self.checkpoint_path,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                dropout=self.dropout,
                bidirectional=self.bidirectional,
                epochs=self.epochs,
                batch_size=self.batch_size,
                learning_rate=self.learning_rate,
                device=self.device,
                val_split=self.preprocess_config.val_split,
                cancel_event=self._cancel_event,
                cancel_check=self.is_cancelled,
                epoch_callback=_on_epoch,
            )

            if report.cancelled or self.is_cancelled():
                self.cancelled.emit()
                return

            self.progress.emit(
                100,
                f"Training finished • Best Val Acc: {report.accuracy * 100:.1f}%",
            )
            self.log_message.emit(
                (
                    f"LSTM training complete! Val Accuracy={report.accuracy * 100:.2f}%, "
                    f"Val Loss={report.loss:.4f}, Checkpoint={report.checkpoint_path}"
                ),
                "SUCCESS",
            )
            self.result_ready.emit({"prepared": prepared, "report": report})
        except TrainingCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.error.emit(str(exc))
            self.log_message.emit(f"Training failed: {exc}", "ERROR")


class StudioAnalysisWorker(BaseWorkerThread):
    """Background QThread orchestrating Stage 1 -> Stage 2 -> Stage 3 studio replay."""

    stage_changed = Signal(int)
    preview_frame = Signal(object)

    def __init__(
        self,
        video_path: Path,
        extraction_config: ExtractionConfig,
        output_csv_dir: Path,
        checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
        sequence_length: int = 60,
        stride: int = 15,
        device: str = "auto",
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.video_path = Path(video_path)
        self.extraction_config = extraction_config
        self.output_csv_dir = Path(output_csv_dir)
        self.checkpoint_path = Path(checkpoint_path)
        self.sequence_length = int(sequence_length)
        self.stride = int(stride)
        self.device = device

    def run(self) -> None:
        # Enforce preview_stride=1 internally so 2D skeleton overlays stay aligned per frame
        cfg = ExtractionConfig(
            pose_model_path=self.extraction_config.pose_model_path,
            pose_backend=self.extraction_config.pose_backend,
            yolo_model_name=self.extraction_config.yolo_model_name,
            target_track_id=self.extraction_config.target_track_id,
            crop_padding_ratio=self.extraction_config.crop_padding_ratio,
            min_detection_confidence=self.extraction_config.min_detection_confidence,
            min_tracking_confidence=self.extraction_config.min_tracking_confidence,
            device=self.extraction_config.device,
            tracking_mode=self.extraction_config.tracking_mode,
            min_pose_presence_confidence=self.extraction_config.min_pose_presence_confidence,
            yolo_confidence=self.extraction_config.yolo_confidence,
            tracker_config=self.extraction_config.tracker_config,
            preview_stride=1,
        )
        extractor = DancerTrackerExtractor(cfg)
        landmarks_2d_by_frame: dict[int, list[tuple[float, float, float, float]] | None] = {}
        last_preview_time = 0.0

        def _on_progress(current: int, total: int, message: str) -> None:
            pct = int(round(0.70 * self._to_percent(current, total)))
            self.progress.emit(pct, message)
            self.status_changed.emit(message)

        def _on_log(message: str) -> None:
            level = "WARNING" if "cancelled" in message.lower() else "INFO"
            self.log_message.emit(message, level)

        def _on_frame(payload: FramePreviewPayload) -> None:
            nonlocal last_preview_time
            landmarks_2d_by_frame[int(payload.frame_idx)] = payload.landmarks_norm
            now = time.monotonic()
            if (now - last_preview_time) < 0.08:
                return
            last_preview_time = now
            qimage = _bgr_frame_to_qimage(
                payload.frame_bgr,
                tracked_people=payload.tracked_people,
                selected_track_id=payload.selected_track_id,
                crop_bbox=payload.crop_bbox_xyxy,
                landmarks_norm=payload.landmarks_norm,
            )
            if not qimage.isNull():
                self.preview_frame.emit(qimage)

        try:
            # Stage 2 of pipeline stepper: Detection & Pose Extraction
            self.stage_changed.emit(1)
            mode_val = (
                cfg.tracking_mode.value
                if hasattr(cfg.tracking_mode, "value")
                else str(cfg.tracking_mode)
            )
            pad_pct = int(round(float(cfg.crop_padding_ratio) * 100.0))
            if cfg.target_track_id is not None:
                track_summary = f"Multi-Dancer (Track ID #{cfg.target_track_id}, {pad_pct}% padded crop)"
            elif mode_val == "multi":
                track_summary = f"Multi-Dancer (Auto Track ID, {pad_pct}% padded crop)"
            else:
                track_summary = "Single Dancer"
            backend_val = (
                cfg.pose_backend.value
                if hasattr(cfg.pose_backend, "value")
                else str(cfg.pose_backend)
            ).strip().lower()
            backend_label = "RTMW3D (WholeBody)" if backend_val == "rtmw3d" else "MediaPipe"
            self.log_message.emit(
                f"Pose engine: {backend_label} | Tracking mode: {track_summary}",
                "INFO",
            )
            self.status_changed.emit(f"Detecting dancer & 3D pose in {self.video_path.name}...")
            csv_path = self.output_csv_dir / f"_studio_{self.video_path.stem}.csv"

            extraction_res = extractor.extract_video_to_csv(
                video_path=self.video_path,
                output_csv_path=csv_path,
                dance_label=DANCE_CLASSES[0],
                progress_callback=_on_progress,
                frame_callback=_on_frame,
                cancel_check=self.is_cancelled,
                cancel_event=self._cancel_event,
                log_callback=_on_log,
            )

            if extraction_res.cancelled or self.is_cancelled():
                self.cancelled.emit()
                return

            if extraction_res.extracted_frames <= 0:
                raise RuntimeError(
                    f"No pose landmarks were detected in '{self.video_path.name}'. "
                    "Verify the performer is visible and tracking settings match the video."
                )

            # Load dense 3D world landmarks and visibility weights for jitter-free 3D animation
            self.progress.emit(74, "Preparing 3D pose trajectories...")
            landmarks_world_3d = _load_dense_world_landmarks_for_replay(
                csv_path,
                log_fn=lambda msg, lvl: self.log_message.emit(msg, lvl),
            )
            frame_total = len(landmarks_world_3d)
            visibilities = _load_landmark_visibilities_from_csv(csv_path, frame_total)
            landmarks_2d_list: list[list[tuple[float, float, float, float]] | None] = [
                landmarks_2d_by_frame.get(idx) for idx in range(frame_total)
            ]

            if self.is_cancelled():
                self.cancelled.emit()
                return

            # Stage 3 of pipeline stepper: LSTM Dance Recognition
            self.stage_changed.emit(2)
            self.progress.emit(82, "Running LSTM dance classification...")
            prediction: PredictionResult | None = None
            model_missing = False

            if not self.checkpoint_path.is_file():
                model_missing = True
                self.log_message.emit(
                    (
                        f"Trained checkpoint not found at '{self.checkpoint_path}'. "
                        "Skipping classification and generating 3D pose replay only."
                    ),
                    "WARNING",
                )
            else:
                try:
                    predictor = DancePredictor(self.checkpoint_path, device=self.device)
                    predictor.load()
                    ckpt_seq_len = self.sequence_length
                    if predictor._metadata and "seq_len" in predictor._metadata:
                        ckpt_seq_len = int(predictor._metadata["seq_len"])

                    preprocessor = PosePreprocessor(
                        PreprocessConfig(
                            sequence_length=max(1, ckpt_seq_len),
                            stride=max(1, self.stride),
                        )
                    )
                    windows = preprocessor.preprocess_csv_for_inference(csv_path, pad_short=True)
                    if getattr(windows, "shape", (0,))[0] > 0:
                        prediction = predictor.predict_sequence(windows)
                        self.log_message.emit(
                            (
                                f"LSTM prediction: {prediction.predicted_label.upper()} "
                                f"({prediction.confidence * 100:.1f}% confidence)"
                            ),
                            "SUCCESS",
                        )
                    else:
                        self.log_message.emit(
                            "Not enough valid pose frames to build classification windows.",
                            "WARNING",
                        )
                except Exception as exc:
                    model_missing = True
                    self.log_message.emit(
                        f"Classification skipped ({exc}); continuing to 3D animation.",
                        "WARNING",
                    )

            if self.is_cancelled():
                self.cancelled.emit()
                return

            # Stage 4 of pipeline stepper: 3D Kinematics & Animation
            self.stage_changed.emit(3)
            self.progress.emit(92, "Solving 13-joint 3D character kinematics...")

            if prediction is not None:
                dance_label = prediction.predicted_label
                confidence_scores = dict(prediction.class_probabilities)
                movement_tags = MOVEMENT_TAGS_BY_DANCE.get(
                    dance_label.lower(),
                    ("3D Pose Replay", "Recognized Motion"),
                )
            else:
                dance_label = "pose_only"
                confidence_scores = {cls_name: 0.0 for cls_name in DANCE_CLASSES}
                movement_tags = (
                    "Untrained Model • 3D Pose Only" if model_missing else "3D Pose Replay",
                    f"{extraction_res.extracted_frames}/{extraction_res.total_frames} Frames Tracked",
                )

            kinematics = SkeletonKinematics().landmarks_sequence_to_kinematics(
                landmarks_seq=landmarks_world_3d,
                fps=extraction_res.fps,
                dance_label=dance_label,
                source_name=self.video_path.name,
                confidence_scores=confidence_scores,
                movement_tags=movement_tags,
                visibilities=visibilities,
                smooth=True,
            )

            self.progress.emit(100, "3D character animation ready.")
            self.result_ready.emit(
                StudioAnalysisResult(
                    video_path=self.video_path,
                    csv_path=csv_path,
                    fps=extraction_res.fps,
                    total_frames=extraction_res.total_frames,
                    detected_frames=extraction_res.extracted_frames,
                    kinematics=kinematics,
                    landmarks_world_3d=landmarks_world_3d,
                    landmarks_2d=landmarks_2d_list,
                    prediction=prediction,
                    model_missing=model_missing,
                    movement_tags=movement_tags,
                )
            )
        except ExtractionCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.error.emit(str(exc))
            self.log_message.emit(f"Studio analysis error: {exc}", "ERROR")
        finally:
            extractor.close()


class CSVPoseLoadWorker(BaseWorkerThread):
    """Background QThread loading an extracted pose CSV into smoothed 3D kinematics."""

    def __init__(
        self,
        csv_path: Path,
        *,
        default_fps: float = 30.0,
        smooth: bool = True,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.csv_path = Path(csv_path)
        self.default_fps = float(default_fps)
        self.smooth = bool(smooth)

    def run(self) -> None:
        try:
            self.status_changed.emit(f"Loading pose CSV '{self.csv_path.name}'...")
            self.progress.emit(20, f"Loading pose CSV '{self.csv_path.name}'...")
            self.log_message.emit(f"Parsing exported pose CSV: {self.csv_path}", "INFO")

            loaded = load_pose_csv(self.csv_path, default_fps=self.default_fps)
            if self.is_cancelled():
                self.cancelled.emit()
                return

            self.progress.emit(
                65,
                f"Smoothing {loaded.total_frames} frames & solving 3D rig quaternions...",
            )

            label_key = loaded.dance_label.strip().lower()
            dance_tags = MOVEMENT_TAGS_BY_DANCE.get(label_key)
            if dance_tags:
                movement_tags: tuple[str, ...] = (
                    *dance_tags[:2],
                    f"{loaded.detected_frames}/{loaded.total_frames} Frames",
                    f"{loaded.fps:.1f} FPS",
                )
            else:
                movement_tags = (
                    "CSV 3D Pose Replay",
                    f"{loaded.detected_frames}/{loaded.total_frames} Frames",
                    f"{loaded.fps:.1f} FPS",
                )

            kinematics = SkeletonKinematics().landmarks_sequence_to_kinematics(
                landmarks_seq=loaded.landmarks_world,
                fps=loaded.fps,
                dance_label=loaded.dance_label,
                source_name=f"{self.csv_path.name} • {loaded.dance_label} ({loaded.total_frames} frames)",
                movement_tags=movement_tags,
                visibilities=loaded.visibilities,
                smooth=self.smooth,
            )

            if self.is_cancelled():
                self.cancelled.emit()
                return

            self.progress.emit(
                100,
                f"Loaded {self.csv_path.name} ({loaded.total_frames} frames, label: {loaded.dance_label})",
            )
            self.log_message.emit(
                (
                    f"CSV loaded into 3D viewport -> {self.csv_path.name} | "
                    f"dance_label='{loaded.dance_label}' | "
                    f"frames={loaded.total_frames} ({loaded.detected_frames} detected) | "
                    f"fps={loaded.fps:.2f}"
                ),
                "SUCCESS",
            )
            self.result_ready.emit(
                CSVReplayResult(
                    csv_path=self.csv_path,
                    loaded_csv=loaded,
                    kinematics=kinematics,
                    movement_tags=movement_tags,
                )
            )
        except Exception as exc:
            self.error.emit(str(exc))
            self.log_message.emit(f"CSV load error: {exc}", "ERROR")


class BVHExportWorker(BaseWorkerThread):
    """Background QThread writing a smoothed .bvh animation file under exports/bvh/."""

    def __init__(
        self,
        landmarks_xyz: Sequence[Sequence[Sequence[float]]],
        *,
        output_bvh_path: Path | None = None,
        fps: float = 30.0,
        dance_label: str = "dance",
        config: BVHExportConfig | None = None,
        output_dir: Path = DEFAULT_BVH_EXPORT_DIR,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.landmarks_xyz = landmarks_xyz
        self.output_bvh_path = Path(output_bvh_path) if output_bvh_path is not None else None
        self.fps = float(fps)
        self.dance_label = dance_label
        self.config = config
        self.output_dir = Path(output_dir)

    def run(self) -> None:
        try:
            self.status_changed.emit("Smoothing pose trajectories and computing BVH Euler channels...")
            self.progress.emit(35, "Writing BVH hierarchy and motion frames...")
            out_path = export_sequence_to_bvh(
                self.landmarks_xyz,
                output_bvh_path=self.output_bvh_path,
                fps=self.fps,
                dance_label=self.dance_label,
                config=self.config,
                output_dir=self.output_dir,
            )
            if self.is_cancelled():
                self.cancelled.emit()
                return
            self.progress.emit(100, f"Exported {out_path.name}")
            self.log_message.emit(f"BVH animation exported -> {out_path}", "SUCCESS")
            self.result_ready.emit(out_path)
        except Exception as exc:
            self.error.emit(str(exc))
            self.log_message.emit(f"BVH export failed: {exc}", "ERROR")


class BlenderExportWorker(BaseWorkerThread):
    """Background QThread running headless Blender 5.3.0 retargeting & Unity FBX export."""

    def __init__(self, launch_config: BlenderLaunchConfig, parent: Any = None) -> None:
        super().__init__(parent)
        self.launch_config = launch_config

    def run(self) -> None:
        proc = None
        try:
            self.status_changed.emit("Launching headless Blender 5.3.0 retarget/FBX export...")
            self.progress.emit(25, "Running Blender bpy retargeting...")
            proc = launch_blender_retarget(self.launch_config)

            while True:
                if self.is_cancelled():
                    proc.terminate()
                    self.cancelled.emit()
                    return
                ret = proc.poll()
                if ret is not None:
                    break
                time.sleep(0.15)

            if ret != 0:
                raise RuntimeError(f"Blender headless process exited with code {ret}.")

            self.progress.emit(100, "Blender retarget / FBX export completed.")
            target = self.launch_config.output_fbx_path or self.launch_config.bvh_path
            self.log_message.emit(f"Headless Blender export succeeded -> {target}", "SUCCESS")
            self.result_ready.emit(target)
        except Exception as exc:
            self.error.emit(str(exc))
            self.log_message.emit(f"Blender export failed: {exc}", "ERROR")


def sanitize_finite_landmarks(
    landmarks_3d: Sequence[Sequence[Sequence[float]]],
) -> list[list[tuple[float, float, float]]]:
    """Ensure every point in `(T, 33, 3)` is a finite float tuple."""
    clean: list[list[tuple[float, float, float]]] = []
    for frame in landmarks_3d:
        frame_pts: list[tuple[float, float, float]] = []
        for pt in frame[:33]:
            x = float(pt[0]) if math.isfinite(float(pt[0])) else 0.0
            y = float(pt[1]) if math.isfinite(float(pt[1])) else 0.0
            z = float(pt[2]) if math.isfinite(float(pt[2])) else 0.0
            frame_pts.append((x, y, z))
        clean.append(frame_pts)
    return clean


__all__ = [
    "BaseWorkerThread",
    "BlenderExportWorker",
    "BVHExportWorker",
    "CSVPoseLoadWorker",
    "CSVReplayResult",
    "DancerDetectionWorker",
    "ExtractionWorker",
    "MOVEMENT_TAGS_BY_DANCE",
    "StudioAnalysisResult",
    "StudioAnalysisWorker",
    "TrainingWorker",
    "sanitize_finite_landmarks",
]
