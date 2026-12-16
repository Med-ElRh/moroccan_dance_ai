"""Main Moroccan Dark Studio FluentWindow and 3-stage pipeline UI for Moroccan Dance AI."""

from __future__ import annotations

from datetime import datetime
from html import escape
import math
from pathlib import Path
from typing import Any, NamedTuple, Sequence

from PySide6.QtCore import QEvent, QPointF, QRect, QSize, Qt, Signal
from PySide6.QtGui import QCloseEvent, QColor, QImage, QPainter, QPen, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    ComboBox,
    DoubleSpinBox,
    FluentIcon,
    FluentWindow,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    MessageBox,
    NavigationItemPosition,
    PlainTextEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    Slider,
    SmoothScrollArea,
    SpinBox,
    TableWidget,
    TogglePushButton,
    TransparentPushButton,
    TransparentToolButton,
)

from core import (
    APP_NAME,
    NUM_POSE_LANDMARKS,
    build_label_names_map,
    discover_class_folders,
    get_display_label,
    load_label_mapping,
    normalize_class_key,
    save_label_mapping,
)
from core.blender_retarget import (
    BlenderLaunchConfig,
    find_blender_executable,
    launch_blender_retarget,
)
from core.bvh_exporter import BVHExportConfig
from core.exmr_importer import ExMRClip, load_exmr_npz
from core.lstm_model import EvaluationReport
from core.preprocessor import PreprocessConfig
from core.skeleton_kinematics import (
    JOINT_NAMES,
    KinematicsSequence,
    POSE_SKELETON_EDGES,
    SkeletonKinematics,
)
from core.tracker_extractor import (
    ExtractionConfig,
    ExtractionResult,
    PoseBackend,
    TrackedPerson,
    TrackingMode,
    default_pose_backend,
    get_tracked_boxes_for_video,
    is_rtmlib_available,
)
from ui.studio_workspace import draw_smplx_2d_overlay, find_paired_exmr_video
from ui.theme import (
    Palette,
    StatusBadge,
    StudioSimpleCard,
    create_badge,
    create_card,
    create_khatam_icon,
    create_section_header,
    paint_khatam_star,
    repolish,
    style_fluent_title_bar,
)
from ui.viewer_3d import CAMERA_PRESETS, CharacterViewer3D, DEFAULT_SMOOTHING_PERCENT
from ui.workers import (
    BlenderExportWorker,
    BVHExportWorker,
    CSVPoseLoadWorker,
    CSVReplayResult,
    DancerDetectionWorker,
    ExtractionWorker,
    StudioAnalysisResult,
    StudioAnalysisWorker,
    TrainingWorker,
    sanitize_finite_landmarks,
)

from PySide6.QtGui import QIcon

PROCEDURAL_DEMO_CLASSES: tuple[str, ...] = ("ahidous", "gnawa", "reggada")
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})
PIPELINE_STAGES: tuple[str, ...] = (
    "1. Video",
    "2. Detection",
    "3. Recognition",
    "4. 3D Animation",
)


class NavSection(NamedTuple):
    """Metadata describing a Fluent navigation page."""

    nav_label: str
    object_name: str


NAV_SECTIONS: tuple[NavSection, ...] = (
    NavSection(nav_label="Home / Studio", object_name="StudioPage"),
    NavSection(nav_label="Dance Analysis", object_name="DanceAnalysisPage"),
    NavSection(nav_label="3D Model", object_name="Model3DPage"),
    NavSection(nav_label="Dataset", object_name="DatasetPage"),
    NavSection(nav_label="Settings", object_name="SettingsPage"),
)

LOG_LEVEL_COLORS: dict[str, str] = {
    "INFO": Palette.TEXT_SECONDARY,
    "SUCCESS": Palette.SUCCESS,
    "WARN": Palette.BRASS,
    "WARNING": Palette.BRASS,
    "ERROR": Palette.ERROR,
}


def detect_compute_device() -> tuple[str, str]:
    """Detect whether PyTorch CUDA acceleration is available without failing if absent."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return ("CPU Mode", "neutral")

    try:
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return (f"CUDA: {gpu_name}", "success")
    except Exception:
        pass
    return ("CPU Mode", "neutral")


def detect_model_status(models_dir: Path, preferred_ckpt: Path | None = None) -> tuple[str, str]:
    """Check whether a trained LSTM checkpoint exists under models/ or preferred path."""
    if preferred_ckpt is not None and preferred_ckpt.is_file():
        return (f"LSTM: {preferred_ckpt.name}", "success")
    if models_dir.is_dir():
        checkpoints = [*models_dir.glob("*.pt"), *models_dir.glob("*.pth")]
        if checkpoints:
            return (f"LSTM: {checkpoints[0].name}", "success")
    return ("No LSTM Model", "warning")


def detect_pose_task_status(
    pose_task_path: Path,
    pose_backend: PoseBackend | str | None = None,
) -> tuple[str, str]:
    """Return active pose backend readiness badge text and variant."""
    if isinstance(pose_backend, PoseBackend):
        backend_key = pose_backend.value
    elif pose_backend is not None and str(pose_backend).strip():
        backend_key = str(pose_backend).strip().lower()
    else:
        backend_key = default_pose_backend().value

    if backend_key == PoseBackend.RTMW3D.value:
        if is_rtmlib_available():
            return ("RTMW3D Ready", "success")
        if pose_task_path.is_file():
            return ("MediaPipe Ready (Fallback)", "warning")
        return ("Pose Engine Missing", "warning")

    if pose_task_path.is_file():
        return ("MediaPipe Ready", "success")
    return ("MediaPipe Task Missing", "warning")


def count_videos_in_folder(folder: Path) -> int:
    """Count video files inside a dance class directory."""
    if not folder.is_dir():
        return 0
    return sum(
        1
        for entry in folder.iterdir()
        if entry.is_file() and entry.suffix.lower() in VIDEO_EXTENSIONS
    )


def count_extracted_csvs(folder: Path) -> int:
    """Count extracted training CSV files inside data/extracted_csv/."""
    if not folder.is_dir():
        return 0
    return sum(
        1
        for entry in folder.rglob("*.csv")
        if entry.is_file() and not entry.name.startswith("_studio_")
    )


def _format_seconds(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def _body_label(text: str, parent: QWidget | None = None) -> BodyLabel:
    """Create a primary-contrast Fluent BodyLabel (#F3EFEA)."""
    lbl = BodyLabel(text, parent)
    lbl.setTextColor(Palette.TEXT_PRIMARY, Palette.TEXT_PRIMARY)
    return lbl


def _muted_label(text: str, parent: QWidget | None = None) -> CaptionLabel:
    """Create a muted-contrast Fluent CaptionLabel (#9E958C)."""
    lbl = CaptionLabel(text, parent)
    lbl.setTextColor(Palette.TEXT_MUTED, Palette.TEXT_MUTED)
    return lbl


class PipelineStepper(QFrame):
    """Top 4-stage pipeline bar with runtime status badges."""

    stage_clicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PipelineStepper")
        self.setFixedHeight(44)
        self._active_stage: int = 0
        self._pills: list[QPushButton] = []

        layout = QHBoxLayout(self)
        layout.setContentsMargins(24, 4, 24, 4)
        layout.setSpacing(8)

        prefix = _muted_label("Pipeline", self)
        prefix.setContentsMargins(0, 0, 4, 0)
        layout.addWidget(prefix)

        for idx, stage_label in enumerate(PIPELINE_STAGES):
            pill = QPushButton(stage_label, self)
            pill.setObjectName("StepPill")
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            pill.clicked.connect(lambda _checked=False, stage=idx: self._on_pill_clicked(stage))
            layout.addWidget(pill)
            self._pills.append(pill)

            if idx < len(PIPELINE_STAGES) - 1:
                sep = _muted_label("/", self)
                sep.setObjectName("StepArrow")
                layout.addWidget(sep)

        layout.addStretch(1)

        self.device_badge: StatusBadge = create_badge("CPU Mode", variant="neutral", parent=self)
        self.model_badge: StatusBadge = create_badge("No LSTM Model", variant="warning", parent=self)
        self.pose_badge: StatusBadge = create_badge("RTMW3D Ready" if is_rtmlib_available() else "MediaPipe Ready", variant="neutral", parent=self)
        self.stage_hint: StatusBadge = create_badge("Stage 1 of 4", variant="brass", parent=self)

        layout.addWidget(self.device_badge)
        layout.addWidget(self.model_badge)
        layout.addWidget(self.pose_badge)
        layout.addWidget(self.stage_hint)
        self.set_active_stage(0)

    def _on_pill_clicked(self, stage_idx: int) -> None:
        self.set_active_stage(stage_idx)
        self.stage_clicked.emit(stage_idx)

    def set_active_stage(self, stage_idx: int) -> None:
        """Update completed/active/pending states across the 4 pipeline steps."""
        clamped = max(0, min(stage_idx, len(self._pills) - 1))
        self._active_stage = clamped

        for idx, pill in enumerate(self._pills):
            if idx < clamped:
                state = "completed"
            elif idx == clamped:
                state = "active"
            else:
                state = "pending"
            pill.setProperty("stepState", state)
            repolish(pill)

        self.stage_hint.set_status(
            f"Stage {clamped + 1} of {len(self._pills)}",
            variant="success" if clamped == len(self._pills) - 1 else "brass",
        )


class LogDrawer(QFrame):
    """Collapsible bottom drawer displaying timestamped worker and application logs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("LogDrawer")
        self._expanded: bool = True
        self._entry_count: int = 0

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        header = QFrame(self)
        header.setObjectName("LogHeader")
        header.setFixedHeight(36)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 4, 20, 4)
        header_layout.setSpacing(8)

        self._icon_expanded = FluentIcon.CHEVRON_DOWN_MED.colored(
            QColor(Palette.TEXT_PRIMARY),
            QColor(Palette.TEXT_PRIMARY),
        )
        self._icon_collapsed = FluentIcon.CHEVRON_RIGHT.colored(
            QColor(Palette.TEXT_PRIMARY),
            QColor(Palette.TEXT_PRIMARY),
        )
        self.toggle_btn = TransparentToolButton(self._icon_expanded, header)
        self.toggle_btn.setFixedSize(28, 28)
        self.toggle_btn.setIconSize(QSize(12, 12))
        self.toggle_btn.setToolTip("Collapse or expand activity log drawer")
        self.toggle_btn.clicked.connect(self.toggle_expanded)
        header_layout.addWidget(self.toggle_btn)

        header_title = _body_label("Activity Logs", header)
        header_title.setObjectName("LogHeaderTitle")
        header_layout.addWidget(header_title)

        self.count_badge = create_badge("0 entries", variant="neutral", parent=header)
        header_layout.addWidget(self.count_badge)
        header_layout.addStretch(1)

        self.clear_btn = TransparentPushButton("Clear", header)
        self.clear_btn.setFixedHeight(26)
        self.clear_btn.clicked.connect(self.clear_logs)
        header_layout.addWidget(self.clear_btn)

        root_layout.addWidget(header)

        self.console_container = QWidget(self)
        console_layout = QVBoxLayout(self.console_container)
        console_layout.setContentsMargins(20, 0, 20, 12)
        console_layout.setSpacing(0)

        self.console = PlainTextEdit(self.console_container)
        self.console.setObjectName("LogConsole")
        self.console.setReadOnly(True)
        self.console.setFixedHeight(140)
        self.console.setPlaceholderText("Pipeline events and worker diagnostics appear here")
        console_layout.addWidget(self.console)

        root_layout.addWidget(self.console_container)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self.console_container.setVisible(self._expanded)
        self.toggle_btn.setIcon(self._icon_expanded if self._expanded else self._icon_collapsed)

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    def append_log(self, message: str, level: str = "INFO") -> None:
        normalized_level = level.upper().strip() or "INFO"
        level_color = LOG_LEVEL_COLORS.get(normalized_level, Palette.TEXT_SECONDARY)
        timestamp = datetime.now().strftime("%H:%M:%S")
        safe_message = escape(message)
        html_line = (
            f'<span style="color:{Palette.TEXT_MUTED};">[{timestamp}]</span> '
            f'<span style="color:{level_color}; font-weight:600;">[{normalized_level}]</span> '
            f'<span style="color:{Palette.TEXT_PRIMARY};">{safe_message}</span>'
        )
        self.console.appendHtml(html_line)
        self._entry_count += 1
        noun = "entry" if self._entry_count == 1 else "entries"
        self.count_badge.set_status(f"{self._entry_count} {noun}", variant="neutral")

    def clear_logs(self) -> None:
        self.console.clear()
        self._entry_count = 0
        self.count_badge.set_status("0 entries", variant="neutral")


class VideoPoseCanvas(QFrame):
    """Aspect-preserved 2D video and MediaPipe skeleton preview synchronized with 3D playback."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StageSurface")
        self.setMinimumSize(180, 72)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._live_pixmap: QPixmap | None = None
        self._video_path: Path | None = None
        self._video_cap: Any = None
        self._cv2: Any = None
        self._last_read_idx: int = -1
        self._video_frame_count: int = 0
        self._video_frame_size: tuple[int, int] = (0, 0)
        self._cached_frame_idx: int = -1
        self._cached_frame_bgr: Any = None
        self._cached_video_pixmap: QPixmap | None = None
        self._cached_pixmap_target_size: tuple[int, int, float] = (0, 0, 1.0)

        self._landmarks_2d: list[list[tuple[float, float, float, float]] | None] = []
        self._landmarks_3d: Sequence[Sequence[Sequence[float]]] = []
        self._exmr_joints_2d: Any = None
        self._exmr_bbx_xyxy: Any = None
        self._overlay_enabled: bool = True
        self._active_track_id: int | None = None
        self._tracked_boxes_norm: list[tuple[float, float, float, float] | None] = []
        self._current_idx: int = 0
        self._status_overlay: str = "Import a video, load an extracted CSV, import ExMR (.npz), or preview a demo dance"

    def set_overlay_enabled(self, enabled: bool) -> None:
        """Toggle 2D skeleton and bounding box overlay visibility."""
        self._overlay_enabled = bool(enabled)
        self.update()

    def set_status_overlay(self, text: str) -> None:
        self._status_overlay = text
        self.update()

    def _display_dpr(self) -> float:
        try:
            dpr = float(self.devicePixelRatioF())
        except Exception:
            dpr = 1.0
        return dpr if math.isfinite(dpr) and dpr > 0.0 else 1.0

    def _target_display_size(self) -> tuple[int, int, float]:
        inner = self.rect().adjusted(4, 4, -4, -4)
        dpr = self._display_dpr()
        phys_w = max(1, int(round(max(1, inner.width()) * dpr)))
        phys_h = max(1, int(round(max(1, inner.height()) * dpr)))
        return (phys_w, phys_h, round(dpr, 3))

    def _get_cv2(self) -> Any:
        if self._cv2 is None:
            try:
                import cv2  # type: ignore[import-not-found]
            except ImportError:
                return None
            self._cv2 = cv2
        return self._cv2

    def _bgr_to_scaled_pixmap(
        self,
        frame_bgr: Any,
        target_spec: tuple[int, int, float],
    ) -> QPixmap | None:
        """Downscale a BGR numpy frame to HiDPI physical pixels with `cv2.INTER_AREA`."""
        cv2 = self._get_cv2()
        if cv2 is None or frame_bgr is None:
            return None
        src_h, src_w = frame_bgr.shape[:2]
        if src_h <= 0 or src_w <= 0:
            return None

        phys_max_w, phys_max_h, dpr = target_spec
        max_w = max(1, int(phys_max_w))
        max_h = max(1, int(phys_max_h))
        safe_dpr = dpr if math.isfinite(dpr) and dpr > 0.0 else 1.0

        # Preserve aspect ratio and never upscale past native source resolution.
        scale = min(max_w / float(src_w), max_h / float(src_h))
        if scale < 1.0:
            dst_w = max(1, int(round(src_w * scale)))
            dst_h = max(1, int(round(src_h * scale)))
            resized_bgr = cv2.resize(frame_bgr, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
        else:
            resized_bgr = frame_bgr

        if resized_bgr.ndim == 2:
            rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_GRAY2RGB)
        elif resized_bgr.shape[2] == 4:
            rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

        h, w = rgb.shape[:2]
        qimage = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage)
        pixmap.setDevicePixelRatio(safe_dpr)
        return pixmap

    def set_live_qimage(self, qimage: QImage) -> None:
        """Display a live annotated frame emitted by a background extraction worker."""
        if qimage.isNull():
            return
        phys_max_w, phys_max_h, dpr = self._target_display_size()
        if qimage.width() > phys_max_w or qimage.height() > phys_max_h:
            qimage = qimage.scaled(
                phys_max_w,
                phys_max_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        pixmap = QPixmap.fromImage(qimage)
        pixmap.setDevicePixelRatio(dpr)
        self._live_pixmap = pixmap
        self.update()

    def clear(self) -> None:
        self.release_capture()
        self._live_pixmap = None
        self._video_path = None
        self._video_frame_count = 0
        self._video_frame_size = (0, 0)
        self._cached_frame_idx = -1
        self._cached_frame_bgr = None
        self._cached_video_pixmap = None
        self._cached_pixmap_target_size = (0, 0, 1.0)
        self._landmarks_2d = []
        self._landmarks_3d = []
        self._exmr_joints_2d = None
        self._exmr_bbx_xyxy = None
        self._active_track_id = None
        self._tracked_boxes_norm = []
        self._current_idx = 0
        self._status_overlay = "Import a video, load an extracted CSV, import ExMR (.npz), or preview a demo dance"
        self.update()

    def release_capture(self) -> None:
        if self._video_cap is not None:
            try:
                self._video_cap.release()
            except Exception:
                pass
            self._video_cap = None
            self._last_read_idx = -1

    def set_video_preview(self, video_path: Path) -> None:
        """Show the initial frame of a newly imported video before analysis begins."""
        self.clear()
        self._video_path = Path(video_path)
        self._status_overlay = f"Loaded {self._video_path.name} — Click Run Analysis to extract and classify"
        self._load_video_frame_pixmap(0)
        self.update()

    def set_sequence_data(
        self,
        video_path: Path | None,
        landmarks_2d: Sequence[Sequence[tuple[float, float, float, float]] | None] | None,
        landmarks_3d: Sequence[Sequence[Sequence[float]]],
        source_label: str = "",
    ) -> None:
        """Attach video + aligned 2D/3D pose landmarks for interactive scrubbing."""
        self.release_capture()
        self._live_pixmap = None
        self._video_frame_count = 0
        self._video_frame_size = (0, 0)
        self._cached_frame_idx = -1
        self._cached_frame_bgr = None
        self._cached_video_pixmap = None
        self._cached_pixmap_target_size = (0, 0, 1.0)
        self._video_path = Path(video_path) if video_path is not None else None
        self._landmarks_2d = [list(item) if item is not None else None for item in (landmarks_2d or [])]
        self._landmarks_3d = landmarks_3d
        self._exmr_joints_2d = None
        self._exmr_bbx_xyxy = None
        self._active_track_id = None
        self._tracked_boxes_norm = []
        if self._video_path is not None:
            cached_boxes = get_tracked_boxes_for_video(self._video_path)
            if cached_boxes is not None:
                self._active_track_id, self._tracked_boxes_norm = cached_boxes
        self._current_idx = 0
        self._status_overlay = source_label
        if self._video_path is not None:
            self._load_video_frame_pixmap(0)
        self.update()

    def set_exmr_data(
        self,
        video_path: Path | None,
        joints_2d: Any,
        bbx_xyxy: Any = None,
        source_label: str = "",
    ) -> None:
        """Attach an ExMR clip's 2D joints/bbox and optional paired video for 1:1 synced scrubbing."""
        self.release_capture()
        self._live_pixmap = None
        self._video_frame_count = 0
        self._video_frame_size = (0, 0)
        self._cached_frame_idx = -1
        self._cached_frame_bgr = None
        self._cached_video_pixmap = None
        self._cached_pixmap_target_size = (0, 0, 1.0)
        self._video_path = Path(video_path) if video_path is not None else None
        self._landmarks_2d = []
        self._landmarks_3d = []
        self._active_track_id = None
        self._tracked_boxes_norm = []
        self._exmr_joints_2d = joints_2d
        self._exmr_bbx_xyxy = bbx_xyxy
        self._current_idx = 0
        self._status_overlay = source_label
        if self._video_path is not None:
            self._load_video_frame_pixmap(0)
        self.update()

    def set_frame_index(self, frame_idx: int) -> None:
        """Update displayed frame and 2D pose overlay synchronously with 3D scrubbing."""
        target_idx = max(0, int(frame_idx))
        video_target = (
            min(target_idx, self._video_frame_count - 1)
            if self._video_frame_count > 0
            else target_idx
        )
        if (
            self._live_pixmap is None
            and target_idx == self._current_idx
            and (self._video_path is None or self._cached_frame_idx == video_target)
        ):
            return
        self._live_pixmap = None
        self._current_idx = target_idx
        if not self.isVisible():
            return
        if self._video_path is not None:
            self._load_video_frame_pixmap(self._current_idx)
        self.update()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if self._video_path is not None and self._cached_frame_idx != self._current_idx:
            self._load_video_frame_pixmap(self._current_idx)
            self.update()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._cached_frame_bgr is not None and self._live_pixmap is None:
            target_size = self._target_display_size()
            if target_size != self._cached_pixmap_target_size:
                pixmap = self._bgr_to_scaled_pixmap(self._cached_frame_bgr, target_size)
                if pixmap is not None:
                    self._cached_video_pixmap = pixmap
                    self._cached_pixmap_target_size = target_size

    def _load_video_frame_pixmap(self, frame_idx: int) -> None:
        if self._video_path is None or not self._video_path.is_file():
            return
        cv2 = self._get_cv2()
        if cv2 is None:
            return

        if self._video_cap is None:
            cap = cv2.VideoCapture(str(self._video_path))
            if not cap.isOpened():
                cap.release()
                return
            self._video_cap = cap
            self._last_read_idx = -1
            self._video_frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

        read_idx = max(0, int(frame_idx))
        if self._video_frame_count > 0:
            read_idx = min(read_idx, self._video_frame_count - 1)

        target_size = self._target_display_size()
        if (
            self._cached_frame_idx == read_idx
            and self._cached_video_pixmap is not None
            and self._cached_pixmap_target_size == target_size
        ):
            return
        if self._cached_frame_idx == read_idx and self._cached_frame_bgr is not None:
            pixmap = self._bgr_to_scaled_pixmap(self._cached_frame_bgr, target_size)
            if pixmap is not None:
                self._cached_video_pixmap = pixmap
                self._cached_pixmap_target_size = target_size
            return

        delta = read_idx - self._last_read_idx
        if delta == 1:
            # Next sequential frame is already ready at the capture cursor.
            pass
        elif 2 <= delta <= 4:
            # Small forward skip (1-3 skipped frames): cap.grab() avoids costly keyframe seeks.
            grab_ok = True
            for _ in range(delta - 1):
                if not self._video_cap.grab():
                    grab_ok = False
                    break
            if not grab_ok:
                self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, read_idx)
        else:
            self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, read_idx)

        ok, frame_bgr = self._video_cap.read()
        if not ok or frame_bgr is None:
            self._last_read_idx = -2
            return
        self._last_read_idx = read_idx
        self._cached_frame_bgr = frame_bgr
        self._video_frame_size = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))

        pixmap = self._bgr_to_scaled_pixmap(frame_bgr, target_size)
        if pixmap is None:
            return
        self._cached_frame_idx = read_idx
        self._cached_video_pixmap = pixmap
        self._cached_pixmap_target_size = target_size

    def paintEvent(self, event: Any) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        inner = self.rect().adjusted(4, 4, -4, -4)
        if inner.width() <= 0 or inner.height() <= 0:
            return
        painter.fillRect(inner, QColor(Palette.BG_STAGE))

        pixmap = self._live_pixmap if self._live_pixmap is not None else self._cached_video_pixmap
        if pixmap is not None and not pixmap.isNull():
            fitted = pixmap.size().scaled(inner.size(), Qt.AspectRatioMode.KeepAspectRatio)
            x = inner.x() + (inner.width() - fitted.width()) // 2
            y = inner.y() + (inner.height() - fitted.height()) // 2
            target_rect = QRect(x, y, fitted.width(), fitted.height())
            painter.drawPixmap(target_rect, pixmap)

            if self._live_pixmap is None and self._overlay_enabled:
                if self._exmr_joints_2d is not None:
                    if 0 <= self._current_idx < len(self._exmr_joints_2d):
                        bbx_frame = (
                            self._exmr_bbx_xyxy[self._current_idx]
                            if (
                                self._exmr_bbx_xyxy is not None
                                and self._current_idx < len(self._exmr_bbx_xyxy)
                            )
                            else None
                        )
                        draw_smplx_2d_overlay(
                            painter,
                            target_rect,
                            self._exmr_joints_2d[self._current_idx],
                            self._video_frame_size,
                            bbx_frame,
                            show_bbox=True,
                        )
                else:
                    if 0 <= self._current_idx < len(self._tracked_boxes_norm):
                        active_box = self._tracked_boxes_norm[self._current_idx]
                        if active_box is not None:
                            self._draw_active_track_box(
                                painter,
                                target_rect,
                                active_box,
                                self._active_track_id,
                            )
                    if 0 <= self._current_idx < len(self._landmarks_2d):
                        lm_frame = self._landmarks_2d[self._current_idx]
                        if lm_frame and len(lm_frame) >= NUM_POSE_LANDMARKS:
                            self._draw_norm_skeleton(painter, target_rect, lm_frame)
            return

        # ExMR 3D-only mode (no paired video): draw auto-fitted 2D SMPL-X preview when overlay is active
        if self._exmr_joints_2d is not None and 0 <= self._current_idx < len(self._exmr_joints_2d):
            if self._overlay_enabled:
                draw_smplx_2d_overlay(
                    painter,
                    inner.adjusted(16, 28, -16, -16),
                    self._exmr_joints_2d[self._current_idx],
                    None,
                    None,
                    show_bbox=False,
                )
            if self._status_overlay:
                painter.setPen(QColor(Palette.TEXT_MUTED))
                painter.drawText(
                    inner.adjusted(12, 8, -12, -8),
                    Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                    self._status_overlay,
                )
            return

        # No video frame pixmap -> draw 3D world projection if a CSV/demo sequence is active
        if 0 <= self._current_idx < len(self._landmarks_3d):
            self._draw_world_skeleton_projection(painter, inner, self._landmarks_3d[self._current_idx])
            if self._status_overlay:
                painter.setPen(QColor(Palette.TEXT_MUTED))
                painter.drawText(
                    inner.adjusted(12, 8, -12, -8),
                    Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                    self._status_overlay,
                )
            return

        # Empty-state placeholder with single subtle Khatam motif
        center_x = inner.center().x()
        center_y = inner.center().y() - 28
        paint_khatam_star(painter, center_x, center_y, 28.0, color=Palette.BORDER, stroke_width=1.5)
        painter.setPen(QColor(Palette.TEXT_MUTED))
        pad_x = min(24, max(8, inner.width() // 10))
        text_w = max(40, inner.width() - 2 * pad_x)
        text_h = max(48, inner.bottom() - int(center_y + 38) - 8)
        text_rect = QRect(inner.x() + pad_x, int(center_y + 38), text_w, text_h)
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap,
            self._status_overlay,
        )

    @staticmethod
    def _draw_active_track_box(
        painter: QPainter,
        target_rect: QRect,
        bbox_norm: tuple[float, float, float, float],
        track_id: int | None,
    ) -> None:
        """Draw a subtle 1px terracotta active-dancer box with compact `ID #X` tag."""
        w = float(target_rect.width())
        h = float(target_rect.height())
        ox = float(target_rect.x())
        oy = float(target_rect.y())

        bx1 = max(target_rect.left(), min(target_rect.right(), int(round(ox + float(bbox_norm[0]) * w))))
        by1 = max(target_rect.top(), min(target_rect.bottom(), int(round(oy + float(bbox_norm[1]) * h))))
        bx2 = max(target_rect.left(), min(target_rect.right(), int(round(ox + float(bbox_norm[2]) * w))))
        by2 = max(target_rect.top(), min(target_rect.bottom(), int(round(oy + float(bbox_norm[3]) * h))))
        if bx2 <= bx1 + 2 or by2 <= by1 + 2:
            return

        painter.save()
        terracotta = QColor("#C85D3B")
        pen = QPen(terracotta, 1.0)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRect(bx1, by1, bx2 - bx1, by2 - by1))

        label = f"ID #{track_id}" if track_id is not None else "Active"
        font = painter.font()
        font.setPixelSize(10)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        badge_w = fm.horizontalAdvance(label) + 8
        badge_h = fm.height() + 2

        badge_x = max(target_rect.left(), min(bx1, target_rect.right() - badge_w))
        badge_y = by1 - badge_h if (by1 - badge_h) >= target_rect.top() else (by1 + 1)
        badge_rect = QRect(badge_x, badge_y, badge_w, badge_h)
        painter.fillRect(badge_rect, QColor(200, 93, 59, 210))
        painter.setPen(QColor("#F3EFEA"))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, label)
        painter.restore()

    @staticmethod
    def _draw_norm_skeleton(
        painter: QPainter,
        target_rect: QRect,
        landmarks_norm: Sequence[tuple[float, float, float, float]],
    ) -> None:
        pts: list[tuple[float, float, float]] = []
        w = float(target_rect.width())
        h = float(target_rect.height())
        ox = float(target_rect.x())
        oy = float(target_rect.y())
        for lm in landmarks_norm[:NUM_POSE_LANDMARKS]:
            vis = float(lm[3]) if len(lm) > 3 else 1.0
            pts.append((ox + float(lm[0]) * w, oy + float(lm[1]) * h, vis))

        painter.setPen(QPen(QColor(Palette.ACCENT), 2.0))
        for a, b in POSE_SKELETON_EDGES:
            x1, y1, v1 = pts[a]
            x2, y2, v2 = pts[b]
            if v1 > 0.15 and v2 > 0.15:
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        painter.setBrush(QColor(Palette.SUCCESS))
        painter.setPen(Qt.PenStyle.NoPen)
        for px, py, vis in pts:
            if vis > 0.15:
                painter.drawEllipse(QPointF(px, py), 3.0, 3.0)

    @staticmethod
    def _draw_world_skeleton_projection(
        painter: QPainter,
        bounds: QRect,
        landmarks_33x3: Sequence[Sequence[float]],
    ) -> None:
        if len(landmarks_33x3) < NUM_POSE_LANDMARKS:
            return

        painter.setPen(QPen(QColor(Palette.BORDER), 1.0))
        cx = bounds.center().x()
        cy = bounds.center().y() + int(bounds.height() * 0.04)
        scale = min(bounds.width(), bounds.height()) * 0.40
        painter.drawLine(bounds.left() + 24, cy + int(scale * 0.92), bounds.right() - 24, cy + int(scale * 0.92))

        pts_2d: list[QPointF] = []
        for lm in landmarks_33x3[:NUM_POSE_LANDMARKS]:
            x = float(lm[0]) if math.isfinite(float(lm[0])) else 0.0
            y = float(lm[1]) if math.isfinite(float(lm[1])) else 0.0
            pts_2d.append(QPointF(cx + x * scale, cy + y * scale))

        painter.setPen(QPen(QColor(Palette.ACCENT), 2.2))
        for a, b in POSE_SKELETON_EDGES:
            painter.drawLine(pts_2d[a], pts_2d[b])

        painter.setBrush(QColor(Palette.SUCCESS))
        painter.setPen(Qt.PenStyle.NoPen)
        for pt in pts_2d:
            painter.drawEllipse(pt, 3.2, 3.2)


class StudioView(QWidget):
    """Home / Studio workspace: 2D Pose Preview, Live 3D Character Viewport & Classification Summary."""

    stage_clicked = Signal(int)
    stage_changed = Signal(int)
    log_message = Signal(str, str)
    import_video_clicked = Signal()
    load_csv_clicked = Signal()
    import_exmr_clicked = Signal()
    detect_dancers_clicked = Signal()
    pose_backend_changed = Signal(str)
    run_analysis_clicked = Signal()
    cancel_analysis_clicked = Signal()
    load_demo_clicked = Signal(str)
    reset_studio_clicked = Signal()
    export_bvh_clicked = Signal()
    open_blender_clicked = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        classes: Sequence[str] = (),
        label_names: dict[str, str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("StudioPage")
        self._total_frames: int = 0
        self._fps: float = 30.0
        self._classes: tuple[str, ...] = tuple(classes)
        self._label_names: dict[str, str] = dict(label_names or {})
        self._class_bars: dict[str, ProgressBar] = {}
        self._class_pct_labels: dict[str, QLabel] = {}
        self._class_name_labels: dict[str, QLabel] = {}
        self._bars_widget: QWidget | None = None
        self._bars_layout: QGridLayout | None = None
        self._3d_expanded: bool = False
        self._pre_expand_left_visible: bool = True
        self._pre_expand_main_sizes: list[int] | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 12, 20, 12)
        root.setSpacing(12)

        # Single Slim Top Studio Action Bar
        toolbar_card = StudioSimpleCard(self)
        source_row = QHBoxLayout(toolbar_card)
        source_row.setContentsMargins(16, 10, 16, 10)
        source_row.setSpacing(8)

        self.import_btn = PushButton(FluentIcon.VIDEO, "Import Video", toolbar_card)
        self.import_btn.clicked.connect(self.import_video_clicked.emit)
        source_row.addWidget(self.import_btn)

        self.load_csv_btn = PushButton(FluentIcon.DOCUMENT, "Load CSV to 3D", toolbar_card)
        self.load_csv_btn.setToolTip("Load an extracted pose CSV from data/extracted_csv/ directly into the 3D viewport")
        self.load_csv_btn.clicked.connect(self.load_csv_clicked.emit)
        source_row.addWidget(self.load_csv_btn)

        self.import_exmr_btn = PushButton(FluentIcon.FOLDER, "Import ExMR (.npz)", toolbar_card)
        self.import_exmr_btn.setToolTip(
            "Import an offline ExMR SMPL-X results.npz file directly into synced 2D/3D playback"
        )
        self.import_exmr_btn.setStyleSheet(
            f"PushButton {{ background-color: {Palette.BG_SURFACE}; color: {Palette.TEXT_PRIMARY}; "
            f"border: 1px solid {Palette.ACCENT}; border-radius: 6px; padding: 5px 12px; }}"
            f"PushButton:hover {{ background-color: {Palette.CRIMSON_SOFT}; border-color: {Palette.ACCENT_HOVER}; }}"
            f"PushButton:pressed {{ background-color: {Palette.ACCENT_PRESSED}; border-color: {Palette.ACCENT_PRESSED}; }}"
        )
        self.import_exmr_btn.clicked.connect(self.import_exmr_clicked.emit)
        source_row.addWidget(self.import_exmr_btn)

        self.video_badge = create_badge("No Video Loaded", variant="neutral", parent=toolbar_card)
        self.video_badge.setMaximumWidth(240)
        source_row.addWidget(self.video_badge)

        source_row.addStretch(1)

        self.demo_combo = ComboBox(toolbar_card)
        self.demo_combo.setMinimumWidth(145)
        for cls_name in PROCEDURAL_DEMO_CLASSES:
            display = get_display_label(cls_name, self._label_names)
            self.demo_combo.addItem(f"{display} Demo", userData=cls_name)
        source_row.addWidget(self.demo_combo)

        self.load_demo_btn = TransparentPushButton(FluentIcon.PLAY, "Preview Demo 3D", toolbar_card)
        self.load_demo_btn.clicked.connect(
            lambda: self.load_demo_clicked.emit(str(self.demo_combo.currentData()))
        )
        source_row.addWidget(self.load_demo_btn)

        self.run_analysis_btn = PrimaryPushButton(FluentIcon.PLAY, "Run Analysis", toolbar_card)
        self.run_analysis_btn.setEnabled(False)
        self.run_analysis_btn.clicked.connect(self.run_analysis_clicked.emit)
        source_row.addWidget(self.run_analysis_btn)

        self.cancel_btn = TransparentPushButton(FluentIcon.CANCEL, "Cancel", toolbar_card)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_analysis_clicked.emit)
        source_row.addWidget(self.cancel_btn)

        root.addWidget(toolbar_card)

        # Asymmetric 2-Column Main Horizontal Splitter: Left Column (2D + Telemetry) <-> Right 3D Hero
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(6)
        self.main_splitter.setOpaqueResize(True)
        self.main_splitter.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        self.left_splitter = QSplitter(Qt.Orientation.Vertical, self.main_splitter)
        self.left_splitter.setChildrenCollapsible(False)
        self.left_splitter.setHandleWidth(6)
        self.left_splitter.setOpaqueResize(True)
        self.left_splitter.setMinimumWidth(280)
        self.left_splitter.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        # Top-Left: Video & 2D Pose Card
        self.left_card = create_card(
            title="Video & 2D Pose",
            badge_text="2D Stage",
            badge_variant="neutral",
            parent=self.left_splitter,
        )
        self.left_card.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self.left_card.setMinimumHeight(180)
        self.video_canvas = VideoPoseCanvas(self.left_card)
        self.overlay_toggle_btn = TogglePushButton("Overlay", self.left_card)
        self.overlay_toggle_btn.setChecked(True)
        self.overlay_toggle_btn.setFixedHeight(26)
        self.overlay_toggle_btn.setToolTip("Toggle 2D skeleton and bounding box overlay")
        self.overlay_toggle_btn.toggled.connect(self.video_canvas.set_overlay_enabled)
        if self.left_card.header_layout is not None:
            self.left_card.header_layout.addWidget(self.overlay_toggle_btn)
        self.left_card.body_layout.addWidget(self.video_canvas, 1)

        playback_row = QHBoxLayout()
        playback_row.setContentsMargins(0, 2, 0, 0)
        playback_row.setSpacing(8)

        self.play_btn = PushButton(FluentIcon.PLAY, "Play", self.left_card)
        self.play_btn.setFixedWidth(78)
        self.play_btn.setEnabled(False)
        playback_row.addWidget(self.play_btn)

        self.timeline_slider = Slider(Qt.Orientation.Horizontal, self.left_card)
        self.timeline_slider.setRange(0, 0)
        self.timeline_slider.setMinimumWidth(48)
        self.timeline_slider.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.timeline_slider.setEnabled(False)
        playback_row.addWidget(self.timeline_slider, 1)

        self.left_card.body_layout.addLayout(playback_row)

        self.time_readout = _muted_label("00:00.0 / 00:00.0 | Frame 0/0", self.left_card)
        self.time_readout.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.time_readout.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.time_readout.setMinimumWidth(0)
        self.left_card.body_layout.addWidget(self.time_readout)

        # Bottom-Left: Scrollable Tracking, Detected Dance & Export Controls
        self.summary_card = StudioSimpleCard(self.left_splitter)
        self.summary_card.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self.summary_card.setMinimumHeight(110)
        card_outer = QVBoxLayout(self.summary_card)
        card_outer.setContentsMargins(14, 12, 14, 12)
        card_outer.setSpacing(0)

        self.telemetry_scroll = QScrollArea(self.summary_card)
        self.telemetry_scroll.setObjectName("TelemetryScroll")
        self.telemetry_scroll.setWidgetResizable(True)
        self.telemetry_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.telemetry_scroll.setMinimumHeight(80)
        self.telemetry_scroll.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        if self.telemetry_scroll.viewport() is not None:
            self.telemetry_scroll.viewport().setObjectName("TelemetryViewport")
            self.telemetry_scroll.viewport().setAutoFillBackground(False)

        scroll_content = QWidget(self.telemetry_scroll)
        scroll_content.setObjectName("TelemetryContent")
        scroll_content.setAutoFillBackground(False)
        sum_layout = QVBoxLayout(scroll_content)
        sum_layout.setContentsMargins(2, 2, 6, 2)
        sum_layout.setSpacing(10)

        # (a) Tracking & Track ID controls
        sum_layout.addWidget(_muted_label("Tracking & Dancer Isolation", scroll_content))
        track_grid = QGridLayout()
        track_grid.setContentsMargins(0, 0, 0, 0)
        track_grid.setHorizontalSpacing(8)
        track_grid.setVerticalSpacing(6)

        self.tracking_mode_combo = ComboBox(scroll_content)
        self.tracking_mode_combo.setMinimumWidth(110)
        self.tracking_mode_combo.addItem("Single Dancer", userData=TrackingMode.SINGLE_DANCER.value)
        self.tracking_mode_combo.addItem("Multi-Dancer Tracking", userData=TrackingMode.MULTI_DANCER.value)
        self.tracking_mode_combo.currentIndexChanged.connect(self._on_tracking_mode_changed)
        track_grid.addWidget(self.tracking_mode_combo, 0, 0)

        self.detect_dancers_btn = PushButton(FluentIcon.PEOPLE, "Detect Dancers", scroll_content)
        self.detect_dancers_btn.setEnabled(False)
        self.detect_dancers_btn.setToolTip("Detect people in the loaded video and populate ByteTrack IDs")
        self.detect_dancers_btn.clicked.connect(self.detect_dancers_clicked.emit)
        track_grid.addWidget(self.detect_dancers_btn, 0, 1)

        self.detected_dancers_combo = ComboBox(scroll_content)
        self.detected_dancers_combo.addItem("Auto (Highest Conf)", userData=None)
        self.detected_dancers_combo.setMinimumWidth(110)
        self.detected_dancers_combo.currentIndexChanged.connect(self._on_detected_dancer_selected)
        track_grid.addWidget(self.detected_dancers_combo, 1, 0)

        track_id_row = QHBoxLayout()
        track_id_row.setContentsMargins(0, 0, 0, 0)
        track_id_row.setSpacing(6)
        track_id_row.addWidget(_muted_label("Track ID", scroll_content))
        self.track_id_spin = SpinBox(scroll_content)
        self.track_id_spin.setRange(0, 999)
        self.track_id_spin.setSpecialValueText("Auto")
        self.track_id_spin.setToolTip("0 = Auto-select highest confidence person; >0 = specific ByteTrack ID")
        self.track_id_spin.setEnabled(False)
        track_id_row.addWidget(self.track_id_spin, 1)
        track_grid.addLayout(track_id_row, 1, 1)

        backend_row = QHBoxLayout()
        backend_row.setContentsMargins(0, 0, 0, 0)
        backend_row.setSpacing(6)
        backend_row.addWidget(_muted_label("Pose Engine", scroll_content))
        self.pose_backend_combo = ComboBox(scroll_content)
        self.pose_backend_combo.setMinimumWidth(140)
        self.pose_backend_combo.addItem("RTMW3D (WholeBody)", userData=PoseBackend.RTMW3D.value)
        self.pose_backend_combo.addItem("MediaPipe", userData=PoseBackend.MEDIAPIPE.value)
        default_idx = self.pose_backend_combo.findData(default_pose_backend().value)
        if default_idx >= 0:
            self.pose_backend_combo.setCurrentIndex(default_idx)
        self.pose_backend_combo.setToolTip(
            "Select 3D pose extractor: RTMW3D (133-keypoint whole-body default) or MediaPipe fallback"
        )
        self.pose_backend_combo.currentIndexChanged.connect(
            lambda: self.pose_backend_changed.emit(str(self.pose_backend_combo.currentData()))
        )
        backend_row.addWidget(self.pose_backend_combo, 1)
        track_grid.addLayout(backend_row, 2, 0, 1, 2)

        track_grid.setColumnStretch(0, 1)
        sum_layout.addLayout(track_grid)

        div_track = QFrame(scroll_content)
        div_track.setObjectName("HorizontalDivider")
        sum_layout.addWidget(div_track)

        # (b) Detected dance badge, movement tags, & dynamic class probability bars
        pred_header_row = QHBoxLayout()
        pred_header_row.setContentsMargins(0, 0, 0, 0)
        pred_header_row.setSpacing(8)
        pred_header_row.addWidget(_muted_label("Detected Dance", scroll_content))
        pred_header_row.addStretch(1)

        self.pills_row = QHBoxLayout()
        self.pills_row.setContentsMargins(0, 0, 0, 0)
        self.pills_row.setSpacing(6)
        self._movement_container = QWidget(scroll_content)
        self._movement_container.setLayout(self.pills_row)
        pred_header_row.addWidget(self._movement_container)
        sum_layout.addLayout(pred_header_row)

        pred_row = QHBoxLayout()
        pred_row.setContentsMargins(0, 0, 0, 0)
        pred_row.setSpacing(8)
        self.detected_dance_badge = create_badge("Idle / Ready", variant="neutral", parent=scroll_content)
        self.confidence_label = QLabel("—", scroll_content)
        self.confidence_label.setObjectName("ConfidenceBigValue")
        pred_row.addWidget(self.detected_dance_badge)
        pred_row.addWidget(self.confidence_label)
        pred_row.addStretch(1)
        sum_layout.addLayout(pred_row)

        self._bars_widget = QWidget(scroll_content)
        self._bars_layout = QGridLayout(self._bars_widget)
        self._bars_layout.setContentsMargins(0, 2, 0, 2)
        self._bars_layout.setHorizontalSpacing(10)
        self._bars_layout.setVerticalSpacing(4)
        self._rebuild_probability_bars(self._classes, self._label_names)
        sum_layout.addWidget(self._bars_widget)

        div_export = QFrame(scroll_content)
        div_export.setObjectName("HorizontalDivider")
        sum_layout.addWidget(div_export)

        # (c) Reset, Export .BVH, Open in Blender & status progress line
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(8)
        self.reset_btn = TransparentPushButton("Reset", scroll_content)
        self.reset_btn.clicked.connect(self.reset_studio_clicked.emit)

        self.export_bvh_btn = PushButton(FluentIcon.SAVE, "Export .BVH", scroll_content)
        self.export_bvh_btn.setEnabled(False)
        self.export_bvh_btn.clicked.connect(self.export_bvh_clicked.emit)

        self.open_blender_btn = PrimaryPushButton(FluentIcon.SHARE, "Open in Blender", scroll_content)
        self.open_blender_btn.setToolTip("Open exported BVH in Blender 5.3.0")
        self.open_blender_btn.setEnabled(False)
        self.open_blender_btn.clicked.connect(self.open_blender_clicked.emit)

        btn_row.addWidget(self.reset_btn)
        btn_row.addWidget(self.export_bvh_btn, 1)
        btn_row.addWidget(self.open_blender_btn, 1)
        sum_layout.addLayout(btn_row)

        prog_col = QVBoxLayout()
        prog_col.setContentsMargins(0, 2, 0, 0)
        prog_col.setSpacing(4)
        self.progress_bar = ProgressBar(scroll_content)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_label = _muted_label(
            "Ready — Import a video, load an extracted CSV, or preview a demo dance",
            scroll_content,
        )
        self.progress_label.setWordWrap(True)
        prog_col.addWidget(self.progress_bar)
        prog_col.addWidget(self.progress_label)
        sum_layout.addLayout(prog_col)
        sum_layout.addStretch(1)

        self.telemetry_scroll.setWidget(scroll_content)
        card_outer.addWidget(self.telemetry_scroll, 1)

        self.left_splitter.addWidget(self.left_card)
        self.left_splitter.addWidget(self.summary_card)
        self.left_splitter.setStretchFactor(0, 3)
        self.left_splitter.setStretchFactor(1, 2)
        self.left_splitter.setSizes([406, 294])

        # Right Pane: Full-Height 3D Character Viewport Card
        self.right_card = create_card(
            title="3D Character Viewport",
            parent=self.main_splitter,
        )
        self.right_card.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        self.viewer_3d = CharacterViewer3D(parent=self.right_card)
        self.viewer_3d.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self.viewer_3d.viewport_stack.setMinimumSize(320, 260)
        if self.viewer_3d.quick_widget is not None:
            self.viewer_3d.quick_widget.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Expanding,
            )
            self.viewer_3d.quick_widget.setMinimumSize(320, 260)

        # Keep internal badges alive for CharacterViewer3D status updates, and strip extra bars
        self.viewer_3d.hint_label.hide()
        self.viewer_3d.mode_badge.hide()
        self.viewer_3d.frame_badge.hide()
        viewer_layout = self.viewer_3d.layout()
        if viewer_layout is not None:
            if viewer_layout.count() >= 3:
                top_item = viewer_layout.takeAt(0)
                if top_item is not None and top_item.layout() is not None:
                    while top_item.layout().count():
                        top_item.layout().takeAt(0)
                bottom_item = viewer_layout.takeAt(viewer_layout.count() - 1)
                if bottom_item is not None and bottom_item.layout() is not None:
                    while bottom_item.layout().count():
                        bottom_item.layout().takeAt(0)
            viewer_layout.setSpacing(0)

        # Card Header: compact camera presets (Front, Side, 3/4, Reset) + Expand toggle
        self._icon_expand_3d = FluentIcon.FULL_SCREEN.colored(
            QColor(Palette.TEXT_PRIMARY),
            QColor(Palette.TEXT_PRIMARY),
        )
        self._icon_restore_3d = FluentIcon.BACK_TO_WINDOW.colored(
            QColor(Palette.TEXT_PRIMARY),
            QColor(Palette.TEXT_PRIMARY),
        )
        self.expand_3d_btn = TransparentToolButton(self._icon_expand_3d, self.right_card)
        self.expand_3d_btn.setFixedSize(28, 28)
        self.expand_3d_btn.setIconSize(QSize(14, 14))
        self.expand_3d_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.expand_3d_btn.setToolTip("Expand 3D viewport to fill Studio canvas")
        self.expand_3d_btn.clicked.connect(self.toggle_expand_3d_viewport)

        compact_preset_labels = {
            "front": "Front",
            "side": "Side",
            "three_quarter": "3/4",
            "reset": "Reset",
        }
        if self.right_card.header_layout is not None:
            preset_row = QHBoxLayout()
            preset_row.setContentsMargins(0, 0, 0, 0)
            preset_row.setSpacing(6)
            for key, compact_label in compact_preset_labels.items():
                btn = self.viewer_3d._preset_buttons.get(key)
                if btn is not None:
                    btn.setParent(self.right_card)
                    btn.setText(compact_label)
                    preset_row.addWidget(btn)
            self.right_card.header_layout.addLayout(preset_row)
            self.right_card.header_layout.addWidget(
                self.expand_3d_btn,
                0,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            )

        self.right_card.body_layout.addWidget(self.viewer_3d, 1)

        # Card Footer: Play 3D, Reset Pose, and Smoothing slider + percentage
        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(0, 2, 0, 0)
        footer_row.setSpacing(8)

        self.viewer_3d.play_btn.setParent(self.right_card)
        self.viewer_3d.reset_pose_btn.setParent(self.right_card)
        footer_row.addWidget(self.viewer_3d.play_btn)
        footer_row.addWidget(self.viewer_3d.reset_pose_btn)

        footer_row.addWidget(_body_label("Smoothing", self.right_card))
        self.smoothing_slider = Slider(Qt.Orientation.Horizontal, self.right_card)
        self.smoothing_slider.setRange(0, 100)
        self.smoothing_slider.setMinimumWidth(60)
        self.smoothing_slider.setValue(DEFAULT_SMOOTHING_PERCENT)
        self.smoothing_slider.setToolTip("0% = Unsmoothed raw per-frame motion; 100% = Full temporal smoothing")
        self.smoothing_value_label = _muted_label(f"{DEFAULT_SMOOTHING_PERCENT}%", self.right_card)
        self.smoothing_value_label.setFixedWidth(36)
        self.smoothing_value_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        footer_row.addWidget(self.smoothing_slider, 1)
        footer_row.addWidget(self.smoothing_value_label)
        self.right_card.body_layout.addLayout(footer_row)

        self.main_splitter.addWidget(self.left_splitter)
        self.main_splitter.addWidget(self.right_card)
        self.main_splitter.setStretchFactor(0, 2)
        self.main_splitter.setStretchFactor(1, 3)
        self.main_splitter.setSizes([540, 745])
        root.addWidget(self.main_splitter, 1)

        # Wire synchronized 2D <-> 3D playback & live smoothing controls
        self.play_btn.clicked.connect(self.viewer_3d.toggle_playback)
        self.timeline_slider.sliderPressed.connect(self.viewer_3d.begin_scrub)
        self.timeline_slider.sliderReleased.connect(self.viewer_3d.end_scrub)
        self.timeline_slider.valueChanged.connect(self.viewer_3d.seek_frame)
        self.smoothing_slider.valueChanged.connect(self.viewer_3d.set_smoothing_percent)
        self.viewer_3d.smoothing_changed.connect(self._on_viewer_smoothing_changed)
        self.viewer_3d.frame_changed.connect(self._on_viewer_frame_changed)
        self.viewer_3d.playback_state_changed.connect(self._on_viewer_playback_changed)
        self.viewer_3d.status_message.connect(self.log_message.emit)
        self.set_movement_tags(("Awaiting Input", "Idle Stance"))

    def is_3d_expanded(self) -> bool:
        """Return whether the 3D viewport is expanded to fill the Studio canvas."""
        return self._3d_expanded

    def set_3d_expanded(self, expanded: bool) -> None:
        """Toggle expanded 3D viewport mode while preserving prior visibility and splitter sizes."""
        target = bool(expanded)
        if target == self._3d_expanded:
            return

        if target:
            self._pre_expand_left_visible = not self.left_splitter.isHidden()
            sizes = self.main_splitter.sizes()
            if sum(sizes) > 0:
                self._pre_expand_main_sizes = sizes

            self.left_splitter.setVisible(False)
            self._3d_expanded = True
            self.expand_3d_btn.setIcon(self._icon_restore_3d)
            self.expand_3d_btn.setToolTip("Restore Studio layout")
        else:
            self.left_splitter.setVisible(self._pre_expand_left_visible)
            if self._pre_expand_main_sizes and self._pre_expand_left_visible:
                self.main_splitter.setSizes(self._pre_expand_main_sizes)
            self._3d_expanded = False
            self.expand_3d_btn.setIcon(self._icon_expand_3d)
            self.expand_3d_btn.setToolTip("Expand 3D viewport to fill Studio canvas")

    def toggle_expand_3d_viewport(self) -> None:
        """Expand or restore the 3D Character Viewport inside the Studio canvas."""
        self.set_3d_expanded(not self._3d_expanded)

    def _on_tracking_mode_changed(self) -> None:
        is_multi = str(self.tracking_mode_combo.currentData()) == TrackingMode.MULTI_DANCER.value
        self.track_id_spin.setEnabled(is_multi)

    def _on_detected_dancer_selected(self) -> None:
        picked = self.detected_dancers_combo.currentData()
        if picked is None:
            self.track_id_spin.setValue(0)
            return
        multi_idx = self.tracking_mode_combo.findData(TrackingMode.MULTI_DANCER.value)
        if multi_idx >= 0:
            self.tracking_mode_combo.setCurrentIndex(multi_idx)
        self.track_id_spin.setValue(int(picked))

    def reset_detected_dancers(self) -> None:
        self.detected_dancers_combo.blockSignals(True)
        self.detected_dancers_combo.clear()
        self.detected_dancers_combo.addItem("Auto (Highest Conf)", userData=None)
        self.detected_dancers_combo.blockSignals(False)
        self.track_id_spin.setValue(0)

    def _on_viewer_frame_changed(self, frame_idx: int, total_frames: int) -> None:
        self._total_frames = total_frames
        self.video_canvas.set_frame_index(frame_idx)

        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setRange(0, max(0, total_frames - 1))
        self.timeline_slider.setValue(frame_idx if total_frames > 0 else 0)
        self.timeline_slider.blockSignals(False)

        has_frames = total_frames > 0
        self.timeline_slider.setEnabled(has_frames)
        self.play_btn.setEnabled(has_frames)

        cur_t = (frame_idx / self._fps) if self._fps > 0 else 0.0
        tot_t = (total_frames / self._fps) if (self._fps > 0 and total_frames > 0) else 0.0
        display_frame = (frame_idx + 1) if total_frames > 0 else 0
        self.time_readout.setText(
            f"{_format_seconds(cur_t)} / {_format_seconds(tot_t)} | Frame {display_frame}/{total_frames}"
        )

    def _on_viewer_playback_changed(self, is_playing: bool) -> None:
        self.play_btn.setText("Pause" if is_playing else "Play")
        self.play_btn.setIcon(FluentIcon.PAUSE if is_playing else FluentIcon.PLAY)

    def _on_viewer_smoothing_changed(self, percent: int) -> None:
        self.smoothing_value_label.setText(f"{percent}%")
        if self.smoothing_slider.value() != percent:
            self.smoothing_slider.blockSignals(True)
            self.smoothing_slider.setValue(percent)
            self.smoothing_slider.blockSignals(False)

    def set_movement_tags(self, tags: Sequence[str]) -> None:
        while self.pills_row.count():
            item = self.pills_row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for idx, tag in enumerate(tags):
            variant = "accent" if idx == 0 else "neutral"
            badge = create_badge(tag, variant=variant, parent=self._movement_container)
            self.pills_row.addWidget(badge)

    def _rebuild_probability_bars(
        self,
        classes: Sequence[str],
        label_names: dict[str, str] | None = None,
    ) -> None:
        if self._bars_widget is None or self._bars_layout is None:
            return
        while self._bars_layout.count():
            item = self._bars_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._class_bars.clear()
        self._class_pct_labels.clear()
        self._class_name_labels.clear()

        effective_labels = {**self._label_names, **(label_names or {})}
        if not classes:
            empty_lbl = _muted_label("No dance categories discovered", self._bars_widget)
            self._bars_layout.addWidget(empty_lbl, 0, 0)
            return

        for idx, cls_name in enumerate(classes):
            display = get_display_label(cls_name, effective_labels)
            lbl = _body_label(display, self._bars_widget)
            lbl.setMinimumWidth(76)
            bar = ProgressBar(self._bars_widget)
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFixedHeight(6)
            pct_lbl = _muted_label("0.0%", self._bars_widget)
            pct_lbl.setMinimumWidth(48)
            pct_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            self._bars_layout.addWidget(lbl, idx, 0)
            self._bars_layout.addWidget(bar, idx, 1)
            self._bars_layout.addWidget(pct_lbl, idx, 2)
            self._class_name_labels[cls_name] = lbl
            self._class_bars[cls_name] = bar
            self._class_pct_labels[cls_name] = pct_lbl

    def set_dance_catalog(
        self,
        classes: Sequence[str],
        label_names: dict[str, str] | None = None,
    ) -> None:
        self._classes = tuple(classes)
        self._label_names = dict(label_names or {})

        for idx in range(self.demo_combo.count()):
            style_key = str(self.demo_combo.itemData(idx) or "")
            if style_key:
                display = get_display_label(style_key, self._label_names)
                self.demo_combo.setItemText(idx, f"{display} Demo")

        idle_bars = all(bar.value() == 0 for bar in self._class_bars.values())
        if idle_bars or not self._class_bars:
            self._rebuild_probability_bars(self._classes, self._label_names)
        else:
            for cls_key, name_lbl in self._class_name_labels.items():
                name_lbl.setText(get_display_label(cls_key, self._label_names))

    def set_classification_summary(
        self,
        label_text: str,
        badge_variant: str,
        confidence_text: str,
        class_probabilities: dict[str, float],
        movement_tags: Sequence[str],
        label_names: dict[str, str] | None = None,
    ) -> None:
        self.detected_dance_badge.set_status(label_text, variant=badge_variant)
        self.confidence_label.setText(confidence_text)

        effective_labels = {**self._label_names, **(label_names or {})}
        target_keys = list(class_probabilities.keys()) if class_probabilities else list(self._classes)
        if list(self._class_bars.keys()) != target_keys:
            self._rebuild_probability_bars(target_keys, effective_labels)

        for cls_name in target_keys:
            if cls_name in self._class_name_labels:
                self._class_name_labels[cls_name].setText(
                    get_display_label(cls_name, effective_labels)
                )
            prob = float(class_probabilities.get(cls_name, 0.0))
            pct = max(0, min(100, int(round(prob * 100.0))))
            if cls_name in self._class_bars:
                self._class_bars[cls_name].setValue(pct)
            if cls_name in self._class_pct_labels:
                self._class_pct_labels[cls_name].setText(f"{prob * 100:.1f}%")
        self.set_movement_tags(movement_tags)

    def load_kinematics_sequence(
        self,
        sequence: KinematicsSequence,
        *,
        video_path: Path | None,
        landmarks_2d: Sequence[Sequence[tuple[float, float, float, float]] | None] | None,
        landmarks_3d: Sequence[Sequence[Sequence[float]]],
        auto_play: bool = True,
    ) -> None:
        self._fps = max(1.0, float(sequence.fps))
        self.video_canvas.set_sequence_data(
            video_path=video_path,
            landmarks_2d=landmarks_2d,
            landmarks_3d=landmarks_3d,
            source_label=sequence.source_name,
        )
        self.viewer_3d.load_sequence(sequence, auto_play=auto_play)
        has_motion = len(landmarks_3d) > 0
        self.export_bvh_btn.setEnabled(has_motion)
        self.open_blender_btn.setEnabled(has_motion)

    def load_exmr_clip(
        self,
        clip: ExMRClip,
        *,
        video_path: Path | None,
        auto_play: bool = True,
    ) -> None:
        """Load an offline ExMR clip directly into synced 2D video/overlay and 3D playback."""
        self._fps = max(1.0, float(clip.fps))
        source_label = (
            f"ExMR: {clip.sequence.source_name} + {video_path.name}"
            if video_path is not None
            else f"ExMR 3D-Only: {clip.sequence.source_name} ({clip.sequence.num_frames} frames)"
        )
        self.video_canvas.set_exmr_data(
            video_path=video_path,
            joints_2d=clip.joints_2d,
            bbx_xyxy=clip.bbx_xyxy,
            source_label=source_label,
        )
        self.video_canvas.set_overlay_enabled(self.overlay_toggle_btn.isChecked())
        self.viewer_3d.load_sequence(clip.sequence, auto_play=auto_play)
        self.export_bvh_btn.setEnabled(False)
        self.open_blender_btn.setEnabled(False)

    def reset_studio(self) -> None:
        self.viewer_3d.reset_pose()
        self.video_canvas.clear()
        self._total_frames = 0
        self.video_badge.set_status("No Video Loaded", variant="neutral")
        self.detect_dancers_btn.setEnabled(False)
        self.reset_detected_dancers()
        self.run_analysis_btn.setEnabled(False)
        self.export_bvh_btn.setEnabled(False)
        self.open_blender_btn.setEnabled(False)
        self.play_btn.setEnabled(False)
        self.timeline_slider.setEnabled(False)
        self.timeline_slider.setRange(0, 0)
        self.time_readout.setText("00:00.0 / 00:00.0 | Frame 0/0")
        self.progress_bar.setValue(0)
        self.progress_label.setText(
            "Ready — Import a video, load an extracted CSV, or preview a demo dance"
        )
        self.set_classification_summary(
            "Idle / Ready",
            "neutral",
            "—",
            {c: 0.0 for c in self._classes},
            ("Awaiting Input", "Idle Stance"),
            label_names=self._label_names,
        )
        self.stage_changed.emit(0)


class MainWindow(FluentWindow):
    """Moroccan Dark Studio FluentWindow with 5 sub-interfaces, 4-stage stepper, 3D viewport, and log drawer."""

    log_requested = Signal(str, str)

    def __init__(
        self,
        workspace_root: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.workspace_root = (workspace_root or Path(__file__).resolve().parent.parent).resolve()
        self.models_dir = self.workspace_root / "models"
        self.raw_videos_dir = self.workspace_root / "data" / "raw_videos"
        self.extracted_csv_dir = self.workspace_root / "data" / "extracted_csv"
        self.processed_tensors_dir = self.workspace_root / "data" / "processed_tensors"
        self.bvh_exports_dir = self.workspace_root / "exports" / "bvh"

        self._studio_video_path: Path | None = None
        self._current_exmr_clip: ExMRClip | None = None
        self._last_exmr_dir: Path | None = None
        self._current_landmarks_3d: list[list[tuple[float, float, float]]] = []
        self._current_dance_label: str = "dance"
        self._current_fps: float = 30.0
        self._last_bvh_path: Path | None = None
        self._pending_blender_after_bvh: bool = False

        # Background worker references
        self._detection_worker: DancerDetectionWorker | None = None
        self._studio_detection_worker: DancerDetectionWorker | None = None
        self._extraction_worker: ExtractionWorker | None = None
        self._training_worker: TrainingWorker | None = None
        self._studio_worker: StudioAnalysisWorker | None = None
        self._csv_load_worker: CSVPoseLoadWorker | None = None
        self._bvh_worker: BVHExportWorker | None = None
        self._blender_worker: BlenderExportWorker | None = None
        self._confirmed_exit: bool = False
        self._exit_dialog_open: bool = False

        self.setMicaEffectEnabled(False)
        self.setCustomBackgroundColor(QColor(Palette.BG_APP), QColor(Palette.BG_APP))
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(create_khatam_icon(Palette.ACCENT, size=24, stroke_width=1.5))
        self.resize(1440, 920)
        self.setMinimumSize(1120, 740)
        self.navigationInterface.setExpandWidth(220)
        self.navigationInterface.setReturnButtonVisible(False)
        nav_panel = getattr(self.navigationInterface, "panel", None)
        return_btn = getattr(nav_panel, "returnButton", None)
        if nav_panel is not None and return_btn is not None:
            nav_panel.topLayout.removeWidget(return_btn)
            return_btn.hide()
        style_fluent_title_bar(self.titleBar)
        self._sync_titlebar_insets()

        self._pages: list[QWidget] = []
        self._model_camera_buttons: dict[str, TogglePushButton] = {}
        self._class_folders: dict[str, Path] = {}
        self._dance_classes: tuple[str, ...] = ()
        self._label_names: dict[str, str] = {}
        self._reload_dance_catalog()

        self._build_ui()
        self.log_requested.connect(self.log_drawer.append_log)
        self.studio_workspace.stage_changed.connect(self.pipeline_stepper.set_active_stage)
        self.studio_workspace.log_message.connect(self.log)
        self.pipeline_stepper.stage_clicked.connect(self._on_stepper_clicked)

        # Keep workspace focused on the 3D stage at launch
        self.log_drawer.set_expanded(False)

        self.refresh_status_badges()
        self.refresh_dataset_counts()
        self.switch_section(0)
        self._emit_startup_logs()

        ICON_PATH = Path(__file__).resolve().parent.parent / "assets" / "khatam_icon.svg"
        self.setWindowIcon(QIcon(str(ICON_PATH)))
        self.setWindowTitle("Moroccan Dance AI")

    def _reload_dance_catalog(self) -> None:
        self._class_folders = discover_class_folders(self.raw_videos_dir)
        self._dance_classes = tuple(self._class_folders.keys())
        file_map = load_label_mapping(self.raw_videos_dir)
        catalog_map = build_label_names_map(
            self._dance_classes,
            raw_videos_dir=self.raw_videos_dir,
        )
        self._label_names = {**file_map, **catalog_map}

    def _display_label(
        self,
        class_key: str,
        overrides: dict[str, str] | None = None,
    ) -> str:
        merged = {**self._label_names, **(overrides or {})}
        return get_display_label(class_key, label_names=merged)

    def _notify(self, title: str, content: str, level: str = "info") -> None:
        """Display a non-blocking Fluent InfoBar notification."""
        kind = level.lower().strip()
        if kind == "success":
            fn = InfoBar.success
            duration = 3200
        elif kind in {"warn", "warning"}:
            fn = InfoBar.warning
            duration = 4500
        elif kind == "error":
            fn = InfoBar.error
            duration = 6000
        else:
            fn = InfoBar.info
            duration = 3000

        fn(
            title=title,
            content=content,
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP_RIGHT,
            duration=duration,
            parent=self,
        )

    def _build_ui(self) -> None:
        # Embed PipelineStepper above stackedWidget and LogDrawer below stackedWidget
        self.widgetLayout.removeWidget(self.stackedWidget)
        workspace_col = QVBoxLayout()
        workspace_col.setContentsMargins(0, 0, 0, 0)
        workspace_col.setSpacing(0)

        self.pipeline_stepper = PipelineStepper(self)
        self.device_badge = self.pipeline_stepper.device_badge
        self.model_badge = self.pipeline_stepper.model_badge
        self.pose_badge = self.pipeline_stepper.pose_badge
        workspace_col.addWidget(self.pipeline_stepper)

        workspace_col.addWidget(self.stackedWidget, 1)

        self.log_drawer = LogDrawer(self)
        workspace_col.addWidget(self.log_drawer)
        self.widgetLayout.addLayout(workspace_col, 1)

        # Build pages and register Fluent sub-interfaces
        self.studio_workspace = StudioView(
            self,
            classes=self._dance_classes,
            label_names=self._label_names,
        )
        self._wire_studio_signals()

        analysis_scroll = self._wrap_scroll_page(self._build_analysis_page(), NAV_SECTIONS[1].object_name)
        model_3d_scroll = self._wrap_scroll_page(self._build_3d_model_page(), NAV_SECTIONS[2].object_name)
        dataset_scroll = self._wrap_scroll_page(self._build_dataset_page(), NAV_SECTIONS[3].object_name)
        settings_scroll = self._wrap_scroll_page(self._build_settings_page(), NAV_SECTIONS[4].object_name)

        self._pages = [
            self.studio_workspace,
            analysis_scroll,
            model_3d_scroll,
            dataset_scroll,
            settings_scroll,
        ]

        self.addSubInterface(
            self.studio_workspace,
            FluentIcon.HOME,
            NAV_SECTIONS[0].nav_label,
            position=NavigationItemPosition.TOP,
            isTransparent=True,
        )
        self.addSubInterface(
            analysis_scroll,
            FluentIcon.ROBOT,
            NAV_SECTIONS[1].nav_label,
            position=NavigationItemPosition.TOP,
            isTransparent=True,
        )
        self.addSubInterface(
            model_3d_scroll,
            FluentIcon.VIEW,
            NAV_SECTIONS[2].nav_label,
            position=NavigationItemPosition.TOP,
            isTransparent=True,
        )
        self.addSubInterface(
            dataset_scroll,
            FluentIcon.FOLDER,
            NAV_SECTIONS[3].nav_label,
            position=NavigationItemPosition.TOP,
            isTransparent=True,
        )

        self.navigationInterface.addItem(
            routeKey="toggle_logs_action",
            icon=FluentIcon.COMMAND_PROMPT,
            text="Activity Logs",
            onClick=self._toggle_logs_from_sidebar,
            selectable=False,
            position=NavigationItemPosition.BOTTOM,
            tooltip="Show or collapse the activity log drawer",
        )
        self.addSubInterface(
            settings_scroll,
            FluentIcon.SETTING,
            NAV_SECTIONS[4].nav_label,
            position=NavigationItemPosition.BOTTOM,
            isTransparent=True,
        )

    def _wrap_scroll_page(self, content: QWidget, object_name: str) -> SmoothScrollArea:
        scroll = SmoothScrollArea(self)
        scroll.setObjectName(object_name)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.enableTransparentBackground()
        content.setStyleSheet("background-color: transparent;")
        scroll.setWidget(content)
        return scroll

    # ------------------------------------------------------------------
    # Page 1: Dance Analysis / LSTM Training
    # ------------------------------------------------------------------

    def _build_analysis_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        layout.addWidget(
            create_section_header(
                "Dance Analysis & LSTM Training",
                "Normalize 33-landmark pose sequences, slice sliding windows, and train the PyTorch DanceLSTM classifier.",
            )
        )

        cfg_card = create_card(
            title="Training Dataset & Hyperparameters",
            subtitle="Configure PosePreprocessor windowing and DanceLSTM training parameters",
            badge_text="Stage 2 • PyTorch",
            badge_variant="accent",
        )
        form = QGridLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(12)

        self.train_csv_dir_edit = LineEdit(cfg_card)
        self.train_csv_dir_edit.setText(str(self.extracted_csv_dir))
        browse_csv_btn = TransparentPushButton(FluentIcon.FOLDER, "Browse", cfg_card)
        browse_csv_btn.clicked.connect(
            lambda: self._browse_directory(self.train_csv_dir_edit, "Select Extracted CSV Folder")
        )

        self.train_ckpt_edit = LineEdit(cfg_card)
        self.train_ckpt_edit.setText(str(self.models_dir / "dance_lstm.pt"))
        browse_ckpt_btn = TransparentPushButton(FluentIcon.SAVE, "Browse", cfg_card)
        browse_ckpt_btn.clicked.connect(
            lambda: self._browse_save_file(
                self.train_ckpt_edit,
                "Select Output Checkpoint",
                "PyTorch Checkpoint (*.pt)",
            )
        )

        form.addWidget(_body_label("Extracted CSV Folder", cfg_card), 0, 0)
        form.addWidget(self.train_csv_dir_edit, 0, 1, 1, 2)
        form.addWidget(browse_csv_btn, 0, 3)

        form.addWidget(_body_label("Checkpoint Output", cfg_card), 1, 0)
        form.addWidget(self.train_ckpt_edit, 1, 1, 1, 2)
        form.addWidget(browse_ckpt_btn, 1, 3)

        self.epochs_spin = SpinBox(cfg_card)
        self.epochs_spin.setRange(1, 500)
        self.epochs_spin.setValue(40)

        self.batch_size_spin = SpinBox(cfg_card)
        self.batch_size_spin.setRange(1, 512)
        self.batch_size_spin.setValue(32)

        self.hidden_size_spin = SpinBox(cfg_card)
        self.hidden_size_spin.setRange(16, 1024)
        self.hidden_size_spin.setSingleStep(16)
        self.hidden_size_spin.setValue(128)

        self.seq_len_spin = SpinBox(cfg_card)
        self.seq_len_spin.setRange(10, 300)
        self.seq_len_spin.setValue(60)

        self.stride_spin = SpinBox(cfg_card)
        self.stride_spin.setRange(1, 120)
        self.stride_spin.setValue(15)

        self.lr_spin = DoubleSpinBox(cfg_card)
        self.lr_spin.setDecimals(5)
        self.lr_spin.setRange(0.00001, 0.1)
        self.lr_spin.setSingleStep(0.0005)
        self.lr_spin.setValue(0.001)

        self.dropout_spin = DoubleSpinBox(cfg_card)
        self.dropout_spin.setDecimals(2)
        self.dropout_spin.setRange(0.0, 0.8)
        self.dropout_spin.setSingleStep(0.05)
        self.dropout_spin.setValue(0.30)

        self.num_layers_spin = SpinBox(cfg_card)
        self.num_layers_spin.setRange(1, 6)
        self.num_layers_spin.setValue(2)

        form.addWidget(_body_label("Epochs", cfg_card), 2, 0)
        form.addWidget(self.epochs_spin, 2, 1)
        form.addWidget(_body_label("Batch Size", cfg_card), 2, 2)
        form.addWidget(self.batch_size_spin, 2, 3)

        form.addWidget(_body_label("Hidden Size", cfg_card), 3, 0)
        form.addWidget(self.hidden_size_spin, 3, 1)
        form.addWidget(_body_label("LSTM Layers", cfg_card), 3, 2)
        form.addWidget(self.num_layers_spin, 3, 3)

        form.addWidget(_body_label("Sequence Length", cfg_card), 4, 0)
        form.addWidget(self.seq_len_spin, 4, 1)
        form.addWidget(_body_label("Window Stride", cfg_card), 4, 2)
        form.addWidget(self.stride_spin, 4, 3)

        form.addWidget(_body_label("Learning Rate", cfg_card), 5, 0)
        form.addWidget(self.lr_spin, 5, 1)
        form.addWidget(_body_label("Dropout", cfg_card), 5, 2)
        form.addWidget(self.dropout_spin, 5, 3)

        cfg_card.body_layout.addLayout(form)

        action_row = QHBoxLayout()
        action_row.setSpacing(12)
        self.train_start_btn = PrimaryPushButton(FluentIcon.PLAY, "Train LSTM Model", cfg_card)
        self.train_start_btn.clicked.connect(self._start_training)

        self.train_cancel_btn = TransparentPushButton(FluentIcon.CANCEL, "Cancel Training", cfg_card)
        self.train_cancel_btn.setEnabled(False)
        self.train_cancel_btn.clicked.connect(self._cancel_training)

        self.train_progress = ProgressBar(cfg_card)
        self.train_progress.setRange(0, 100)
        self.train_progress.setValue(0)

        action_row.addWidget(self.train_start_btn)
        action_row.addWidget(self.train_cancel_btn)
        action_row.addWidget(self.train_progress, 1)
        cfg_card.body_layout.addLayout(action_row)

        self.train_status_label = _muted_label("Ready to preprocess CSVs and train DanceLSTM", cfg_card)
        cfg_card.body_layout.addWidget(self.train_status_label)
        layout.addWidget(cfg_card)

        # Live Metrics & Confusion Matrix row
        results_row = QHBoxLayout()
        results_row.setSpacing(16)

        metrics_card = create_card(
            title="Epoch Metrics",
            subtitle="Training and validation loss/accuracy per epoch",
            badge_text="History",
            badge_variant="neutral",
        )
        self.metrics_summary_label = _body_label(
            "Epoch — | Train Acc — | Val Acc — | Val Loss —",
            metrics_card,
        )
        self.metrics_summary_label.setStyleSheet(f"color: {Palette.TEXT_PRIMARY}; font-weight: 600;")
        metrics_card.body_layout.addWidget(self.metrics_summary_label)

        self.epoch_table = TableWidget(metrics_card)
        self.epoch_table.setRowCount(0)
        self.epoch_table.setColumnCount(5)
        self.epoch_table.setHorizontalHeaderLabels(["Epoch", "Train Loss", "Val Loss", "Train Acc", "Val Acc"])
        self.epoch_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.epoch_table.verticalHeader().setVisible(False)
        self.epoch_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.epoch_table.setMinimumHeight(240)
        metrics_card.body_layout.addWidget(self.epoch_table)
        results_row.addWidget(metrics_card, 3)

        cm_card = create_card(
            title="Confusion Matrix",
            subtitle="Validation counts (rows = true class, cols = predicted class)",
            badge_text=f"{len(self._dance_classes)} Classes",
            badge_variant="brass",
        )
        self.cm_badge = getattr(cm_card, "badge", None) or cm_card.findChild(StatusBadge)
        self.confusion_table = TableWidget(cm_card)
        self.confusion_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.confusion_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.confusion_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.confusion_table.setMinimumHeight(240)
        self._configure_confusion_matrix(self._dance_classes, self._label_names)
        cm_card.body_layout.addWidget(self.confusion_table)
        results_row.addWidget(cm_card, 2)

        layout.addLayout(results_row)
        layout.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Page 2: 3D Model, BVH Export & Blender/Unity
    # ------------------------------------------------------------------

    def _build_3d_model_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        layout.addWidget(
            create_section_header(
                "3D Character Rig, BVH & Blender / Unity",
                "Control the 13-joint QtQuick3D rig, tune playback smoothing, export BVH files, and launch Blender 5.3.0.",
            )
        )

        rig_card = create_card(
            title="3D Viewport Camera & Playback",
            subtitle=f"{len(JOINT_NAMES)} hierarchical joints synchronized with the Studio viewport",
            badge_text="QtQuick3D",
            badge_variant="success",
        )
        cam_row = QHBoxLayout()
        cam_row.setSpacing(8)
        cam_row.addWidget(_body_label("Camera Preset", rig_card))
        for preset_key, preset_label in CAMERA_PRESETS:
            btn = TogglePushButton(preset_label, rig_card)
            btn.clicked.connect(
                lambda _checked=False, key=preset_key: self.studio_workspace.viewer_3d.set_camera_preset(key)
            )
            cam_row.addWidget(btn)
            self._model_camera_buttons[preset_key] = btn

        cam_row.addStretch(1)
        cam_row.addWidget(_body_label("Playback Speed", rig_card))
        self.playback_speed_combo = ComboBox(rig_card)
        for label, spd in (("0.25x", 0.25), ("0.5x", 0.5), ("1.0x", 1.0), ("1.25x", 1.25), ("1.5x", 1.5), ("2.0x", 2.0)):
            self.playback_speed_combo.addItem(label, userData=spd)
        self.playback_speed_combo.setCurrentIndex(2)
        self.playback_speed_combo.currentIndexChanged.connect(self._on_playback_speed_changed)
        cam_row.addWidget(self.playback_speed_combo)
        rig_card.body_layout.addLayout(cam_row)

        model_smooth_row = QHBoxLayout()
        model_smooth_row.setSpacing(8)
        model_smooth_row.addWidget(_body_label("Motion Smoothing", rig_card))
        initial_smooth = self.studio_workspace.viewer_3d.smoothing_percent()
        self.model_smoothing_slider = Slider(Qt.Orientation.Horizontal, rig_card)
        self.model_smoothing_slider.setRange(0, 100)
        self.model_smoothing_slider.setValue(initial_smooth)
        self.model_smoothing_slider.setToolTip(
            "0% = Unsmoothed raw per-frame motion; 100% = Full temporal smoothing"
        )
        self.model_smoothing_label = _muted_label(f"{initial_smooth}%", rig_card)
        self.model_smoothing_label.setFixedWidth(40)
        self.model_smoothing_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.model_smoothing_slider.valueChanged.connect(
            self.studio_workspace.viewer_3d.set_smoothing_percent
        )
        self.studio_workspace.viewer_3d.smoothing_changed.connect(
            self._sync_3d_model_smoothing_slider
        )
        model_smooth_row.addWidget(self.model_smoothing_slider, 1)
        model_smooth_row.addWidget(self.model_smoothing_label)
        rig_card.body_layout.addLayout(model_smooth_row)

        self._add_bullet_rows(
            rig_card,
            (
                ("Rig Hierarchy", ", ".join(JOINT_NAMES)),
                ("Coordinate System", "Right-handed Y-up (cm scale), facing +Z, matching BVH HIERARCHY offsets."),
            ),
        )

        mesh_row = QHBoxLayout()
        mesh_row.setSpacing(8)
        self.custom_mesh_btn = PushButton(FluentIcon.FOLDER, "Load Custom 3D Mesh (.glb/.mesh)", rig_card)
        self.custom_mesh_btn.clicked.connect(self._on_load_custom_mesh_clicked)

        self.reset_mesh_btn = TransparentPushButton("Reset Built-in Rig", rig_card)
        self.reset_mesh_btn.clicked.connect(self._on_reset_custom_mesh_clicked)

        self.custom_mesh_label = _muted_label("Viewport Character: Built-in Moroccan Dancer Rig", rig_card)

        mesh_row.addWidget(self.custom_mesh_btn)
        mesh_row.addWidget(self.reset_mesh_btn)
        mesh_row.addWidget(self.custom_mesh_label, 1)
        rig_card.body_layout.addLayout(mesh_row)

        self.studio_workspace.viewer_3d.camera_preset_changed.connect(self._sync_3d_model_camera_buttons)
        self._sync_3d_model_camera_buttons(self.studio_workspace.viewer_3d.active_camera_preset())
        layout.addWidget(rig_card)

        export_card = create_card(
            title="BVH Export, Blender 5.3.0 & Unity 6.6 Pipeline",
            subtitle="Smooth 3D trajectories, compute Euler joint rotations, launch Blender retargeting, or bake Unity FBX",
            badge_text="exports/bvh/",
            badge_variant="neutral",
        )
        exp_grid = QGridLayout()
        exp_grid.setHorizontalSpacing(16)
        exp_grid.setVerticalSpacing(12)

        self.bvh_smooth_combo = ComboBox(export_card)
        for method in ("savgol", "gaussian", "moving_average", "none"):
            self.bvh_smooth_combo.addItem(method, userData=method)

        self.bvh_window_spin = SpinBox(export_card)
        self.bvh_window_spin.setRange(3, 31)
        self.bvh_window_spin.setSingleStep(2)
        self.bvh_window_spin.setValue(7)

        self.bvh_order_combo = ComboBox(export_card)
        for order in ("ZXY", "XYZ", "YXZ"):
            self.bvh_order_combo.addItem(order, userData=order)

        self.bvh_fps_spin = DoubleSpinBox(export_card)
        self.bvh_fps_spin.setRange(1.0, 120.0)
        self.bvh_fps_spin.setValue(30.0)

        self.last_bvh_edit = LineEdit(export_card)
        self.last_bvh_edit.setReadOnly(True)
        self.last_bvh_edit.setPlaceholderText("No .bvh exported yet in this session")

        exp_grid.addWidget(_body_label("Smoothing Method", export_card), 0, 0)
        exp_grid.addWidget(self.bvh_smooth_combo, 0, 1)
        exp_grid.addWidget(_body_label("Smoothing Window", export_card), 0, 2)
        exp_grid.addWidget(self.bvh_window_spin, 0, 3)

        exp_grid.addWidget(_body_label("Euler Order", export_card), 1, 0)
        exp_grid.addWidget(self.bvh_order_combo, 1, 1)
        exp_grid.addWidget(_body_label("Target Export FPS", export_card), 1, 2)
        exp_grid.addWidget(self.bvh_fps_spin, 1, 3)

        exp_grid.addWidget(_body_label("Latest BVH Output", export_card), 2, 0)
        exp_grid.addWidget(self.last_bvh_edit, 2, 1, 1, 3)
        export_card.body_layout.addLayout(exp_grid)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.page_export_bvh_btn = PushButton(FluentIcon.SAVE, "Export Current Sequence (.BVH)", export_card)
        self.page_export_bvh_btn.clicked.connect(self._on_export_bvh_clicked)

        self.page_open_blender_btn = PrimaryPushButton(FluentIcon.SHARE, "Open in Blender 5.3.0", export_card)
        self.page_open_blender_btn.clicked.connect(self._on_open_blender_clicked)

        self.page_export_fbx_btn = TransparentPushButton("Export Unity 6.6 FBX (Headless Blender)", export_card)
        self.page_export_fbx_btn.clicked.connect(self._on_export_unity_fbx_clicked)

        btn_row.addWidget(self.page_export_bvh_btn)
        btn_row.addWidget(self.page_open_blender_btn)
        btn_row.addWidget(self.page_export_fbx_btn)
        btn_row.addStretch(1)
        export_card.body_layout.addLayout(btn_row)

        self.export_3d_status = _muted_label(
            "Load or analyze a dance in Home / Studio, then export .BVH or retarget in Blender 5.3.0",
            export_card,
        )
        export_card.body_layout.addWidget(self.export_3d_status)

        layout.addWidget(export_card)
        layout.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Page 3: Dataset & Pose Extraction (Zero Nested Cards)
    # ------------------------------------------------------------------

    def _build_dataset_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        header_row = QHBoxLayout()
        header_row.setSpacing(12)
        header_row.addWidget(
            create_section_header(
                "Dataset & 3D Pose Extraction",
                f"Categories discovered from {self.raw_videos_dir} and extracted CSVs under {self.extracted_csv_dir}.",
            ),
            1,
        )
        self._classes_card_badge = create_badge(
            f"{len(self._dance_classes)} Classes",
            variant="accent" if self._dance_classes else "warning",
            parent=page,
        )
        self.csv_count_badge = create_badge("0 CSVs Extracted", variant="neutral", parent=page)
        self.ds_load_csv_3d_btn = PushButton(FluentIcon.DOCUMENT, "Load CSV to 3D", page)
        self.ds_load_csv_3d_btn.setToolTip("Open an extracted pose CSV and replay it directly in the 3D Studio viewport")
        self.ds_load_csv_3d_btn.clicked.connect(self._on_studio_load_csv)
        refresh_btn = TransparentPushButton(FluentIcon.SYNC, "Refresh Counts", page)
        refresh_btn.clicked.connect(self.refresh_dataset_counts)

        header_row.addWidget(self._classes_card_badge, 0, Qt.AlignmentFlag.AlignTop)
        header_row.addWidget(self.csv_count_badge, 0, Qt.AlignmentFlag.AlignTop)
        header_row.addWidget(self.ds_load_csv_3d_btn, 0, Qt.AlignmentFlag.AlignTop)
        header_row.addWidget(refresh_btn, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header_row)

        # Flat grid of category cards directly on page canvas (no outer wrapper card)
        self._class_cards_container = QWidget(page)
        self._class_cards_grid = QGridLayout(self._class_cards_container)
        self._class_cards_grid.setContentsMargins(0, 0, 0, 0)
        self._class_cards_grid.setHorizontalSpacing(16)
        self._class_cards_grid.setVerticalSpacing(16)
        self._class_count_labels: dict[str, QLabel] = {}
        self._class_count_badges: dict[str, StatusBadge] = {}
        layout.addWidget(self._class_cards_container)

        extract_card = create_card(
            title="YOLO + ByteTrack + MediaPipe Pose Extraction",
            subtitle="Single-video or batch-folder extraction writing data/extracted_csv/",
            badge_text="Stage 1 • CV Pipeline",
            badge_variant="neutral",
        )
        form = QGridLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(12)

        self.ds_video_edit = LineEdit(extract_card)
        self.ds_video_edit.setPlaceholderText("Select a video file for single extraction or dancer detection")
        ds_vid_browse = TransparentPushButton(FluentIcon.VIDEO, "Browse Video", extract_card)
        ds_vid_browse.clicked.connect(self._browse_dataset_video)

        self.ds_label_combo = ComboBox(extract_card)
        for cls_name in self._dance_classes:
            self.ds_label_combo.addItem(self._display_label(cls_name), userData=cls_name)

        self.ds_batch_dir_edit = LineEdit(extract_card)
        self.ds_batch_dir_edit.setText(str(self.raw_videos_dir))
        ds_batch_browse = TransparentPushButton(FluentIcon.FOLDER, "Browse Folder", extract_card)
        ds_batch_browse.clicked.connect(
            lambda: self._browse_directory(self.ds_batch_dir_edit, "Select Raw Videos Root")
        )

        self.ds_mode_combo = ComboBox(extract_card)
        self.ds_mode_combo.addItem("Single Dancer", userData=TrackingMode.SINGLE_DANCER.value)
        self.ds_mode_combo.addItem("Multi-Dancer Tracking", userData=TrackingMode.MULTI_DANCER.value)
        self.ds_mode_combo.currentIndexChanged.connect(self._on_ds_mode_changed)

        self.ds_track_id_spin = SpinBox(extract_card)
        self.ds_track_id_spin.setRange(0, 999)
        self.ds_track_id_spin.setSpecialValueText("Auto")
        self.ds_track_id_spin.setEnabled(False)

        self.ds_detected_combo = ComboBox(extract_card)
        self.ds_detected_combo.addItem("Run Detect Dancers first", userData=None)
        self.ds_detected_combo.currentIndexChanged.connect(self._on_detected_id_picked)

        self.ds_overwrite_chk = CheckBox("Overwrite existing CSV files", extract_card)
        self.ds_overwrite_chk.setChecked(True)

        form.addWidget(_body_label("Single Video", extract_card), 0, 0)
        form.addWidget(self.ds_video_edit, 0, 1, 1, 2)
        form.addWidget(ds_vid_browse, 0, 3)

        form.addWidget(_body_label("Dance Label", extract_card), 1, 0)
        form.addWidget(self.ds_label_combo, 1, 1)
        form.addWidget(_body_label("Tracking Mode", extract_card), 1, 2)
        form.addWidget(self.ds_mode_combo, 1, 3)

        form.addWidget(_body_label("Target Track ID", extract_card), 2, 0)
        form.addWidget(self.ds_track_id_spin, 2, 1)
        form.addWidget(_body_label("Detected Dancers", extract_card), 2, 2)
        form.addWidget(self.ds_detected_combo, 2, 3)

        form.addWidget(_body_label("Batch Root Folder", extract_card), 3, 0)
        form.addWidget(self.ds_batch_dir_edit, 3, 1, 1, 2)
        form.addWidget(ds_batch_browse, 3, 3)
        form.addWidget(self.ds_overwrite_chk, 4, 1, 1, 3)

        extract_card.body_layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.ds_detect_btn = PushButton(FluentIcon.PEOPLE, "Detect Dancers", extract_card)
        self.ds_detect_btn.clicked.connect(self._start_dancer_detection)

        self.ds_extract_single_btn = PrimaryPushButton(FluentIcon.PLAY, "Extract Single Video", extract_card)
        self.ds_extract_single_btn.clicked.connect(self._start_single_extraction)

        self.ds_extract_batch_btn = PushButton(FluentIcon.FOLDER, "Extract Batch Folder", extract_card)
        self.ds_extract_batch_btn.clicked.connect(self._start_batch_extraction)

        self.ds_cancel_btn = TransparentPushButton(FluentIcon.CANCEL, "Cancel", extract_card)
        self.ds_cancel_btn.setEnabled(False)
        self.ds_cancel_btn.clicked.connect(self._cancel_extraction)

        btn_row.addWidget(self.ds_detect_btn)
        btn_row.addWidget(self.ds_extract_single_btn)
        btn_row.addWidget(self.ds_extract_batch_btn)
        btn_row.addWidget(self.ds_cancel_btn)
        btn_row.addStretch(1)
        extract_card.body_layout.addLayout(btn_row)

        prog_row = QHBoxLayout()
        prog_row.setSpacing(12)
        self.ds_progress = ProgressBar(extract_card)
        self.ds_progress.setRange(0, 100)
        self.ds_progress.setValue(0)
        self.ds_status_label = _muted_label(
            "Idle — Select a video or batch folder to extract poses",
            extract_card,
        )
        prog_row.addWidget(self.ds_progress, 1)
        prog_row.addWidget(self.ds_status_label)
        extract_card.body_layout.addLayout(prog_row)

        self.ds_preview_label = QLabel(
            "Live dancer tracking and skeleton preview appears here during detection or extraction",
            extract_card,
        )
        self.ds_preview_label.setObjectName("StageSurface")
        self.ds_preview_label.setStyleSheet(f"color: {Palette.TEXT_MUTED};")
        self.ds_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ds_preview_label.setMinimumHeight(252)
        extract_card.body_layout.addWidget(self.ds_preview_label)

        layout.addWidget(extract_card)
        layout.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Page 4: Settings
    # ------------------------------------------------------------------

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        layout.addWidget(
            create_section_header(
                "Workspace, Models & Blender Settings",
                "Configure MediaPipe task file, LSTM checkpoint, Blender 5.3.0 executable, and optional character rig assets.",
            )
        )

        tools_card = create_card(
            title="Model & Retargeting Paths",
            subtitle="Changes apply immediately across Studio analysis, training, and Blender 5.3.0 launching",
            badge_text="Configurable",
            badge_variant="accent",
        )
        form = QGridLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(12)

        self.settings_pose_task_edit = LineEdit(tools_card)
        self.settings_pose_task_edit.setText(str(self.models_dir / "pose_landmarker_heavy.task"))
        pose_browse = TransparentPushButton(FluentIcon.FOLDER, "Browse", tools_card)
        pose_browse.clicked.connect(
            lambda: self._browse_open_file(
                self.settings_pose_task_edit,
                "Select MediaPipe Pose Task",
                "MediaPipe Task (*.task);;All Files (*)",
            )
        )

        self.settings_lstm_ckpt_edit = LineEdit(tools_card)
        self.settings_lstm_ckpt_edit.setText(str(self.models_dir / "dance_lstm.pt"))
        ckpt_browse = TransparentPushButton(FluentIcon.FOLDER, "Browse", tools_card)
        ckpt_browse.clicked.connect(
            lambda: self._browse_open_file(
                self.settings_lstm_ckpt_edit,
                "Select LSTM Checkpoint",
                "PyTorch Checkpoint (*.pt *.pth);;All Files (*)",
            )
        )

        detected_blender = find_blender_executable()
        self.settings_blender_edit = LineEdit(tools_card)
        self.settings_blender_edit.setText(str(detected_blender) if detected_blender else "")
        self.settings_blender_edit.setPlaceholderText("Auto-detect Blender 5.3.0 or browse to blender.exe")
        blender_browse = TransparentPushButton(FluentIcon.FOLDER, "Browse", tools_card)
        blender_browse.clicked.connect(
            lambda: self._browse_open_file(
                self.settings_blender_edit,
                "Select Blender 5.3.0 Executable",
                "Executable (*.exe);;All Files (*)",
            )
        )

        self.settings_character_edit = LineEdit(tools_card)
        self.settings_character_edit.setPlaceholderText("Optional target character (.blend, .fbx, .glb, .gltf)")
        char_browse = TransparentPushButton(FluentIcon.FOLDER, "Browse", tools_card)
        char_browse.clicked.connect(
            lambda: self._browse_open_file(
                self.settings_character_edit,
                "Select Target Character Rig",
                "3D Character (*.blend *.fbx *.glb *.gltf);;All Files (*)",
            )
        )

        form.addWidget(_body_label("MediaPipe Pose Task", tools_card), 0, 0)
        form.addWidget(self.settings_pose_task_edit, 0, 1)
        form.addWidget(pose_browse, 0, 2)

        form.addWidget(_body_label("LSTM Checkpoint (.pt)", tools_card), 1, 0)
        form.addWidget(self.settings_lstm_ckpt_edit, 1, 1)
        form.addWidget(ckpt_browse, 1, 2)

        form.addWidget(_body_label("Blender 5.3.0 Executable", tools_card), 2, 0)
        form.addWidget(self.settings_blender_edit, 2, 1)
        form.addWidget(blender_browse, 2, 2)

        form.addWidget(_body_label("Target Character Asset", tools_card), 3, 0)
        form.addWidget(self.settings_character_edit, 3, 1)
        form.addWidget(char_browse, 3, 2)

        self.settings_pose_backend_combo = ComboBox(tools_card)
        self.settings_pose_backend_combo.addItem("RTMW3D (WholeBody)", userData=PoseBackend.RTMW3D.value)
        self.settings_pose_backend_combo.addItem("MediaPipe", userData=PoseBackend.MEDIAPIPE.value)
        settings_backend_idx = self.settings_pose_backend_combo.findData(self._selected_pose_backend())
        if settings_backend_idx >= 0:
            self.settings_pose_backend_combo.setCurrentIndex(settings_backend_idx)
        self.settings_pose_backend_combo.currentIndexChanged.connect(
            lambda: self._on_pose_backend_changed(str(self.settings_pose_backend_combo.currentData()))
        )
        form.addWidget(_body_label("Pose Extraction Engine", tools_card), 4, 0)
        form.addWidget(self.settings_pose_backend_combo, 4, 1, 1, 2)

        tools_card.body_layout.addLayout(form)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        apply_btn = PrimaryPushButton(FluentIcon.COMPLETED, "Apply & Refresh Status", tools_card)
        apply_btn.clicked.connect(self._apply_settings)

        auto_blender_btn = TransparentPushButton(FluentIcon.SEARCH, "Auto-Detect Blender", tools_card)
        auto_blender_btn.clicked.connect(self._auto_detect_blender)

        actions.addWidget(apply_btn)
        actions.addWidget(auto_blender_btn)
        actions.addStretch(1)
        tools_card.body_layout.addLayout(actions)
        layout.addWidget(tools_card)

        paths_card = create_card(
            title="Workspace Directories & Runtime",
            subtitle="Configured directory roots and 3D viewport status",
            badge_text="Active",
            badge_variant="success",
        )
        viewport_state = (
            "Hardware Quick3D Active"
            if self.studio_workspace.viewer_3d.is_3d_ready()
            else "Fallback Mode"
        )
        self._add_bullet_rows(
            paths_card,
            (
                ("Workspace Root", str(self.workspace_root)),
                ("Models Directory", str(self.models_dir)),
                ("Raw Videos", str(self.raw_videos_dir)),
                ("Extracted CSVs", str(self.extracted_csv_dir)),
                ("Processed Tensors", str(self.processed_tensors_dir)),
                ("BVH Exports", str(self.bvh_exports_dir)),
                ("3D Viewport Backend", viewport_state),
                ("Blender / Unity", "Blender 5.3.0 (core/blender_retarget.py) • Unity 6.6 FBX/BVH"),
            ),
        )
        layout.addWidget(paths_card)
        layout.addStretch(1)
        return page

    def _add_bullet_rows(
        self,
        card: QWidget,
        items: tuple[tuple[str, str], ...],
    ) -> None:
        body = getattr(card, "body_layout", card.layout())
        for label_text, desc_text in items:
            row = QHBoxLayout()
            row.setContentsMargins(0, 2, 0, 2)
            row.setSpacing(12)
            key_label = _body_label(label_text, card)
            key_label.setStyleSheet(f"color: {Palette.TEXT_PRIMARY}; font-weight: 500;")
            key_label.setFixedWidth(180)
            row.addWidget(key_label, 0, Qt.AlignmentFlag.AlignTop)

            val_label = _muted_label(desc_text, card)
            val_label.setWordWrap(True)
            row.addWidget(val_label, 1)
            body.addLayout(row)

    # ------------------------------------------------------------------
    # Signal Wiring & Studio Handlers
    # ------------------------------------------------------------------

    def _wire_studio_signals(self) -> None:
        sw = self.studio_workspace
        sw.import_video_clicked.connect(self._on_studio_import_video)
        sw.load_csv_clicked.connect(self._on_studio_load_csv)
        sw.import_exmr_clicked.connect(self._on_studio_import_exmr)
        sw.detect_dancers_clicked.connect(self._on_studio_detect_dancers)
        sw.pose_backend_changed.connect(self._on_pose_backend_changed)
        sw.run_analysis_clicked.connect(self._on_studio_run_analysis)
        sw.cancel_analysis_clicked.connect(self._on_studio_cancel_analysis)
        sw.load_demo_clicked.connect(self._on_studio_load_demo)
        sw.reset_studio_clicked.connect(self._on_studio_reset)
        sw.export_bvh_clicked.connect(self._on_export_bvh_clicked)
        sw.open_blender_clicked.connect(self._on_open_blender_clicked)

    def _on_studio_import_video(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Moroccan Dance Video",
            str(self.raw_videos_dir),
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm *.m4v);;All Files (*)",
        )
        if not file_path:
            return
        path = Path(file_path)
        self._studio_video_path = path
        self._current_exmr_clip = None
        self._last_bvh_path = None
        self._current_landmarks_3d = []
        self.studio_workspace.viewer_3d.reset_pose()
        self.studio_workspace.video_canvas.set_video_preview(path)
        self.studio_workspace.video_badge.set_status(path.name, variant="accent")
        self.studio_workspace.detect_dancers_btn.setEnabled(True)
        self.studio_workspace.reset_detected_dancers()
        self.studio_workspace.run_analysis_btn.setEnabled(True)
        self.studio_workspace.export_bvh_btn.setEnabled(False)
        self.studio_workspace.open_blender_btn.setEnabled(False)
        self.studio_workspace.progress_bar.setValue(0)
        self.studio_workspace.progress_label.setText(
            f"Loaded {path.name} — Detect Dancers or click Run Analysis"
        )
        self.pipeline_stepper.set_active_stage(0)
        self.log(f"Imported video for studio analysis: {path}", "INFO")

    def _on_studio_detect_dancers(self) -> None:
        if self._studio_video_path is None or not self._studio_video_path.is_file():
            self._notify("No Video", "Import a valid video file first", "warning")
            return
        if self._studio_detection_worker is not None and self._studio_detection_worker.isRunning():
            return

        sw = self.studio_workspace
        track_id_val = int(sw.track_id_spin.value())
        cfg = ExtractionConfig(
            pose_model_path=self._pose_task_path(),
            pose_backend=self._selected_pose_backend(),
            tracking_mode=TrackingMode.MULTI_DANCER,
            target_track_id=track_id_val if track_id_val > 0 else None,
            crop_padding_ratio=0.15,
            device=self._preferred_torch_device(),
        )
        worker = DancerDetectionWorker(self._studio_video_path, cfg, frame_index=0, parent=self)
        worker.log_message.connect(self.log)
        worker.status_changed.connect(sw.progress_label.setText)
        worker.result_ready.connect(self._on_studio_detection_finished)
        worker.error.connect(lambda msg: self._notify("Detection Error", msg, "error"))
        worker.finished.connect(lambda: sw.detect_dancers_btn.setEnabled(self._studio_video_path is not None))
        self._studio_detection_worker = worker
        sw.detect_dancers_btn.setEnabled(False)
        worker.start()

    def _on_studio_detection_finished(self, payload: dict[str, Any]) -> None:
        sw = self.studio_workspace
        qimage: QImage = payload.get("image", QImage())
        tracked: list[TrackedPerson] = payload.get("tracked_people", [])
        if not qimage.isNull():
            sw.video_canvas.set_live_qimage(qimage)

        sw.detected_dancers_combo.blockSignals(True)
        sw.detected_dancers_combo.clear()
        sw.detected_dancers_combo.addItem("Auto (Highest Conf)", userData=None)
        for person in tracked:
            sw.detected_dancers_combo.addItem(
                f"Track ID #{person.track_id} ({person.confidence * 100:.0f}%)",
                userData=person.track_id,
            )
        if tracked:
            sw.detected_dancers_combo.setCurrentIndex(1)
        sw.detected_dancers_combo.blockSignals(False)

        if tracked:
            top_id = int(tracked[0].track_id)
            multi_idx = sw.tracking_mode_combo.findData(TrackingMode.MULTI_DANCER.value)
            if multi_idx >= 0:
                sw.tracking_mode_combo.setCurrentIndex(multi_idx)
            sw.track_id_spin.setValue(top_id)
            sw.progress_label.setText(
                f"Detected {len(tracked)} dancer(s) — Locked Track ID #{top_id} (15% padded crop)"
            )
            self.pipeline_stepper.set_active_stage(1)
        else:
            sw.progress_label.setText("No dancers detected on frame 0 — check video or use Single Dancer mode")

    def _on_studio_run_analysis(self) -> None:
        if self._studio_video_path is None or not self._studio_video_path.is_file():
            self._notify("No Video", "Import a valid video file first", "warning")
            return
        if self._studio_worker is not None and self._studio_worker.isRunning():
            return

        sw = self.studio_workspace
        mode = str(sw.tracking_mode_combo.currentData())
        track_id_val = int(sw.track_id_spin.value())
        target_id = track_id_val if (mode == TrackingMode.MULTI_DANCER.value and track_id_val > 0) else None

        ext_cfg = ExtractionConfig(
            pose_model_path=self._pose_task_path(),
            pose_backend=self._selected_pose_backend(),
            target_track_id=target_id,
            crop_padding_ratio=0.15,
            tracking_mode=mode,
            device=self._preferred_torch_device(),
        )
        cache_dir = self.processed_tensors_dir / "_studio_cache"

        worker = StudioAnalysisWorker(
            video_path=self._studio_video_path,
            extraction_config=ext_cfg,
            output_csv_dir=cache_dir,
            checkpoint_path=self._checkpoint_path(),
            sequence_length=int(self.seq_len_spin.value()),
            stride=int(self.stride_spin.value()),
            device=self._preferred_torch_device(),
            parent=self,
        )
        worker.stage_changed.connect(self.pipeline_stepper.set_active_stage)
        worker.progress.connect(self._on_studio_worker_progress)
        worker.preview_frame.connect(sw.video_canvas.set_live_qimage)
        worker.log_message.connect(self.log)
        worker.result_ready.connect(self._on_studio_analysis_finished)
        worker.cancelled.connect(self._on_studio_analysis_cancelled)
        worker.error.connect(self._on_studio_analysis_error)
        worker.finished.connect(self._on_studio_worker_cleanup)

        self._studio_worker = worker
        self._last_bvh_path = None
        sw.run_analysis_btn.setEnabled(False)
        sw.import_btn.setEnabled(False)
        sw.load_csv_btn.setEnabled(False)
        sw.import_exmr_btn.setEnabled(False)
        self.ds_load_csv_3d_btn.setEnabled(False)
        sw.cancel_btn.setEnabled(True)
        sw.progress_bar.setValue(0)
        worker.start()

    def _on_studio_cancel_analysis(self) -> None:
        if self._studio_worker is not None and self._studio_worker.isRunning():
            self._studio_worker.cancel()
        if self._csv_load_worker is not None and self._csv_load_worker.isRunning():
            self._csv_load_worker.cancel()

    def _on_studio_worker_progress(self, pct: int, message: str) -> None:
        self.studio_workspace.progress_bar.setValue(pct)
        self.studio_workspace.progress_label.setText(message)

    def _on_studio_analysis_finished(self, result: StudioAnalysisResult) -> None:
        self._current_exmr_clip = None
        self._current_landmarks_3d = sanitize_finite_landmarks(result.landmarks_world_3d)
        self._current_fps = float(result.fps)
        self._last_bvh_path = None

        sw = self.studio_workspace
        sw.load_kinematics_sequence(
            result.kinematics,
            video_path=result.video_path,
            landmarks_2d=result.landmarks_2d,
            landmarks_3d=self._current_landmarks_3d,
            auto_play=True,
        )

        if result.prediction is not None:
            pred = result.prediction
            merged_labels = {**self._label_names, **(pred.label_names or {})}
            display_name = pred.predicted_display_label or self._display_label(
                pred.predicted_label,
                merged_labels,
            )
            self._current_dance_label = pred.predicted_label
            sw.set_classification_summary(
                label_text=display_name,
                badge_variant="brass",
                confidence_text=f"{pred.confidence * 100:.1f}%",
                class_probabilities=pred.class_probabilities,
                movement_tags=result.movement_tags,
                label_names=merged_labels,
            )
            sw.progress_label.setText(
                f"Detected {display_name} ({pred.confidence * 100:.1f}%) — "
                f"{result.detected_frames}/{result.total_frames} frames tracked"
            )
        else:
            self._current_dance_label = "pose_replay"
            status_text = "3D Pose Only (Untrained)" if result.model_missing else "3D Pose Only"
            sw.set_classification_summary(
                label_text=status_text,
                badge_variant="warning",
                confidence_text="N/A",
                class_probabilities={c: 0.0 for c in self._dance_classes},
                movement_tags=result.movement_tags,
                label_names=self._label_names,
            )
            sw.progress_label.setText(
                f"3D pose ready ({result.detected_frames}/{result.total_frames} frames) — "
                "Train LSTM model in Dance Analysis to classify steps"
            )

        self.pipeline_stepper.set_active_stage(3)

    def _on_studio_analysis_cancelled(self) -> None:
        self.studio_workspace.progress_label.setText("Studio analysis cancelled")
        self.log("Studio analysis cancelled by user.", "WARNING")

    def _on_studio_analysis_error(self, message: str) -> None:
        self.studio_workspace.progress_label.setText(f"Error: {message}")
        self._notify("Analysis Error", message, "error")

    def _on_studio_worker_cleanup(self) -> None:
        sw = self.studio_workspace
        sw.run_analysis_btn.setEnabled(self._studio_video_path is not None)
        sw.import_btn.setEnabled(True)
        sw.load_csv_btn.setEnabled(True)
        sw.import_exmr_btn.setEnabled(True)
        self.ds_load_csv_3d_btn.setEnabled(True)
        sw.cancel_btn.setEnabled(False)

    def _on_studio_load_csv(self) -> None:
        if (self._studio_worker is not None and self._studio_worker.isRunning()) or (
            self._csv_load_worker is not None and self._csv_load_worker.isRunning()
        ):
            return

        start_dir = (
            self.extracted_csv_dir
            if self.extracted_csv_dir.is_dir()
            else self.workspace_root
        )
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Extracted Pose CSV into 3D Viewport",
            str(start_dir),
            "Extracted Pose CSV (*.csv);;All Files (*)",
        )
        if not file_path:
            return

        csv_path = Path(file_path)
        self.switch_section(0)
        sw = self.studio_workspace
        worker = CSVPoseLoadWorker(
            csv_path=csv_path,
            default_fps=float(self.bvh_fps_spin.value()) if self.bvh_fps_spin.value() > 0 else 30.0,
            smooth=True,
            parent=self,
        )
        worker.progress.connect(self._on_studio_worker_progress)
        worker.log_message.connect(self.log)
        worker.result_ready.connect(self._on_csv_load_finished)
        worker.cancelled.connect(self._on_csv_load_cancelled)
        worker.error.connect(self._on_csv_load_error)
        worker.finished.connect(self._on_csv_worker_cleanup)

        self._csv_load_worker = worker
        self._last_bvh_path = None
        sw.load_csv_btn.setEnabled(False)
        sw.import_btn.setEnabled(False)
        sw.import_exmr_btn.setEnabled(False)
        sw.run_analysis_btn.setEnabled(False)
        self.ds_load_csv_3d_btn.setEnabled(False)
        sw.cancel_btn.setEnabled(True)
        sw.progress_bar.setValue(0)
        worker.start()

    def _on_csv_load_finished(self, result: CSVReplayResult) -> None:
        loaded = result.loaded_csv
        self._studio_video_path = None
        self._current_exmr_clip = None
        self._current_landmarks_3d = sanitize_finite_landmarks(loaded.landmarks_world)
        self._current_fps = float(loaded.fps)
        self._last_bvh_path = None

        raw_label = loaded.dance_label.strip() or "unknown"
        norm_key = normalize_class_key(raw_label) or raw_label.lower()
        has_known_label = bool(norm_key and norm_key != "unknown")
        self._current_dance_label = norm_key if has_known_label else "csv_pose"
        display_name = self._display_label(norm_key) if has_known_label else "Unlabeled"

        sw = self.studio_workspace
        sw.video_badge.set_status(f"CSV: {result.csv_path.name}", variant="accent")
        sw.detect_dancers_btn.setEnabled(False)
        sw.reset_detected_dancers()
        sw.run_analysis_btn.setEnabled(False)
        sw.load_kinematics_sequence(
            result.kinematics,
            video_path=None,
            landmarks_2d=loaded.landmarks_2d,
            landmarks_3d=self._current_landmarks_3d,
            auto_play=True,
        )

        if has_known_label:
            prob_keys = list(self._dance_classes)
            if norm_key not in prob_keys:
                prob_keys.append(norm_key)
            class_probs = {key: (1.0 if key == norm_key else 0.0) for key in prob_keys}
            badge_text = f"{display_name} (CSV)"
            badge_variant = "brass"
        else:
            class_probs = {c: 0.0 for c in self._dance_classes}
            badge_text = "CSV Pose Replay"
            badge_variant = "accent"

        sw.set_classification_summary(
            label_text=badge_text,
            badge_variant=badge_variant,
            confidence_text=f"{loaded.total_frames} frames",
            class_probabilities=class_probs,
            movement_tags=result.movement_tags,
            label_names=self._label_names,
        )
        sw.progress_label.setText(
            f"Loaded CSV {result.csv_path.name} — Label: {display_name} ({raw_label}), "
            f"{loaded.total_frames} frames ({loaded.detected_frames} detected) at {loaded.fps:.1f} FPS"
        )
        self.pipeline_stepper.set_active_stage(3)

    def _on_csv_load_cancelled(self) -> None:
        self.studio_workspace.progress_label.setText("CSV load cancelled")
        self.log("CSV pose load cancelled by user.", "WARNING")

    def _on_csv_load_error(self, message: str) -> None:
        self.studio_workspace.progress_label.setText(f"CSV error: {message}")
        self._notify("CSV Load Error", message, "error")

    def _on_csv_worker_cleanup(self) -> None:
        sw = self.studio_workspace
        sw.load_csv_btn.setEnabled(True)
        sw.import_btn.setEnabled(True)
        sw.import_exmr_btn.setEnabled(True)
        sw.run_analysis_btn.setEnabled(self._studio_video_path is not None)
        self.ds_load_csv_3d_btn.setEnabled(True)
        sw.cancel_btn.setEnabled(False)

    def _on_studio_import_exmr(self) -> None:
        if (self._studio_worker is not None and self._studio_worker.isRunning()) or (
            self._csv_load_worker is not None and self._csv_load_worker.isRunning()
        ):
            return

        downloads_dir = Path.home() / "Downloads"
        start_dir = self._last_exmr_dir or (downloads_dir if downloads_dir.is_dir() else self.workspace_root)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import ExMR Motion (.npz)",
            str(start_dir),
            "ExMR Results (results.npz *.npz);;NumPy Archives (*.npz);;All Files (*)",
        )
        if not file_path:
            return
        self.load_exmr_file(Path(file_path), auto_play=True)

    def load_exmr_file(
        self,
        npz_path: Path | str,
        *,
        auto_play: bool = True,
    ) -> ExMRClip | None:
        """Load an offline ExMR `.npz` clip into synced 2D video/overlay + 3D rig playback."""
        path = Path(npz_path)
        self._last_exmr_dir = path.parent
        try:
            clip = load_exmr_npz(path)
        except Exception as exc:
            self.log(f"ExMR import failed for '{path.name}': {exc}", "ERROR")
            self._notify("ExMR Import Error", str(exc), "error")
            return None

        paired_video = find_paired_exmr_video(path)
        self._studio_video_path = None
        self._current_exmr_clip = clip
        self._current_landmarks_3d = []
        self._current_dance_label = clip.sequence.dance_label
        self._current_fps = float(clip.fps)
        self._last_bvh_path = None

        self.switch_section(0)
        sw = self.studio_workspace
        sw.video_badge.set_status(
            f"ExMR + {paired_video.name}" if paired_video is not None else f"ExMR: {path.name}",
            variant="accent",
        )
        sw.detect_dancers_btn.setEnabled(False)
        sw.reset_detected_dancers()
        sw.run_analysis_btn.setEnabled(False)
        sw.load_exmr_clip(clip, video_path=paired_video, auto_play=auto_play)

        mode_tag = "2D+3D Sync" if paired_video is not None else "3D Only"
        sw.set_classification_summary(
            label_text="ExMR SMPL-X",
            badge_variant="accent",
            confidence_text=f"{clip.sequence.num_frames} frames",
            class_probabilities={c: 0.0 for c in self._dance_classes},
            movement_tags=("ExMR Offline", f"{clip.fps:.0f} FPS", mode_tag),
            label_names=self._label_names,
        )
        sw.progress_bar.setValue(100)
        if paired_video is not None:
            status_msg = (
                f"Loaded ExMR {path.name} ({clip.sequence.num_frames} frames @ {clip.fps:.1f} FPS) "
                f"synced with {paired_video.name}"
            )
        else:
            status_msg = (
                f"Loaded ExMR {path.name} ({clip.sequence.num_frames} frames @ {clip.fps:.1f} FPS) "
                "in 3D-only mode (no paired .mp4 found)"
            )
        sw.progress_label.setText(status_msg)
        self.pipeline_stepper.set_active_stage(3)
        self.log(status_msg, "SUCCESS")
        self._notify("ExMR Loaded", paired_video.name if paired_video else path.name, "success")
        return clip

    def _on_studio_load_demo(self, style: str) -> None:
        kin = SkeletonKinematics()
        seq = kin.generate_sample_sequence(style, num_frames=120, fps=30.0)
        landmarks = [
            list(frame.landmarks_3d)
            for frame in (seq.raw_frames or seq.frames)
            if frame.landmarks_3d is not None
        ]

        self._studio_video_path = None
        self._current_exmr_clip = None
        self._current_landmarks_3d = sanitize_finite_landmarks(landmarks)
        self._current_dance_label = style
        self._current_fps = 30.0
        self._last_bvh_path = None

        style_key = normalize_class_key(style) or style.strip().lower()
        display_name = self._display_label(style_key)

        sw = self.studio_workspace
        sw.video_badge.set_status(f"Demo: {display_name}", variant="accent")
        sw.run_analysis_btn.setEnabled(False)
        sw.load_kinematics_sequence(
            seq,
            video_path=None,
            landmarks_2d=None,
            landmarks_3d=self._current_landmarks_3d,
            auto_play=True,
        )
        top_conf = seq.confidence_scores.get(style_key, seq.confidence_scores.get(style, 0.92))
        sw.set_classification_summary(
            label_text=f"{display_name} (Demo)",
            badge_variant="brass",
            confidence_text=f"{top_conf * 100:.1f}%",
            class_probabilities=seq.confidence_scores,
            movement_tags=seq.movement_tags,
            label_names=self._label_names,
        )
        sw.progress_bar.setValue(100)
        sw.progress_label.setText(f"Playing {display_name} demo sequence in 3D")
        self.pipeline_stepper.set_active_stage(3)
        self.log(f"Loaded synthetic 3D demo sequence: {display_name}", "INFO")

    def _on_studio_reset(self) -> None:
        self._studio_video_path = None
        self._current_exmr_clip = None
        self._current_landmarks_3d = []
        self._current_dance_label = "dance"
        self._last_bvh_path = None
        self.studio_workspace.reset_studio()
        self.log("Studio workspace reset to idle stance.", "INFO")

    # ------------------------------------------------------------------
    # Stage 3: BVH Export & Blender 5.3.0 / Unity 6.6 Handlers
    # ------------------------------------------------------------------

    def _current_bvh_config(self) -> BVHExportConfig:
        fps_val = float(self.bvh_fps_spin.value()) if self.bvh_fps_spin.value() > 0 else self._current_fps
        return BVHExportConfig(
            fps=fps_val,
            rotation_order=str(self.bvh_order_combo.currentData()),
            smooth_method=str(self.bvh_smooth_combo.currentData()),
            smooth_window=int(self.bvh_window_spin.value()),
        )

    def _on_export_bvh_clicked(self) -> None:
        self._pending_blender_after_bvh = False
        self._start_bvh_export()

    def _on_open_blender_clicked(self) -> None:
        blender_exe = self._resolved_blender_executable()
        if blender_exe is None:
            self._notify(
                "Blender Not Found",
                "Install Blender 5.3.0 or set blender.exe in Settings",
                "warning",
            )
            return

        if self._last_bvh_path is not None and self._last_bvh_path.is_file():
            self._launch_blender_gui(self._last_bvh_path, blender_exe)
            return

        if not self._current_landmarks_3d:
            self._notify(
                "No 3D Motion Loaded",
                "Analyze a video, load a CSV, or preview a demo first",
                "info",
            )
            return

        self._pending_blender_after_bvh = True
        self._start_bvh_export()

    def _on_export_unity_fbx_clicked(self) -> None:
        if self._blender_worker is not None and self._blender_worker.isRunning():
            return
        blender_exe = self._resolved_blender_executable()
        if blender_exe is None:
            self._notify(
                "Blender Not Found",
                "Configure Blender 5.3.0 executable in Settings first",
                "warning",
            )
            return
        if self._last_bvh_path is None or not self._last_bvh_path.is_file():
            self._notify(
                "BVH Required",
                "Export a .BVH file first before baking Unity FBX",
                "info",
            )
            return

        fbx_path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Export Unity 6.6 FBX",
            str(self.bvh_exports_dir / f"{self._last_bvh_path.stem}_unity.fbx"),
            "FBX Files (*.fbx)",
        )
        if not fbx_path_str:
            return

        cfg = BlenderLaunchConfig(
            bvh_path=self._last_bvh_path,
            blender_executable=blender_exe,
            character_blend_path=self._target_character_path(),
            output_fbx_path=Path(fbx_path_str),
            background=True,
            play=False,
            fps=float(self.bvh_fps_spin.value()),
        )
        worker = BlenderExportWorker(cfg, parent=self)
        worker.log_message.connect(self.log)
        worker.status_changed.connect(self.export_3d_status.setText)
        worker.result_ready.connect(self._on_unity_fbx_exported)
        worker.error.connect(lambda msg: self._notify("Unity FBX Export Error", msg, "error"))
        worker.finished.connect(lambda: self.page_export_fbx_btn.setEnabled(True))
        self._blender_worker = worker
        self.page_export_fbx_btn.setEnabled(False)
        worker.start()

    def _on_unity_fbx_exported(self, path: Path) -> None:
        self.export_3d_status.setText(f"Unity 6.6 FBX exported: {path}")
        self._notify("Unity FBX Exported", Path(path).name, "success")

    def _start_bvh_export(self) -> None:
        if not self._current_landmarks_3d:
            self._notify(
                "No 3D Motion",
                "Analyze a video, load a CSV, or click Preview Demo 3D first",
                "info",
            )
            return
        if self._bvh_worker is not None and self._bvh_worker.isRunning():
            return

        cfg = self._current_bvh_config()
        worker = BVHExportWorker(
            self._current_landmarks_3d,
            fps=cfg.fps,
            dance_label=self._current_dance_label,
            config=cfg,
            output_dir=self.bvh_exports_dir,
            parent=self,
        )
        worker.log_message.connect(self.log)
        worker.progress.connect(self._on_bvh_progress)
        worker.result_ready.connect(self._on_bvh_exported)
        worker.error.connect(lambda msg: self._notify("BVH Export Error", msg, "error"))
        worker.finished.connect(self._on_bvh_cleanup)

        self._bvh_worker = worker
        self.studio_workspace.export_bvh_btn.setEnabled(False)
        self.page_export_bvh_btn.setEnabled(False)
        worker.start()

    def _on_bvh_progress(self, pct: int, message: str) -> None:
        self.studio_workspace.progress_bar.setValue(pct)
        self.studio_workspace.progress_label.setText(message)
        self.export_3d_status.setText(message)

    def _on_bvh_exported(self, bvh_path: Path) -> None:
        self._last_bvh_path = Path(bvh_path)
        self.last_bvh_edit.setText(str(self._last_bvh_path))
        self.export_3d_status.setText(f"BVH exported -> {self._last_bvh_path}")
        self.studio_workspace.progress_label.setText(f"BVH exported: {self._last_bvh_path.name}")
        self._notify("BVH Exported", self._last_bvh_path.name, "success")

        if self._pending_blender_after_bvh:
            self._pending_blender_after_bvh = False
            blender_exe = self._resolved_blender_executable()
            if blender_exe is not None:
                self._launch_blender_gui(self._last_bvh_path, blender_exe)

    def _on_bvh_cleanup(self) -> None:
        has_motion = bool(self._current_landmarks_3d)
        self.studio_workspace.export_bvh_btn.setEnabled(has_motion)
        self.page_export_bvh_btn.setEnabled(True)

    def _launch_blender_gui(self, bvh_path: Path, blender_exe: Path) -> None:
        try:
            cfg = BlenderLaunchConfig(
                bvh_path=bvh_path,
                blender_executable=blender_exe,
                character_blend_path=self._target_character_path(),
                background=False,
                play=True,
                fps=float(self.bvh_fps_spin.value()),
            )
            launch_blender_retarget(cfg)
            self.log(f"Launched Blender 5.3.0 with {bvh_path.name} (non-blocking).", "SUCCESS")
            self.export_3d_status.setText(f"Launched Blender 5.3.0 -> {bvh_path.name}")
            self._notify("Blender 5.3.0 Launched", bvh_path.name, "success")
        except Exception as exc:
            self.log(f"Failed to launch Blender: {exc}", "ERROR")
            self._notify("Blender Launch Error", str(exc), "error")

    # ------------------------------------------------------------------
    # Dataset & Dancer Detection Handlers
    # ------------------------------------------------------------------

    def _on_ds_mode_changed(self) -> None:
        is_multi = str(self.ds_mode_combo.currentData()) == TrackingMode.MULTI_DANCER.value
        self.ds_track_id_spin.setEnabled(is_multi)

    def _on_detected_id_picked(self) -> None:
        picked = self.ds_detected_combo.currentData()
        if picked is not None:
            multi_idx = self.ds_mode_combo.findData(TrackingMode.MULTI_DANCER.value)
            if multi_idx >= 0:
                self.ds_mode_combo.setCurrentIndex(multi_idx)
            self.ds_track_id_spin.setValue(int(picked))

    def _browse_dataset_video(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video for Extraction",
            str(self.raw_videos_dir),
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm *.m4v);;All Files (*)",
        )
        if not file_path:
            return
        path = Path(file_path)
        self.ds_video_edit.setText(str(path))
        parent_key = normalize_class_key(path.parent.name)
        matched_idx = self.ds_label_combo.findData(parent_key)
        if matched_idx >= 0:
            self.ds_label_combo.setCurrentIndex(matched_idx)

    def _build_dataset_extraction_config(self) -> ExtractionConfig:
        mode = str(self.ds_mode_combo.currentData())
        track_id_val = int(self.ds_track_id_spin.value())
        target_id = track_id_val if (mode == TrackingMode.MULTI_DANCER.value and track_id_val > 0) else None
        return ExtractionConfig(
            pose_model_path=self._pose_task_path(),
            pose_backend=self._selected_pose_backend(),
            target_track_id=target_id,
            crop_padding_ratio=0.15,
            tracking_mode=mode,
            device=self._preferred_torch_device(),
            preview_stride=2,
        )

    def _start_dancer_detection(self) -> None:
        video_text = self.ds_video_edit.text().strip()
        if not video_text or not Path(video_text).is_file():
            self._notify("No Video Selected", "Select an existing video file first", "warning")
            return
        if self._detection_worker is not None and self._detection_worker.isRunning():
            return

        cfg = self._build_dataset_extraction_config()
        worker = DancerDetectionWorker(Path(video_text), cfg, frame_index=0, parent=self)
        worker.log_message.connect(self.log)
        worker.status_changed.connect(self.ds_status_label.setText)
        worker.result_ready.connect(self._on_dancer_detection_finished)
        worker.error.connect(lambda msg: self._notify("Detection Error", msg, "error"))
        worker.finished.connect(lambda: self.ds_detect_btn.setEnabled(True))
        self._detection_worker = worker
        self.ds_detect_btn.setEnabled(False)
        worker.start()

    def _on_dancer_detection_finished(self, payload: dict[str, Any]) -> None:
        qimage: QImage = payload.get("image", QImage())
        tracked: list[TrackedPerson] = payload.get("tracked_people", [])
        if not qimage.isNull():
            self._set_dataset_preview_qimage(qimage)

        self.ds_detected_combo.blockSignals(True)
        self.ds_detected_combo.clear()
        self.ds_detected_combo.addItem("Auto (Highest Conf)", userData=None)
        for person in tracked:
            self.ds_detected_combo.addItem(
                f"Track ID #{person.track_id} ({person.confidence * 100:.0f}%)",
                userData=person.track_id,
            )
        if tracked:
            self.ds_detected_combo.setCurrentIndex(1)
        self.ds_detected_combo.blockSignals(False)

        if tracked:
            multi_idx = self.ds_mode_combo.findData(TrackingMode.MULTI_DANCER.value)
            if multi_idx >= 0:
                self.ds_mode_combo.setCurrentIndex(multi_idx)
            self.ds_track_id_spin.setValue(tracked[0].track_id)
            self.ds_status_label.setText(f"Detected {len(tracked)} dancer(s) — Track ID #{tracked[0].track_id} selected")
        else:
            self.ds_status_label.setText("No dancers detected on frame 0")

    def _start_single_extraction(self) -> None:
        video_text = self.ds_video_edit.text().strip()
        if not video_text or not Path(video_text).is_file():
            self._notify("Invalid Video", "Select a valid video file first", "warning")
            return
        if self._extraction_worker is not None and self._extraction_worker.isRunning():
            return

        video_path = Path(video_text)
        raw_label = self.ds_label_combo.currentData()
        if not raw_label:
            self._notify(
                "No Categories Found",
                f"Create at least one dance folder under {self.raw_videos_dir}",
                "warning",
            )
            return
        label = str(raw_label)
        out_csv = self.extracted_csv_dir / f"{label}_{video_path.stem}.csv"
        cfg = self._build_dataset_extraction_config()

        worker = ExtractionWorker(
            cfg,
            video_path=video_path,
            output_csv_path=out_csv,
            dance_label=label,
            parent=self,
        )
        self._launch_extraction_worker(worker)

    def _start_batch_extraction(self) -> None:
        batch_dir = Path(self.ds_batch_dir_edit.text().strip() or str(self.raw_videos_dir))
        if not batch_dir.is_dir():
            self._notify("Batch Folder Missing", str(batch_dir), "warning")
            return
        if self._extraction_worker is not None and self._extraction_worker.isRunning():
            return

        cfg = self._build_dataset_extraction_config()
        worker = ExtractionWorker(
            cfg,
            batch_raw_root=batch_dir,
            batch_csv_root=self.extracted_csv_dir,
            overwrite=self.ds_overwrite_chk.isChecked(),
            parent=self,
        )
        self._launch_extraction_worker(worker)

    def _launch_extraction_worker(self, worker: ExtractionWorker) -> None:
        worker.progress.connect(self._on_extraction_progress)
        worker.preview_frame.connect(self._set_dataset_preview_qimage)
        worker.log_message.connect(self.log)
        worker.result_ready.connect(self._on_extraction_finished)
        worker.cancelled.connect(lambda: self.ds_status_label.setText("Extraction cancelled"))
        worker.error.connect(lambda msg: self._notify("Extraction Error", msg, "error"))
        worker.finished.connect(self._on_extraction_cleanup)

        self._extraction_worker = worker
        self.ds_extract_single_btn.setEnabled(False)
        self.ds_extract_batch_btn.setEnabled(False)
        self.ds_cancel_btn.setEnabled(True)
        self.ds_progress.setValue(0)
        worker.start()

    def _cancel_extraction(self) -> None:
        if self._extraction_worker is not None and self._extraction_worker.isRunning():
            self._extraction_worker.cancel()

    def _on_extraction_progress(self, pct: int, message: str) -> None:
        self.ds_progress.setValue(pct)
        self.ds_status_label.setText(message)

    def _on_extraction_finished(self, payload: ExtractionResult | list[ExtractionResult]) -> None:
        self.refresh_dataset_counts()
        if isinstance(payload, list):
            msg = f"Batch complete: {len(payload)} video CSV(s) written"
            self.ds_status_label.setText(msg)
            self._notify("Batch Extraction Complete", msg, "success")
        else:
            msg = f"{payload.extracted_frames}/{payload.total_frames} frames -> {payload.output_csv_path.name}"
            self.ds_status_label.setText(f"Done: {msg}")
            self._notify("Pose Extraction Complete", msg, "success")

    def _on_extraction_cleanup(self) -> None:
        self.ds_extract_single_btn.setEnabled(True)
        self.ds_extract_batch_btn.setEnabled(True)
        self.ds_cancel_btn.setEnabled(False)

    def _set_dataset_preview_qimage(self, qimage: QImage) -> None:
        if qimage.isNull():
            return
        try:
            dpr = float(self.ds_preview_label.devicePixelRatioF())
        except Exception:
            dpr = 1.0
        if not math.isfinite(dpr) or dpr <= 0.0:
            dpr = 1.0
        target = self.ds_preview_label.size()
        phys_w = max(1, int(round(target.width() * dpr)))
        phys_h = max(1, int(round(target.height() * dpr)))
        if target.width() > 0 and target.height() > 0 and (
            qimage.width() > phys_w or qimage.height() > phys_h
        ):
            qimage = qimage.scaled(
                phys_w,
                phys_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        pixmap = QPixmap.fromImage(qimage)
        pixmap.setDevicePixelRatio(dpr)
        self.ds_preview_label.setPixmap(pixmap)

    # ------------------------------------------------------------------
    # LSTM Training Handlers
    # ------------------------------------------------------------------

    def _start_training(self) -> None:
        if self._training_worker is not None and self._training_worker.isRunning():
            return

        csv_dir = Path(self.train_csv_dir_edit.text().strip() or str(self.extracted_csv_dir))
        if not csv_dir.is_dir():
            self._notify("CSV Folder Missing", str(csv_dir), "warning")
            return

        ckpt_path = Path(self.train_ckpt_edit.text().strip() or str(self.models_dir / "dance_lstm.pt"))
        self.settings_lstm_ckpt_edit.setText(str(ckpt_path))

        prep_cfg = PreprocessConfig(
            sequence_length=int(self.seq_len_spin.value()),
            stride=int(self.stride_spin.value()),
            raw_videos_dir=self.raw_videos_dir,
        )
        self.epoch_table.setRowCount(0)
        self._configure_confusion_matrix(self._dance_classes, self._label_names)

        worker = TrainingWorker(
            csv_dir=csv_dir,
            tensors_dir=self.processed_tensors_dir,
            checkpoint_path=ckpt_path,
            preprocess_config=prep_cfg,
            hidden_size=int(self.hidden_size_spin.value()),
            num_layers=int(self.num_layers_spin.value()),
            dropout=float(self.dropout_spin.value()),
            epochs=int(self.epochs_spin.value()),
            batch_size=int(self.batch_size_spin.value()),
            learning_rate=float(self.lr_spin.value()),
            device=self._preferred_torch_device(),
            parent=self,
        )
        worker.progress.connect(self._on_train_progress)
        worker.epoch_metrics.connect(self._on_epoch_metrics)
        worker.log_message.connect(self.log)
        worker.result_ready.connect(self._on_training_finished)
        worker.cancelled.connect(lambda: self.train_status_label.setText("Training cancelled"))
        worker.error.connect(lambda msg: self._notify("Training Error", msg, "error"))
        worker.finished.connect(self._on_training_cleanup)

        self._training_worker = worker
        self.train_start_btn.setEnabled(False)
        self.train_cancel_btn.setEnabled(True)
        self.train_progress.setValue(0)
        worker.start()

    def _cancel_training(self) -> None:
        if self._training_worker is not None and self._training_worker.isRunning():
            self._training_worker.cancel()

    def _on_train_progress(self, pct: int, message: str) -> None:
        self.train_progress.setValue(pct)
        self.train_status_label.setText(message)

    def _on_epoch_metrics(
        self,
        epoch: int,
        total_epochs: int,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
    ) -> None:
        self.metrics_summary_label.setText(
            f"Epoch {epoch}/{total_epochs} | Train Acc {train_acc * 100:.1f}% | "
            f"Val Acc {val_acc * 100:.1f}% | Val Loss {val_loss:.4f}"
        )
        row = self.epoch_table.rowCount()
        self.epoch_table.insertRow(row)
        values = (
            f"{epoch}/{total_epochs}",
            f"{train_loss:.4f}",
            f"{val_loss:.4f}",
            f"{train_acc * 100:.1f}%",
            f"{val_acc * 100:.1f}%",
        )
        for col, text in enumerate(values):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.epoch_table.setItem(row, col, item)
        self.epoch_table.scrollToBottom()

    def _on_training_finished(self, payload: dict[str, Any]) -> None:
        report: EvaluationReport = payload["report"]
        self.train_progress.setValue(100)
        self.train_status_label.setText(
            f"Finished — Best Val Acc: {report.accuracy * 100:.2f}% | Checkpoint: {report.checkpoint_path}"
        )
        merged_labels = {**self._label_names, **(report.label_names or {})}
        self._configure_confusion_matrix(report.class_names, merged_labels)
        for r, row_vals in enumerate(report.confusion_matrix):
            if r >= self.confusion_table.rowCount():
                continue
            for c, val in enumerate(row_vals):
                if c >= self.confusion_table.columnCount():
                    continue
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if r == c:
                    item.setBackground(QColor(94, 158, 117, 65))
                self.confusion_table.setItem(r, c, item)
        self.refresh_status_badges()
        self._notify(
            "LSTM Training Complete",
            f"Best Val Acc: {report.accuracy * 100:.1f}% -> {report.checkpoint_path.name}",
            "success",
        )

    def _on_training_cleanup(self) -> None:
        self.train_start_btn.setEnabled(True)
        self.train_cancel_btn.setEnabled(False)

    def _configure_confusion_matrix(
        self,
        classes: Sequence[str],
        label_names: dict[str, str] | None = None,
    ) -> None:
        n = len(classes)
        if getattr(self, "cm_badge", None) is not None:
            noun = "Class" if n == 1 else "Classes"
            self.cm_badge.set_status(
                f"{n} {noun}",
                variant="brass" if n > 0 else "neutral",
            )
        self.confusion_table.clearContents()
        self.confusion_table.setRowCount(n)
        self.confusion_table.setColumnCount(n)
        if n > 0:
            headers = [self._display_label(c, label_names) for c in classes]
            self.confusion_table.setHorizontalHeaderLabels([f"Pred {h}" for h in headers])
            self.confusion_table.setVerticalHeaderLabels([f"True {h}" for h in headers])
        self._reset_confusion_matrix()

    def _reset_confusion_matrix(self) -> None:
        for r in range(self.confusion_table.rowCount()):
            for c in range(self.confusion_table.columnCount()):
                item = QTableWidgetItem("0")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.confusion_table.setItem(r, c, item)

    # ------------------------------------------------------------------
    # Settings, File Browsers & Helpers
    # ------------------------------------------------------------------

    def _pose_task_path(self) -> Path:
        raw = self.settings_pose_task_edit.text().strip()
        return Path(raw) if raw else (self.models_dir / "pose_landmarker_heavy.task")

    def _selected_pose_backend(self) -> str:
        if hasattr(self, "studio_workspace") and hasattr(self.studio_workspace, "pose_backend_combo"):
            val = self.studio_workspace.pose_backend_combo.currentData()
            if val:
                return str(val)
        return default_pose_backend().value

    def _on_pose_backend_changed(self, backend: str) -> None:
        key = str(backend).strip().lower() or default_pose_backend().value
        combos = []
        if hasattr(self, "studio_workspace") and hasattr(self.studio_workspace, "pose_backend_combo"):
            combos.append(self.studio_workspace.pose_backend_combo)
        if hasattr(self, "settings_pose_backend_combo"):
            combos.append(self.settings_pose_backend_combo)
        for combo in combos:
            idx = combo.findData(key)
            if idx >= 0 and combo.currentIndex() != idx:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        self.refresh_status_badges()

    def _checkpoint_path(self) -> Path:
        raw = self.settings_lstm_ckpt_edit.text().strip()
        return Path(raw) if raw else (self.models_dir / "dance_lstm.pt")

    def _resolved_blender_executable(self) -> Path | None:
        raw = self.settings_blender_edit.text().strip()
        preferred = Path(raw) if raw else None
        return find_blender_executable(preferred)

    def _target_character_path(self) -> Path | None:
        raw = self.settings_character_edit.text().strip()
        if not raw:
            return None
        path = Path(raw)
        return path if path.is_file() else None

    @staticmethod
    def _preferred_torch_device() -> str:
        return "auto"

    def _apply_settings(self) -> None:
        self.train_ckpt_edit.setText(str(self._checkpoint_path()))
        char_path = self._target_character_path()
        if char_path is None:
            self.studio_workspace.viewer_3d.set_custom_mesh_path(None)
            self.custom_mesh_label.setText("Viewport Character: Built-in Moroccan Dancer Rig")
        elif char_path.suffix.lower() in {".glb", ".gltf", ".mesh"}:
            if self.studio_workspace.viewer_3d.set_custom_mesh_path(char_path):
                self.custom_mesh_label.setText(f"Viewport Mesh: {char_path.name}")
        self.refresh_status_badges()
        blender_exe = self._resolved_blender_executable()
        msg = (
            f"engine={self._selected_pose_backend()}, pose={self._pose_task_path().name}, "
            f"ckpt={self._checkpoint_path().name}, blender={'found' if blender_exe else 'not found'}"
        )
        self.log(f"Settings applied ({msg}).", "SUCCESS")
        self._notify("Settings Applied", msg, "success")

    def _on_load_custom_mesh_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Custom QtQuick3D Character Mesh",
            str(self.models_dir),
            "3D Viewport Mesh (*.glb *.gltf *.mesh);;All Files (*)",
        )
        if not file_path:
            return
        mesh_path = Path(file_path)
        if self.studio_workspace.viewer_3d.set_custom_mesh_path(mesh_path):
            self.custom_mesh_label.setText(f"Viewport Mesh: {mesh_path.name}")
            self.settings_character_edit.setText(str(mesh_path))
            self.log(f"Loaded custom 3D viewport mesh: {mesh_path}", "SUCCESS")
            self._notify("Custom 3D Mesh Loaded", mesh_path.name, "success")

    def _on_reset_custom_mesh_clicked(self) -> None:
        self.studio_workspace.viewer_3d.set_custom_mesh_path(None)
        self.custom_mesh_label.setText("Viewport Character: Built-in Moroccan Dancer Rig")
        current_char = self._target_character_path()
        if current_char is not None and current_char.suffix.lower() in {".glb", ".gltf", ".mesh"}:
            self.settings_character_edit.clear()
        self.log("Reset 3D viewport to built-in Moroccan dancer rig.", "INFO")
        self._notify("3D Viewport Reset", "Restored built-in Moroccan dancer rig", "info")

    def _auto_detect_blender(self) -> None:
        found = find_blender_executable()
        if found is not None:
            self.settings_blender_edit.setText(str(found))
            self.log(f"Detected Blender executable: {found}", "SUCCESS")
            self._notify("Blender Detected", str(found), "success")
        else:
            self.log("Blender executable could not be auto-detected on this system.", "WARNING")
            self._notify(
                "Blender Not Found",
                "Use Browse to select blender.exe manually",
                "warning",
            )

    def _browse_directory(self, line_edit: QLineEdit, title: str) -> None:
        chosen = QFileDialog.getExistingDirectory(self, title, line_edit.text() or str(self.workspace_root))
        if chosen:
            line_edit.setText(chosen)

    def _browse_open_file(self, line_edit: QLineEdit, title: str, file_filter: str) -> None:
        start_dir = line_edit.text() or str(self.workspace_root)
        chosen, _ = QFileDialog.getOpenFileName(self, title, start_dir, file_filter)
        if chosen:
            line_edit.setText(chosen)

    def _browse_save_file(self, line_edit: QLineEdit, title: str, file_filter: str) -> None:
        start_dir = line_edit.text() or str(self.models_dir)
        chosen, _ = QFileDialog.getSaveFileName(self, title, start_dir, file_filter)
        if chosen:
            line_edit.setText(chosen)

    def _on_playback_speed_changed(self) -> None:
        speed = float(self.playback_speed_combo.currentData())
        self.studio_workspace.viewer_3d.set_playback_speed(speed)

    def _sync_3d_model_camera_buttons(self, preset_key: str) -> None:
        for key, btn in self._model_camera_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == preset_key)
            btn.blockSignals(False)

    def _sync_3d_model_smoothing_slider(self, percent: int) -> None:
        self.model_smoothing_label.setText(f"{percent}%")
        if self.model_smoothing_slider.value() != percent:
            self.model_smoothing_slider.blockSignals(True)
            self.model_smoothing_slider.setValue(percent)
            self.model_smoothing_slider.blockSignals(False)

    def refresh_dataset_counts(self) -> None:
        """Discover class folders dynamically, refresh video counts, and sync UI labels."""
        self._reload_dance_catalog()

        if getattr(self, "_classes_card_badge", None) is not None:
            noun = "Class" if len(self._dance_classes) == 1 else "Classes"
            self._classes_card_badge.set_status(
                f"{len(self._dance_classes)} {noun}",
                variant="accent" if self._dance_classes else "warning",
            )

        while self._class_cards_grid.count():
            item = self._class_cards_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._class_count_labels.clear()
        self._class_count_badges.clear()

        if not self._dance_classes:
            empty_notice = _muted_label(
                f"No dance category subfolders found under {self.raw_videos_dir}. "
                "Create subfolders (ahidous/, gnawa/, reggada/, marakchiya/) and click Refresh Counts.",
                self._class_cards_container,
            )
            empty_notice.setWordWrap(True)
            self._class_cards_grid.addWidget(empty_notice, 0, 0)
        else:
            for idx, dance_key in enumerate(self._dance_classes):
                folder_path = self._class_folders[dance_key]
                display_name = self._display_label(dance_key)
                count = count_videos_in_folder(folder_path)
                subcard = create_card(
                    title=display_name,
                    subtitle=f"{folder_path.name}/ | key: {dance_key}",
                    badge_text="Ready" if count > 0 else "Empty",
                    badge_variant="success" if count > 0 else "neutral",
                    parent=self._class_cards_container,
                )
                row_layout = QHBoxLayout()
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(8)
                value_label = QLabel(f"{count} videos", subcard)
                value_label.setObjectName("MetricValue")
                edit_btn = TransparentPushButton(FluentIcon.EDIT, "Edit Label", subcard)
                edit_btn.setToolTip(f"Customize display name for '{dance_key}' in labels.json")
                edit_btn.clicked.connect(
                    lambda _checked=False, key=dance_key: self._edit_category_display_label(key)
                )
                row_layout.addWidget(value_label)
                row_layout.addStretch(1)
                row_layout.addWidget(edit_btn)
                subcard.body_layout.addLayout(row_layout)

                badge = getattr(subcard, "badge", None) or subcard.findChild(StatusBadge)
                if badge is None:
                    badge = create_badge(
                        "Ready" if count > 0 else "Empty",
                        variant="success" if count > 0 else "neutral",
                        parent=subcard,
                    )
                    subcard.body_layout.addWidget(badge, 0, Qt.AlignmentFlag.AlignLeft)

                self._class_count_labels[dance_key] = value_label
                self._class_count_badges[dance_key] = badge
                self._class_cards_grid.addWidget(subcard, idx // 3, idx % 3)

        prev_selected = self.ds_label_combo.currentData()
        self.ds_label_combo.blockSignals(True)
        self.ds_label_combo.clear()
        if self._dance_classes:
            for dance_key in self._dance_classes:
                self.ds_label_combo.addItem(self._display_label(dance_key), userData=dance_key)
            if prev_selected is not None:
                restore_idx = self.ds_label_combo.findData(prev_selected)
                if restore_idx >= 0:
                    self.ds_label_combo.setCurrentIndex(restore_idx)
        else:
            self.ds_label_combo.addItem("No categories found", userData=None)
        self.ds_label_combo.blockSignals(False)

        self.studio_workspace.set_dance_catalog(self._dance_classes, self._label_names)
        is_training = self._training_worker is not None and self._training_worker.isRunning()
        if not is_training and self.epoch_table.rowCount() == 0:
            self._configure_confusion_matrix(self._dance_classes, self._label_names)

        csv_total = count_extracted_csvs(self.extracted_csv_dir)
        self.csv_count_badge.set_status(
            f"{csv_total} CSVs Extracted",
            variant="success" if csv_total > 0 else "neutral",
        )

    def _edit_category_display_label(self, class_key: str) -> None:
        """Edit and persist a category's human-readable label in labels.json without renaming folders."""
        current_label = self._display_label(class_key)
        folder_name = self._class_folders.get(class_key, self.raw_videos_dir / class_key).name
        new_text, accepted = QInputDialog.getText(
            self,
            f"{APP_NAME} — Edit Category Label",
            (
                f"Display name for folder '{folder_name}/' (internal key: '{class_key}'):\n"
                "Leave empty to revert to automatic title formatting."
            ),
            QLineEdit.EchoMode.Normal,
            current_label,
        )
        if not accepted:
            return

        cleaned = new_text.strip()
        mapping = load_label_mapping(self.raw_videos_dir)
        if cleaned:
            mapping[class_key] = cleaned
        else:
            mapping.pop(class_key, None)
        labels_file = save_label_mapping(mapping, self.raw_videos_dir)
        resolved = self._display_label(class_key, {class_key: cleaned} if cleaned else None)
        self.log(
            f"Updated display label for '{class_key}' -> '{resolved}' ({labels_file}).",
            "SUCCESS",
        )
        self._notify("Category Label Saved", f"{class_key} -> {resolved}", "success")
        self.refresh_dataset_counts()

    def _toggle_logs_from_sidebar(self) -> None:
        self.log_drawer.toggle_expanded()

    def _on_stepper_clicked(self, stage_idx: int) -> None:
        self.switch_section(0)
        self.log(f"Selected pipeline stage: {PIPELINE_STAGES[stage_idx]}", "INFO")

    def switch_section(self, index: int) -> None:
        """Switch active Fluent sub-interface cleanly."""
        if not 0 <= index < len(self._pages):
            return
        self.switchTo(self._pages[index])

    def refresh_status_badges(self) -> None:
        """Refresh pipeline header compute device, LSTM checkpoint, and pose model badges."""
        device_text, device_variant = detect_compute_device()
        self.device_badge.set_status(device_text, variant=device_variant)

        model_text, model_variant = detect_model_status(self.models_dir, self._checkpoint_path())
        self.model_badge.set_status(model_text, variant=model_variant)

        pose_text, pose_variant = detect_pose_task_status(
            self._pose_task_path(),
            self._selected_pose_backend(),
        )
        self.pose_badge.set_status(pose_text, variant=pose_variant)

    def log(self, message: str, level: str = "INFO") -> None:
        """Thread-safe logging helper usable from GUI or background worker threads."""
        self.log_requested.emit(message, level)

    def _emit_startup_logs(self) -> None:
        device_text, _ = detect_compute_device()
        model_text, _ = detect_model_status(self.models_dir, self._checkpoint_path())
        pose_text, _ = detect_pose_task_status(self._pose_task_path(), self._selected_pose_backend())
        is_3d = self.studio_workspace.viewer_3d.is_3d_ready()
        self.log(f"{APP_NAME} Moroccan Dark Studio UI initialized.", "SUCCESS")
        self.log(f"Workspace root: {self.workspace_root}", "INFO")
        self.log(
            f"Compute runtime: {device_text} | Pose: {pose_text} | Model: {model_text} | Quick3D ready: {is_3d}",
            "INFO",
        )

    def _sync_titlebar_insets(self) -> None:
        """Keep titleBar and top-right window controls inset and unclipped in normal and maximized states."""
        if not hasattr(self, "titleBar") or self.titleBar is None:
            return
        cr = self.contentsRect()
        nav_offset = 46
        left = cr.left() + nav_offset
        width = max(0, cr.width() - nav_offset)
        self.titleBar.move(left, cr.top())
        self.titleBar.resize(width, self.titleBar.height())

        is_max = self.isMaximized() or self.isFullScreen()
        top_margin = 10 if is_max else 8
        bottom_margin = 6
        right_margin = 24 if is_max else 20

        btn_layout = getattr(self.titleBar, "buttonLayout", None)
        if btn_layout is not None:
            btn_layout.setSpacing(4)
            btn_layout.setContentsMargins(0, top_margin, right_margin, bottom_margin)
            btn_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self._sync_titlebar_insets()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._sync_titlebar_insets()

    def _background_workers(self) -> tuple[tuple[str, Any], ...]:
        """Return labeled references for all managed background QThread workers."""
        return (
            ("Video Pose Extraction & Dance Analysis", self._studio_worker),
            ("Dataset Pose Extraction", self._extraction_worker),
            ("Dancer Detection", self._detection_worker),
            ("Studio Dancer Detection", self._studio_detection_worker),
            ("LSTM Model Training", self._training_worker),
            ("CSV Pose Loading", self._csv_load_worker),
            ("BVH Motion Export", self._bvh_worker),
            ("Blender / Unity FBX Export", self._blender_worker),
        )

    def _get_active_tasks(self) -> list[str]:
        """Return human-readable names of any currently running background worker threads."""
        return [
            label
            for label, worker in self._background_workers()
            if worker is not None and worker.isRunning()
        ]

    def closeEvent(self, event: QCloseEvent) -> None:
        """Confirm exit (task-aware), cleanly stop running QThread workers, and release OpenCV handles."""
        if self._exit_dialog_open:
            event.ignore()
            return

        if not self._confirmed_exit:
            active_tasks = self._get_active_tasks()
            if active_tasks:
                title = "Task in Progress — Confirm Exit"
                body = (
                    f"Currently running: {', '.join(active_tasks)}.\n\n"
                    "If you exit now, the task will be unfinished and its progress will not be saved. "
                    "Are you sure you want to exit?"
                )
                dialog = MessageBox(title, body, self)
                dialog.yesButton.setText("Exit Anyway")
                dialog.cancelButton.setText("Keep Running")
            else:
                dialog = MessageBox(
                    "Exit Moroccan Dance AI?",
                    "Are you sure you want to close the application?",
                    self,
                )
                dialog.yesButton.setText("Exit")
                dialog.cancelButton.setText("Cancel")

            self._exit_dialog_open = True
            try:
                confirmed = bool(dialog.exec())
            finally:
                self._exit_dialog_open = False

            if not confirmed:
                event.ignore()
                return
            self._confirmed_exit = True

        for _label, worker in self._background_workers():
            if worker is not None and worker.isRunning():
                if hasattr(worker, "cancel"):
                    worker.cancel()
                worker.requestInterruption()
                worker.quit()
                worker.wait(2000)

        self.studio_workspace.video_canvas.release_capture()
        event.accept()
        super().closeEvent(event)
