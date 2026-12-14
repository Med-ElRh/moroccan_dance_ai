"""Main desktop window and full 3-stage pipeline UI wiring for Moroccan Dance AI."""

from __future__ import annotations

from datetime import datetime
from html import escape
import math
from pathlib import Path
from typing import Any, NamedTuple, Sequence

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QCloseEvent, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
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

PROCEDURAL_DEMO_CLASSES: tuple[str, ...] = ("ahidous", "gnawa", "reggada")
from core.blender_retarget import (
    BlenderLaunchConfig,
    find_blender_executable,
    launch_blender_retarget,
)
from core.bvh_exporter import BVHExportConfig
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
    TrackedPerson,
    TrackingMode,
)
from ui.theme import (
    CardWidget,
    Palette,
    StatusBadge,
    create_badge,
    create_card,
    create_section_header,
    repolish,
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

VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})
PIPELINE_STAGES: tuple[str, ...] = (
    "1. Video",
    "2. Detection",
    "3. Recognition",
    "4. 3D Animation",
)


class NavSection(NamedTuple):
    """Metadata describing a sidebar navigation page."""

    nav_label: str
    subtitle: str


NAV_SECTIONS: tuple[NavSection, ...] = (
    NavSection(
        nav_label="Home / Studio",
        subtitle="Home / Studio — Dual 2D Pose Preview, Dance Recognition & Live 3D Replay",
    ),
    NavSection(
        nav_label="Dance Analysis",
        subtitle="Dance Analysis — Pose Normalization, LSTM Training & Confusion Matrix",
    ),
    NavSection(
        nav_label="3D Model",
        subtitle="3D Model — 13-Joint Rig, BVH Export, Blender 5.3.0 & Unity 6.6 Pipeline",
    ),
    NavSection(
        nav_label="Dataset",
        subtitle="Dataset — Raw Moroccan Dance Videos, Tracking & 3D Landmark Extraction",
    ),
    NavSection(
        nav_label="Settings",
        subtitle="Settings — Model Checkpoints, Blender 5.3.0 & Target Character Configuration",
    ),
)

LOG_LEVEL_COLORS: dict[str, str] = {
    "INFO": Palette.ACCENT,
    "SUCCESS": Palette.SUCCESS,
    "WARN": Palette.WARNING,
    "WARNING": Palette.WARNING,
    "ERROR": Palette.ERROR,
}


def detect_compute_device() -> tuple[str, str]:
    """Detect whether PyTorch CUDA acceleration is available without failing if absent."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return ("CPU Mode", "warning")

    try:
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return (f"CUDA: {gpu_name}", "success")
    except Exception:
        pass
    return ("CPU Mode", "warning")


def detect_model_status(models_dir: Path, preferred_ckpt: Path | None = None) -> tuple[str, str]:
    """Check whether a trained LSTM checkpoint exists under models/ or preferred path."""
    if preferred_ckpt is not None and preferred_ckpt.is_file():
        return (f"LSTM Ready ({preferred_ckpt.name})", "success")
    if models_dir.is_dir():
        checkpoints = [*models_dir.glob("*.pt"), *models_dir.glob("*.pth")]
        if checkpoints:
            return (f"LSTM Ready ({checkpoints[0].name})", "success")
    return ("No Model", "warning")


def detect_pose_task_status(pose_task_path: Path) -> tuple[str, str]:
    """Check whether MediaPipe's pose_landmarker_heavy.task asset is present."""
    if pose_task_path.is_file():
        return ("Pose Model Ready", "success")
    return ("Pose Task Missing", "neutral")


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


class PipelineStepper(QFrame):
    """Top 4-stage visual workflow stepper: 1. Video -> 2. Detection -> 3. Recognition -> 4. 3D Animation."""

    stage_clicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PipelineStepper")
        self.setFixedHeight(46)
        self._active_stage: int = 0
        self._pills: list[QPushButton] = []

        layout = QHBoxLayout(self)
        layout.setContentsMargins(22, 6, 22, 6)
        layout.setSpacing(6)

        prefix = QLabel("PIPELINE", self)
        prefix.setStyleSheet(
            f"color: {Palette.TEXT_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 1px; margin-right: 6px;"
        )
        layout.addWidget(prefix)

        for idx, stage_label in enumerate(PIPELINE_STAGES):
            pill = QPushButton(stage_label, self)
            pill.setObjectName("StepPill")
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            pill.clicked.connect(lambda _checked=False, stage=idx: self._on_pill_clicked(stage))
            layout.addWidget(pill)
            self._pills.append(pill)

            if idx < len(PIPELINE_STAGES) - 1:
                arrow = QLabel("→", self)
                arrow.setObjectName("StepArrow")
                layout.addWidget(arrow)

        layout.addStretch(1)

        self.stage_hint = create_badge(
            "Stage 1 of 4",
            variant="accent",
            parent=self,
            show_dot=False,
        )
        layout.addWidget(self.stage_hint)
        self.set_active_stage(0)

    def _on_pill_clicked(self, stage_idx: int) -> None:
        self.set_active_stage(stage_idx)
        self.stage_clicked.emit(stage_idx)

    def set_active_stage(self, stage_idx: int) -> None:
        """Update visual completed/active/pending states across the 4 pipeline pills."""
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
            variant="success" if clamped == len(self._pills) - 1 else "accent",
            show_dot=False,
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
        header.setFixedHeight(34)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(14, 4, 14, 4)
        header_layout.setSpacing(10)

        self.toggle_btn = QPushButton("▼", header)
        self.toggle_btn.setProperty("variant", "ghost")
        self.toggle_btn.setFixedSize(28, 24)
        self.toggle_btn.setToolTip("Collapse or expand activity log drawer")
        self.toggle_btn.clicked.connect(self.toggle_expanded)
        header_layout.addWidget(self.toggle_btn)

        header_title = QLabel("Activity & Worker Logs", header)
        header_title.setObjectName("LogHeaderTitle")
        header_layout.addWidget(header_title)

        self.count_badge = create_badge("0 entries", variant="neutral", parent=header, show_dot=False)
        header_layout.addWidget(self.count_badge)
        header_layout.addStretch(1)

        self.clear_btn = QPushButton("Clear", header)
        self.clear_btn.setProperty("variant", "ghost")
        self.clear_btn.setFixedHeight(24)
        self.clear_btn.clicked.connect(self.clear_logs)
        header_layout.addWidget(self.clear_btn)

        root_layout.addWidget(header)

        self.console_container = QWidget(self)
        console_layout = QVBoxLayout(self.console_container)
        console_layout.setContentsMargins(14, 0, 14, 10)
        console_layout.setSpacing(0)

        self.console = QPlainTextEdit(self.console_container)
        self.console.setObjectName("LogConsole")
        self.console.setReadOnly(True)
        self.console.setFixedHeight(135)
        self.console.setPlaceholderText("Application events, worker progress, and pipeline diagnostics appear here...")
        console_layout.addWidget(self.console)

        root_layout.addWidget(self.console_container)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self.console_container.setVisible(self._expanded)
        self.toggle_btn.setText("▼" if self._expanded else "▲")

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    def append_log(self, message: str, level: str = "INFO") -> None:
        normalized_level = level.upper().strip() or "INFO"
        level_color = LOG_LEVEL_COLORS.get(normalized_level, Palette.ACCENT)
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
        self.count_badge.set_status(f"{self._entry_count} {noun}", variant="neutral", show_dot=False)

    def clear_logs(self) -> None:
        self.console.clear()
        self._entry_count = 0
        self.count_badge.set_status("0 entries", variant="neutral", show_dot=False)


class VideoPoseCanvas(QFrame):
    """Aspect-preserved 2D video + MediaPipe skeleton preview canvas synchronized with 3D playback."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StageSurface")
        self.setMinimumHeight(320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._live_pixmap: QPixmap | None = None
        self._video_path: Path | None = None
        self._video_cap: Any = None
        self._last_read_idx: int = -1
        self._cached_frame_idx: int = -1
        self._cached_video_pixmap: QPixmap | None = None

        self._landmarks_2d: list[list[tuple[float, float, float, float]] | None] = []
        self._landmarks_3d: Sequence[Sequence[Sequence[float]]] = []
        self._current_idx: int = 0
        self._status_overlay: str = "Import a Moroccan dance video, Load CSV to 3D, or preview a Demo Dance"

    def set_status_overlay(self, text: str) -> None:
        self._status_overlay = text
        self.update()

    def set_live_qimage(self, qimage: QImage) -> None:
        """Display a live annotated frame emitted by a background extraction worker."""
        if qimage.isNull():
            return
        self._live_pixmap = QPixmap.fromImage(qimage)
        self.update()

    def clear(self) -> None:
        self.release_capture()
        self._live_pixmap = None
        self._video_path = None
        self._cached_frame_idx = -1
        self._cached_video_pixmap = None
        self._landmarks_2d = []
        self._landmarks_3d = []
        self._current_idx = 0
        self._status_overlay = "Import a Moroccan dance video, Load CSV to 3D, or preview a Demo Dance"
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
        self._status_overlay = f"Loaded: {self._video_path.name} — Click 'Run Analysis' to extract & classify"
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
        self._cached_frame_idx = -1
        self._cached_video_pixmap = None
        self._video_path = Path(video_path) if video_path is not None else None
        self._landmarks_2d = [list(item) if item is not None else None for item in (landmarks_2d or [])]
        self._landmarks_3d = landmarks_3d
        self._current_idx = 0
        self._status_overlay = source_label
        if self._video_path is not None:
            self._load_video_frame_pixmap(0)
        self.update()

    def set_frame_index(self, frame_idx: int) -> None:
        """Update displayed frame & 2D pose overlay synchronously with 3D timeline scrubbing."""
        self._live_pixmap = None
        self._current_idx = max(0, int(frame_idx))
        if self._video_path is not None:
            self._load_video_frame_pixmap(self._current_idx)
        self.update()

    def _load_video_frame_pixmap(self, frame_idx: int) -> None:
        if self._video_path is None or not self._video_path.is_file():
            return
        if self._cached_frame_idx == frame_idx and self._cached_video_pixmap is not None:
            return
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError:
            return

        if self._video_cap is None:
            cap = cv2.VideoCapture(str(self._video_path))
            if not cap.isOpened():
                cap.release()
                return
            self._video_cap = cap
            self._last_read_idx = -1

        if frame_idx != self._last_read_idx + 1:
            self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame_bgr = self._video_cap.read()
        if not ok or frame_bgr is None:
            return
        self._last_read_idx = frame_idx

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimage = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self._cached_frame_idx = frame_idx
        self._cached_video_pixmap = QPixmap.fromImage(qimage)

    def paintEvent(self, event: Any) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        inner = self.rect().adjusted(6, 6, -6, -6)
        painter.fillRect(inner, QColor(Palette.BG_APP))

        pixmap = self._live_pixmap if self._live_pixmap is not None else self._cached_video_pixmap
        if pixmap is not None and not pixmap.isNull():
            scaled = pixmap.scaled(
                inner.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = inner.x() + (inner.width() - scaled.width()) // 2
            y = inner.y() + (inner.height() - scaled.height()) // 2
            target_rect = QRect(x, y, scaled.width(), scaled.height())
            painter.drawPixmap(target_rect, scaled)

            if self._live_pixmap is None and 0 <= self._current_idx < len(self._landmarks_2d):
                lm_frame = self._landmarks_2d[self._current_idx]
                if lm_frame and len(lm_frame) >= NUM_POSE_LANDMARKS:
                    self._draw_norm_skeleton(painter, target_rect, lm_frame)
            return

        # No video frame pixmap -> draw synthetic/world 3D pose projection if loaded
        if 0 <= self._current_idx < len(self._landmarks_3d):
            self._draw_world_skeleton_projection(painter, inner, self._landmarks_3d[self._current_idx])
            if self._status_overlay:
                painter.setPen(QColor(Palette.TEXT_MUTED))
                painter.drawText(
                    inner.adjusted(10, 8, -10, -8),
                    Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                    self._status_overlay,
                )
            return

        # Empty idle placeholder
        painter.setPen(QColor(Palette.TEXT_MUTED))
        painter.drawText(
            inner.adjusted(20, 20, -20, -20),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self._status_overlay,
        )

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

        bone_pen = QPen(QColor(Palette.ACCENT), 2.2)
        painter.setPen(bone_pen)
        for a, b in POSE_SKELETON_EDGES:
            x1, y1, v1 = pts[a]
            x2, y2, v2 = pts[b]
            if v1 > 0.15 and v2 > 0.15:
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        painter.setBrush(QColor(Palette.SUCCESS))
        painter.setPen(Qt.PenStyle.NoPen)
        for px, py, vis in pts:
            if vis > 0.15:
                painter.drawEllipse(QPointF(px, py), 3.2, 3.2)

    @staticmethod
    def _draw_world_skeleton_projection(
        painter: QPainter,
        bounds: QRect,
        landmarks_33x3: Sequence[Sequence[float]],
    ) -> None:
        if len(landmarks_33x3) < NUM_POSE_LANDMARKS:
            return

        # Subtle stage grid lines
        grid_pen = QPen(QColor(35, 40, 54), 1.0)
        painter.setPen(grid_pen)
        cx = bounds.center().x()
        cy = bounds.center().y() + int(bounds.height() * 0.04)
        scale = min(bounds.width(), bounds.height()) * 0.40
        painter.drawLine(bounds.left() + 24, cy + int(scale * 0.92), bounds.right() - 24, cy + int(scale * 0.92))

        pts_2d: list[QPointF] = []
        for lm in landmarks_33x3[:NUM_POSE_LANDMARKS]:
            x = float(lm[0]) if math.isfinite(float(lm[0])) else 0.0
            y = float(lm[1]) if math.isfinite(float(lm[1])) else 0.0
            pts_2d.append(QPointF(cx + x * scale, cy + y * scale))

        painter.setPen(QPen(QColor(Palette.ACCENT), 2.6))
        for a, b in POSE_SKELETON_EDGES:
            painter.drawLine(pts_2d[a], pts_2d[b])

        painter.setBrush(QColor(Palette.SUCCESS))
        painter.setPen(Qt.PenStyle.NoPen)
        for pt in pts_2d:
            painter.drawEllipse(pt, 3.6, 3.6)


class StudioView(QWidget):
    """Home / Studio workspace: 2D Pose Preview + Live 3D Character Viewport + Classification Strip."""

    stage_clicked = Signal(int)  # noqa: unused placeholder kept clean
    stage_changed = Signal(int)
    log_message = Signal(str, str)
    import_video_clicked = Signal()
    load_csv_clicked = Signal()
    detect_dancers_clicked = Signal()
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
        self._total_frames: int = 0
        self._fps: float = 30.0
        self._classes: tuple[str, ...] = tuple(classes)
        self._label_names: dict[str, str] = dict(label_names or {})
        self._class_bars: dict[str, QProgressBar] = {}
        self._class_pct_labels: dict[str, QLabel] = {}
        self._class_name_labels: dict[str, QLabel] = {}
        self._bars_widget: QWidget | None = None
        self._bars_layout: QGridLayout | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(12)

        # Top Studio Action Bar (2 compact rows: Source/Demo controls + Tracking/Analysis actions)
        toolbar_card = QFrame(self)
        toolbar_card.setObjectName("CardWidget")
        tb_root = QVBoxLayout(toolbar_card)
        tb_root.setContentsMargins(14, 10, 14, 10)
        tb_root.setSpacing(8)

        source_row = QHBoxLayout()
        source_row.setContentsMargins(0, 0, 0, 0)
        source_row.setSpacing(10)

        self.import_btn = QPushButton("Import Video", toolbar_card)
        self.import_btn.setProperty("variant", "secondary")
        self.import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_btn.clicked.connect(self.import_video_clicked.emit)
        source_row.addWidget(self.import_btn)

        self.load_csv_btn = QPushButton("Load CSV to 3D", toolbar_card)
        self.load_csv_btn.setProperty("variant", "secondary")
        self.load_csv_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.load_csv_btn.setToolTip("Load an exported pose CSV from data/extracted_csv/ directly into the 3D viewport")
        self.load_csv_btn.clicked.connect(self.load_csv_clicked.emit)
        source_row.addWidget(self.load_csv_btn)

        self.video_badge = create_badge("No Video Loaded", variant="neutral", parent=toolbar_card)
        source_row.addWidget(self.video_badge)

        source_row.addStretch(1)

        self.demo_combo = QComboBox(toolbar_card)
        for cls_name in PROCEDURAL_DEMO_CLASSES:
            display = get_display_label(cls_name, self._label_names)
            self.demo_combo.addItem(f"{display} Demo", cls_name)
        source_row.addWidget(self.demo_combo)

        self.load_demo_btn = QPushButton("Preview Demo 3D", toolbar_card)
        self.load_demo_btn.setProperty("variant", "ghost")
        self.load_demo_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.load_demo_btn.clicked.connect(
            lambda: self.load_demo_clicked.emit(str(self.demo_combo.currentData()))
        )
        source_row.addWidget(self.load_demo_btn)
        tb_root.addLayout(source_row)

        track_row = QHBoxLayout()
        track_row.setContentsMargins(0, 0, 0, 0)
        track_row.setSpacing(10)

        track_row.addWidget(QLabel("Tracking:", toolbar_card))
        self.tracking_mode_combo = QComboBox(toolbar_card)
        self.tracking_mode_combo.addItem("Single Dancer", TrackingMode.SINGLE_DANCER.value)
        self.tracking_mode_combo.addItem("Multi-Dancer Tracking", TrackingMode.MULTI_DANCER.value)
        self.tracking_mode_combo.currentIndexChanged.connect(self._on_tracking_mode_changed)
        track_row.addWidget(self.tracking_mode_combo)

        self.detect_dancers_btn = QPushButton("Detect Dancers", toolbar_card)
        self.detect_dancers_btn.setProperty("variant", "secondary")
        self.detect_dancers_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.detect_dancers_btn.setEnabled(False)
        self.detect_dancers_btn.setToolTip("Detect people in the loaded video and populate ByteTrack IDs")
        self.detect_dancers_btn.clicked.connect(self.detect_dancers_clicked.emit)
        track_row.addWidget(self.detect_dancers_btn)

        self.detected_dancers_combo = QComboBox(toolbar_card)
        self.detected_dancers_combo.addItem("Auto (Highest Conf)", None)
        self.detected_dancers_combo.setMinimumWidth(145)
        self.detected_dancers_combo.currentIndexChanged.connect(self._on_detected_dancer_selected)
        track_row.addWidget(self.detected_dancers_combo)

        track_row.addWidget(QLabel("Track ID:", toolbar_card))
        self.track_id_spin = QSpinBox(toolbar_card)
        self.track_id_spin.setRange(0, 999)
        self.track_id_spin.setSpecialValueText("Auto")
        self.track_id_spin.setToolTip("0 = Auto-select highest confidence person; >0 = specific ByteTrack ID")
        self.track_id_spin.setEnabled(False)
        track_row.addWidget(self.track_id_spin)

        track_row.addStretch(1)

        self.run_analysis_btn = QPushButton("Run Analysis", toolbar_card)
        self.run_analysis_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.run_analysis_btn.setEnabled(False)
        self.run_analysis_btn.clicked.connect(self.run_analysis_clicked.emit)
        track_row.addWidget(self.run_analysis_btn)

        self.cancel_btn = QPushButton("Cancel", toolbar_card)
        self.cancel_btn.setProperty("variant", "ghost")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_analysis_clicked.emit)
        track_row.addWidget(self.cancel_btn)

        tb_root.addLayout(track_row)
        root.addWidget(toolbar_card)

        # Dual Studio Stage: Left (2D Video + Pose Overlay) & Right (Live 3D Character)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(8)
        splitter.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        left_card = create_card(
            title="Input Video & 2D Pose Stage",
            subtitle="Aspect-preserved video frame with synchronized MediaPipe 33-landmark skeleton overlay",
            badge_text="2D Pose Stage",
            badge_variant="accent",
            parent=splitter,
        )
        self.video_canvas = VideoPoseCanvas(left_card)
        left_card.body_layout.addWidget(self.video_canvas, 1)

        # Shared timeline scrubber & play/pause bar
        playback_row = QHBoxLayout()
        playback_row.setContentsMargins(0, 4, 0, 0)
        playback_row.setSpacing(8)

        self.play_btn = QPushButton("Play", left_card)
        self.play_btn.setProperty("variant", "secondary")
        self.play_btn.setFixedWidth(84)
        self.play_btn.setEnabled(False)
        playback_row.addWidget(self.play_btn)

        self.timeline_slider = QSlider(Qt.Orientation.Horizontal, left_card)
        self.timeline_slider.setRange(0, 0)
        self.timeline_slider.setEnabled(False)
        playback_row.addWidget(self.timeline_slider, 1)

        self.time_readout = QLabel("00:00.0 / 00:00.0  •  Frame 0/0", left_card)
        self.time_readout.setObjectName("MutedText")
        playback_row.addWidget(self.time_readout)

        left_card.body_layout.addLayout(playback_row)

        right_card = create_card(
            title="Live 3D Character Viewport",
            subtitle="QtQuick3D 13-joint Moroccan dancer rig • Orbit, zoom & camera presets",
            badge_text="QtQuick3D",
            badge_variant="crimson",
            parent=splitter,
        )
        self.viewer_3d = CharacterViewer3D(parent=right_card)
        right_card.body_layout.addWidget(self.viewer_3d, 1)

        smoothing_row = QHBoxLayout()
        smoothing_row.setContentsMargins(0, 4, 0, 0)
        smoothing_row.setSpacing(8)
        smoothing_lbl = QLabel("Smoothing:", right_card)
        self.smoothing_slider = QSlider(Qt.Orientation.Horizontal, right_card)
        self.smoothing_slider.setRange(0, 100)
        self.smoothing_slider.setValue(DEFAULT_SMOOTHING_PERCENT)
        self.smoothing_slider.setToolTip(
            "0% = Unsmoothed raw per-frame motion • 100% = Full temporal smoothing"
        )
        self.smoothing_value_label = QLabel(f"{DEFAULT_SMOOTHING_PERCENT}%", right_card)
        self.smoothing_value_label.setObjectName("MutedText")
        self.smoothing_value_label.setFixedWidth(42)
        self.smoothing_value_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        smoothing_row.addWidget(smoothing_lbl)
        smoothing_row.addWidget(self.smoothing_slider, 1)
        smoothing_row.addWidget(self.smoothing_value_label)
        right_card.body_layout.addLayout(smoothing_row)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setSizes([640, 680])
        root.addWidget(splitter, 1)

        # Bottom Strip: Prediction summary, class probabilities, movement pills, & 3D Export actions
        summary_card = QFrame(self)
        summary_card.setObjectName("CardWidget")
        sum_layout = QVBoxLayout(summary_card)
        sum_layout.setContentsMargins(14, 10, 14, 10)
        sum_layout.setSpacing(8)

        top_sum = QHBoxLayout()
        top_sum.setSpacing(12)

        pred_col = QVBoxLayout()
        pred_col.setSpacing(4)
        pred_header = QLabel("DETECTED DANCE", summary_card)
        pred_header.setStyleSheet(
            f"color: {Palette.TEXT_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;"
        )
        pred_col.addWidget(pred_header)

        pred_row = QHBoxLayout()
        pred_row.setSpacing(8)
        self.detected_dance_badge = create_badge("Idle / Ready", variant="neutral", parent=summary_card)
        self.confidence_label = QLabel("—", summary_card)
        self.confidence_label.setObjectName("MetricValue")
        pred_row.addWidget(self.detected_dance_badge)
        pred_row.addWidget(self.confidence_label)
        pred_col.addLayout(pred_row)
        top_sum.addLayout(pred_col)

        # Per-class probability bars (dynamically rebuilt per catalog / checkpoint)
        self._bars_widget = QWidget(summary_card)
        self._bars_layout = QGridLayout(self._bars_widget)
        self._bars_layout.setContentsMargins(8, 0, 8, 0)
        self._bars_layout.setHorizontalSpacing(10)
        self._bars_layout.setVerticalSpacing(4)
        self._rebuild_probability_bars(self._classes, self._label_names)

        top_sum.addWidget(self._bars_widget, 1)

        # Movement pills + Export buttons
        right_actions = QVBoxLayout()
        right_actions.setSpacing(6)

        self.pills_row = QHBoxLayout()
        self.pills_row.setSpacing(6)
        self._movement_container = QWidget(summary_card)
        self._movement_container.setLayout(self.pills_row)
        right_actions.addWidget(self._movement_container, 0, Qt.AlignmentFlag.AlignRight)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.reset_btn = QPushButton("Reset", summary_card)
        self.reset_btn.setProperty("variant", "ghost")
        self.reset_btn.clicked.connect(self.reset_studio_clicked.emit)

        self.export_bvh_btn = QPushButton("Export Animation (.BVH)", summary_card)
        self.export_bvh_btn.setProperty("variant", "secondary")
        self.export_bvh_btn.setEnabled(False)
        self.export_bvh_btn.clicked.connect(self.export_bvh_clicked.emit)

        self.open_blender_btn = QPushButton("Open in Blender 5.3.0", summary_card)
        self.open_blender_btn.setEnabled(False)
        self.open_blender_btn.clicked.connect(self.open_blender_clicked.emit)

        btn_row.addWidget(self.reset_btn)
        btn_row.addWidget(self.export_bvh_btn)
        btn_row.addWidget(self.open_blender_btn)
        right_actions.addLayout(btn_row)

        top_sum.addLayout(right_actions)
        sum_layout.addLayout(top_sum)

        # Inline Studio worker progress bar
        prog_row = QHBoxLayout()
        prog_row.setSpacing(10)
        self.progress_bar = QProgressBar(summary_card)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(12)
        self.progress_label = QLabel(
            "Ready — Import a video, Load CSV to 3D, or preview a Demo 3D dance.",
            summary_card,
        )
        self.progress_label.setObjectName("MutedText")
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.progress_label)
        sum_layout.addLayout(prog_row)

        root.addWidget(summary_card)

        # Wire synchronized 2D <-> 3D playback & live smoothing controls
        self.play_btn.clicked.connect(self.viewer_3d.toggle_playback)
        self.timeline_slider.valueChanged.connect(self.viewer_3d.seek_frame)
        self.smoothing_slider.valueChanged.connect(self.viewer_3d.set_smoothing_percent)
        self.viewer_3d.smoothing_changed.connect(self._on_viewer_smoothing_changed)
        self.viewer_3d.frame_changed.connect(self._on_viewer_frame_changed)
        self.viewer_3d.playback_state_changed.connect(self._on_viewer_playback_changed)
        self.viewer_3d.status_message.connect(self.log_message.emit)
        self.set_movement_tags(("Awaiting Video", "Idle Stance"))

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
        self.detected_dancers_combo.addItem("Auto (Highest Conf)", None)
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
            f"{_format_seconds(cur_t)} / {_format_seconds(tot_t)}  •  Frame {display_frame}/{total_frames}"
        )

    def _on_viewer_playback_changed(self, is_playing: bool) -> None:
        self.play_btn.setText("Pause" if is_playing else "Play")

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
            badge = create_badge(tag, variant=variant, parent=self._movement_container, show_dot=False)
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
            empty_lbl = QLabel("No dance categories discovered", self._bars_widget)
            empty_lbl.setObjectName("MutedText")
            self._bars_layout.addWidget(empty_lbl, 0, 0)
            return

        for idx, cls_name in enumerate(classes):
            display = get_display_label(cls_name, effective_labels)
            lbl = QLabel(display, self._bars_widget)
            lbl.setMinimumWidth(96)
            bar = QProgressBar(self._bars_widget)
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(10)
            pct_lbl = QLabel("0.0%", self._bars_widget)
            pct_lbl.setObjectName("MutedText")
            pct_lbl.setMinimumWidth(46)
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
        self.time_readout.setText("00:00.0 / 00:00.0  •  Frame 0/0")
        self.progress_bar.setValue(0)
        self.progress_label.setText(
            "Ready — Import a video, Load CSV to 3D, or preview a Demo 3D dance."
        )
        self.set_classification_summary(
            "Idle / Ready",
            "neutral",
            "—",
            {c: 0.0 for c in self._classes},
            ("Awaiting Video", "Idle Stance"),
            label_names=self._label_names,
        )
        self.stage_changed.emit(0)


class MainWindow(QMainWindow):
    """Primary desktop window with 5-tab sidebar, 4-stage pipeline stepper, 3D Studio, and log drawer."""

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

        self.setWindowTitle(APP_NAME)
        self.resize(1440, 920)
        self.setMinimumSize(1120, 740)

        self.nav_buttons: list[QPushButton] = []
        self._model_camera_buttons: dict[str, QPushButton] = {}
        self._class_folders: dict[str, Path] = {}
        self._dance_classes: tuple[str, ...] = ()
        self._label_names: dict[str, str] = {}
        self._reload_dance_catalog()

        self._build_ui()
        self.log_requested.connect(self.log_drawer.append_log)
        self.studio_workspace.stage_changed.connect(self.pipeline_stepper.set_active_stage)
        self.studio_workspace.log_message.connect(self.log)
        self.pipeline_stepper.stage_clicked.connect(self._on_stepper_clicked)

        # Collapse console by default so Live 3D Studio gets maximum space
        self.log_drawer.set_expanded(False)

        self.refresh_status_badges()
        self.refresh_dataset_counts()
        self.switch_section(0)
        self._emit_startup_logs()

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

    def _build_ui(self) -> None:
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)

        root_layout = QHBoxLayout(central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._build_sidebar())

        right_column = QWidget(central_widget)
        right_layout = QVBoxLayout(right_column)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        right_layout.addWidget(self._build_top_bar())
        self.pipeline_stepper = PipelineStepper(right_column)
        right_layout.addWidget(self.pipeline_stepper)

        self.page_stack = QStackedWidget(right_column)
        self.page_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.studio_workspace = StudioView(
            self.page_stack,
            classes=self._dance_classes,
            label_names=self._label_names,
        )
        self._wire_studio_signals()

        self.page_stack.addWidget(self.studio_workspace)  # 0: Home / Studio
        self.page_stack.addWidget(self._wrap_scroll_page(self._build_analysis_page()))  # 1: Dance Analysis
        self.page_stack.addWidget(self._wrap_scroll_page(self._build_3d_model_page()))  # 2: 3D Model
        self.page_stack.addWidget(self._wrap_scroll_page(self._build_dataset_page()))  # 3: Dataset
        self.page_stack.addWidget(self._wrap_scroll_page(self._build_settings_page()))  # 4: Settings
        right_layout.addWidget(self.page_stack, 1)

        self.log_drawer = LogDrawer(right_column)
        right_layout.addWidget(self.log_drawer)
        root_layout.addWidget(right_column, 1)

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame(self)
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(232)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(0, 0, 0, 14)
        layout.setSpacing(4)

        brand_container = QWidget(sidebar)
        brand_layout = QHBoxLayout(brand_container)
        brand_layout.setContentsMargins(16, 18, 16, 14)
        brand_layout.setSpacing(12)

        emblem = QFrame(brand_container)
        emblem.setObjectName("BrandBadge")
        emblem.setFixedSize(38, 38)
        emblem_layout = QVBoxLayout(emblem)
        emblem_layout.setContentsMargins(0, 0, 0, 0)
        emblem_label = QLabel("MD", emblem)
        emblem_label.setObjectName("BrandIconLabel")
        emblem_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        emblem_layout.addWidget(emblem_label)
        brand_layout.addWidget(emblem)

        brand_text_col = QVBoxLayout()
        brand_text_col.setContentsMargins(0, 0, 0, 0)
        brand_text_col.setSpacing(2)
        brand_title = QLabel(APP_NAME, brand_container)
        brand_title.setObjectName("BrandTitle")
        brand_text_col.addWidget(brand_title)
        brand_subtitle = QLabel("3D Motion & LSTM Studio", brand_container)
        brand_subtitle.setObjectName("BrandSubtitle")
        brand_text_col.addWidget(brand_subtitle)

        brand_layout.addLayout(brand_text_col, 1)
        layout.addWidget(brand_container)

        top_divider = QFrame(sidebar)
        top_divider.setObjectName("HorizontalDivider")
        layout.addWidget(top_divider)

        nav_heading = QLabel("WORKSPACE", sidebar)
        nav_heading.setObjectName("SidebarSectionLabel")
        layout.addWidget(nav_heading)

        for idx, section in enumerate(NAV_SECTIONS):
            btn = QPushButton(section.nav_label, sidebar)
            btn.setObjectName("SidebarNavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, index=idx: self.switch_section(index))
            self.nav_buttons.append(btn)
            layout.addWidget(btn)

        layout.addStretch(1)

        bottom_divider = QFrame(sidebar)
        bottom_divider.setObjectName("HorizontalDivider")
        layout.addWidget(bottom_divider)

        footer = QWidget(sidebar)
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(14, 10, 14, 0)
        footer_layout.setSpacing(8)

        self.sidebar_logs_btn = QPushButton("Toggle Console Logs", footer)
        self.sidebar_logs_btn.setProperty("variant", "ghost")
        self.sidebar_logs_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sidebar_logs_btn.clicked.connect(self._toggle_logs_from_sidebar)
        footer_layout.addWidget(self.sidebar_logs_btn)

        version_label = QLabel("Studio UI + QtQuick3D", footer)
        version_label.setObjectName("SidebarFooterVersion")
        version_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer_layout.addWidget(version_label)

        layout.addWidget(footer)
        return sidebar

    def _build_top_bar(self) -> QFrame:
        top_bar = QFrame(self)
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(58)

        layout = QHBoxLayout(top_bar)
        layout.setContentsMargins(22, 8, 22, 8)
        layout.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)

        header_title = QLabel(APP_NAME, top_bar)
        header_title.setObjectName("HeaderTitle")
        title_col.addWidget(header_title)

        self.header_breadcrumb = QLabel(NAV_SECTIONS[0].subtitle, top_bar)
        self.header_breadcrumb.setObjectName("HeaderBreadcrumb")
        title_col.addWidget(self.header_breadcrumb)
        layout.addLayout(title_col, 1)

        self.device_badge: StatusBadge = create_badge("CPU Mode", variant="warning", parent=top_bar)
        self.model_badge: StatusBadge = create_badge("No Model", variant="warning", parent=top_bar)
        self.pose_badge: StatusBadge = create_badge("Pose Task Missing", variant="neutral", parent=top_bar)

        layout.addWidget(self.device_badge)
        layout.addWidget(self.model_badge)
        layout.addWidget(self.pose_badge)
        return top_bar

    def _wrap_scroll_page(self, content: QWidget) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(content)
        return scroll

    # ------------------------------------------------------------------
    # Page 1: Dance Analysis / LSTM Training
    # ------------------------------------------------------------------

    def _build_analysis_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 22, 24, 24)
        layout.setSpacing(16)

        layout.addWidget(
            create_section_header(
                "Dance Analysis & LSTM Training",
                "Normalize 33-landmark pose sequences, generate sliding windows, and train the PyTorch DanceLSTM classifier.",
            )
        )

        cfg_card = create_card(
            title="Training Dataset & Hyperparameters",
            subtitle="Configure PosePreprocessor sequence windowing and DanceLSTM training options",
            badge_text="Stage 2 • PyTorch",
            badge_variant="accent",
        )
        form = QGridLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)

        self.train_csv_dir_edit = QLineEdit(str(self.extracted_csv_dir), cfg_card)
        browse_csv_btn = QPushButton("Browse...", cfg_card)
        browse_csv_btn.setProperty("variant", "ghost")
        browse_csv_btn.clicked.connect(lambda: self._browse_directory(self.train_csv_dir_edit, "Select Extracted CSV Folder"))

        self.train_ckpt_edit = QLineEdit(str(self.models_dir / "dance_lstm.pt"), cfg_card)
        browse_ckpt_btn = QPushButton("Browse...", cfg_card)
        browse_ckpt_btn.setProperty("variant", "ghost")
        browse_ckpt_btn.clicked.connect(lambda: self._browse_save_file(self.train_ckpt_edit, "Select Output Checkpoint", "PyTorch Checkpoint (*.pt)"))

        form.addWidget(QLabel("Extracted CSV Folder:", cfg_card), 0, 0)
        form.addWidget(self.train_csv_dir_edit, 0, 1, 1, 2)
        form.addWidget(browse_csv_btn, 0, 3)

        form.addWidget(QLabel("Checkpoint Output:", cfg_card), 1, 0)
        form.addWidget(self.train_ckpt_edit, 1, 1, 1, 2)
        form.addWidget(browse_ckpt_btn, 1, 3)

        self.epochs_spin = QSpinBox(cfg_card)
        self.epochs_spin.setRange(1, 500)
        self.epochs_spin.setValue(40)

        self.batch_size_spin = QSpinBox(cfg_card)
        self.batch_size_spin.setRange(1, 512)
        self.batch_size_spin.setValue(32)

        self.hidden_size_spin = QSpinBox(cfg_card)
        self.hidden_size_spin.setRange(16, 1024)
        self.hidden_size_spin.setSingleStep(16)
        self.hidden_size_spin.setValue(128)

        self.seq_len_spin = QSpinBox(cfg_card)
        self.seq_len_spin.setRange(10, 300)
        self.seq_len_spin.setValue(60)

        self.stride_spin = QSpinBox(cfg_card)
        self.stride_spin.setRange(1, 120)
        self.stride_spin.setValue(15)

        self.lr_spin = QDoubleSpinBox(cfg_card)
        self.lr_spin.setDecimals(5)
        self.lr_spin.setRange(0.00001, 0.1)
        self.lr_spin.setSingleStep(0.0005)
        self.lr_spin.setValue(0.001)

        self.dropout_spin = QDoubleSpinBox(cfg_card)
        self.dropout_spin.setDecimals(2)
        self.dropout_spin.setRange(0.0, 0.8)
        self.dropout_spin.setSingleStep(0.05)
        self.dropout_spin.setValue(0.30)

        self.num_layers_spin = QSpinBox(cfg_card)
        self.num_layers_spin.setRange(1, 6)
        self.num_layers_spin.setValue(2)

        form.addWidget(QLabel("Epochs:", cfg_card), 2, 0)
        form.addWidget(self.epochs_spin, 2, 1)
        form.addWidget(QLabel("Batch Size:", cfg_card), 2, 2)
        form.addWidget(self.batch_size_spin, 2, 3)

        form.addWidget(QLabel("Hidden Size:", cfg_card), 3, 0)
        form.addWidget(self.hidden_size_spin, 3, 1)
        form.addWidget(QLabel("LSTM Layers:", cfg_card), 3, 2)
        form.addWidget(self.num_layers_spin, 3, 3)

        form.addWidget(QLabel("Sequence Length:", cfg_card), 4, 0)
        form.addWidget(self.seq_len_spin, 4, 1)
        form.addWidget(QLabel("Window Stride:", cfg_card), 4, 2)
        form.addWidget(self.stride_spin, 4, 3)

        form.addWidget(QLabel("Learning Rate:", cfg_card), 5, 0)
        form.addWidget(self.lr_spin, 5, 1)
        form.addWidget(QLabel("Dropout:", cfg_card), 5, 2)
        form.addWidget(self.dropout_spin, 5, 3)

        cfg_card.body_layout.addLayout(form)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        self.train_start_btn = QPushButton("Train LSTM Model", cfg_card)
        self.train_start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.train_start_btn.clicked.connect(self._start_training)

        self.train_cancel_btn = QPushButton("Cancel Training", cfg_card)
        self.train_cancel_btn.setProperty("variant", "ghost")
        self.train_cancel_btn.setEnabled(False)
        self.train_cancel_btn.clicked.connect(self._cancel_training)

        self.train_progress = QProgressBar(cfg_card)
        self.train_progress.setRange(0, 100)
        self.train_progress.setValue(0)

        action_row.addWidget(self.train_start_btn)
        action_row.addWidget(self.train_cancel_btn)
        action_row.addWidget(self.train_progress, 1)
        cfg_card.body_layout.addLayout(action_row)

        self.train_status_label = QLabel("Ready to preprocess CSVs and train DanceLSTM.", cfg_card)
        self.train_status_label.setObjectName("MutedText")
        cfg_card.body_layout.addWidget(self.train_status_label)
        layout.addWidget(cfg_card)

        # Live Metrics & Confusion Matrix row
        results_row = QHBoxLayout()
        results_row.setSpacing(16)

        metrics_card = create_card(
            title="Live Epoch Metrics",
            subtitle="Training & validation loss/accuracy streamed per epoch",
            badge_text="History",
            badge_variant="neutral",
        )
        self.metrics_summary_label = QLabel("Epoch: —  |  Train Acc: —  |  Val Acc: —  |  Val Loss: —", metrics_card)
        self.metrics_summary_label.setStyleSheet(f"color: {Palette.TEXT_PRIMARY}; font-weight: 600;")
        metrics_card.body_layout.addWidget(self.metrics_summary_label)

        self.epoch_table = QTableWidget(0, 5, metrics_card)
        self.epoch_table.setHorizontalHeaderLabels(["Epoch", "Train Loss", "Val Loss", "Train Acc", "Val Acc"])
        self.epoch_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.epoch_table.verticalHeader().setVisible(False)
        self.epoch_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.epoch_table.setMinimumHeight(230)
        metrics_card.body_layout.addWidget(self.epoch_table)
        results_row.addWidget(metrics_card, 3)

        cm_card = create_card(
            title="Confusion Matrix Summary",
            subtitle="Validation counts (rows = true class, cols = predicted class)",
            badge_text=f"{len(self._dance_classes)} Classes",
            badge_variant="crimson",
        )
        self.cm_badge = getattr(cm_card, "badge", None) or cm_card.findChild(StatusBadge)
        self.confusion_table = QTableWidget(0, 0, cm_card)
        self.confusion_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.confusion_table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.confusion_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.confusion_table.setMinimumHeight(230)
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
        layout.setContentsMargins(24, 22, 24, 24)
        layout.setSpacing(16)

        layout.addWidget(
            create_section_header(
                "3D Character Rig, BVH & Blender / Unity Hub",
                "Control the 13-joint QtQuick3D character viewport, configure BVH smoothing/Euler options, and export to Blender 5.3.0 / Unity 6.6.",
            )
        )

        rig_card = create_card(
            title="QtQuick3D Viewport Camera & Playback Controls",
            subtitle=f"{len(JOINT_NAMES)} articulated hierarchical nodes synchronized with Studio 3D Viewer",
            badge_text="Active in Studio",
            badge_variant="success",
        )
        cam_row = QHBoxLayout()
        cam_row.setSpacing(8)
        cam_row.addWidget(QLabel("Camera Preset:", rig_card))
        for preset_key, preset_label in CAMERA_PRESETS:
            btn = QPushButton(preset_label, rig_card)
            btn.setProperty("preset", True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(
                lambda _checked=False, key=preset_key: self.studio_workspace.viewer_3d.set_camera_preset(key)
            )
            cam_row.addWidget(btn)
            self._model_camera_buttons[preset_key] = btn

        cam_row.addStretch(1)
        cam_row.addWidget(QLabel("Playback Speed:", rig_card))
        self.playback_speed_combo = QComboBox(rig_card)
        for label, spd in (("0.25x", 0.25), ("0.5x", 0.5), ("1.0x", 1.0), ("1.25x", 1.25), ("1.5x", 1.5), ("2.0x", 2.0)):
            self.playback_speed_combo.addItem(label, spd)
        self.playback_speed_combo.setCurrentIndex(2)
        self.playback_speed_combo.currentIndexChanged.connect(self._on_playback_speed_changed)
        cam_row.addWidget(self.playback_speed_combo)
        rig_card.body_layout.addLayout(cam_row)

        model_smooth_row = QHBoxLayout()
        model_smooth_row.setSpacing(8)
        model_smooth_row.addWidget(QLabel("Motion Smoothing:", rig_card))
        initial_smooth = self.studio_workspace.viewer_3d.smoothing_percent()
        self.model_smoothing_slider = QSlider(Qt.Orientation.Horizontal, rig_card)
        self.model_smoothing_slider.setRange(0, 100)
        self.model_smoothing_slider.setValue(initial_smooth)
        self.model_smoothing_slider.setToolTip(
            "0% = Unsmoothed raw per-frame motion • 100% = Full temporal smoothing"
        )
        self.model_smoothing_label = QLabel(f"{initial_smooth}%", rig_card)
        self.model_smoothing_label.setObjectName("MutedText")
        self.model_smoothing_label.setFixedWidth(42)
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
                ("Named Rig Hierarchy", ", ".join(JOINT_NAMES)),
                ("Coordinate Convention", "Right-handed Y-up (cm scale), facing +Z, matching BVH HIERARCHY offsets."),
            ),
        )

        mesh_row = QHBoxLayout()
        mesh_row.setSpacing(8)
        self.custom_mesh_btn = QPushButton("Load Custom 3D Mesh (.glb/.mesh)...", rig_card)
        self.custom_mesh_btn.setProperty("variant", "secondary")
        self.custom_mesh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.custom_mesh_btn.clicked.connect(self._on_load_custom_mesh_clicked)

        self.reset_mesh_btn = QPushButton("Reset Built-in Rig", rig_card)
        self.reset_mesh_btn.setProperty("variant", "ghost")
        self.reset_mesh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_mesh_btn.clicked.connect(self._on_reset_custom_mesh_clicked)

        self.custom_mesh_label = QLabel("Viewport Character: Built-in Moroccan Dancer Rig", rig_card)
        self.custom_mesh_label.setObjectName("MutedText")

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
            badge_variant="crimson",
        )
        exp_grid = QGridLayout()
        exp_grid.setHorizontalSpacing(14)
        exp_grid.setVerticalSpacing(10)

        self.bvh_smooth_combo = QComboBox(export_card)
        for method in ("savgol", "gaussian", "moving_average", "none"):
            self.bvh_smooth_combo.addItem(method, method)

        self.bvh_window_spin = QSpinBox(export_card)
        self.bvh_window_spin.setRange(3, 31)
        self.bvh_window_spin.setSingleStep(2)
        self.bvh_window_spin.setValue(7)

        self.bvh_order_combo = QComboBox(export_card)
        for order in ("ZXY", "XYZ", "YXZ"):
            self.bvh_order_combo.addItem(order, order)

        self.bvh_fps_spin = QDoubleSpinBox(export_card)
        self.bvh_fps_spin.setRange(1.0, 120.0)
        self.bvh_fps_spin.setValue(30.0)

        self.last_bvh_edit = QLineEdit("", export_card)
        self.last_bvh_edit.setReadOnly(True)
        self.last_bvh_edit.setPlaceholderText("No .bvh exported yet in this session")

        exp_grid.addWidget(QLabel("Smoothing Method:", export_card), 0, 0)
        exp_grid.addWidget(self.bvh_smooth_combo, 0, 1)
        exp_grid.addWidget(QLabel("Smoothing Window:", export_card), 0, 2)
        exp_grid.addWidget(self.bvh_window_spin, 0, 3)

        exp_grid.addWidget(QLabel("Euler Rotation Order:", export_card), 1, 0)
        exp_grid.addWidget(self.bvh_order_combo, 1, 1)
        exp_grid.addWidget(QLabel("Target Export FPS:", export_card), 1, 2)
        exp_grid.addWidget(self.bvh_fps_spin, 1, 3)

        exp_grid.addWidget(QLabel("Latest BVH Output:", export_card), 2, 0)
        exp_grid.addWidget(self.last_bvh_edit, 2, 1, 1, 3)
        export_card.body_layout.addLayout(exp_grid)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.page_export_bvh_btn = QPushButton("Export Current Sequence (.BVH)", export_card)
        self.page_export_bvh_btn.setProperty("variant", "secondary")
        self.page_export_bvh_btn.clicked.connect(self._on_export_bvh_clicked)

        self.page_open_blender_btn = QPushButton("Open in Blender 5.3.0", export_card)
        self.page_open_blender_btn.clicked.connect(self._on_open_blender_clicked)

        self.page_export_fbx_btn = QPushButton("Export Unity 6.6 FBX (Headless Blender)", export_card)
        self.page_export_fbx_btn.setProperty("variant", "ghost")
        self.page_export_fbx_btn.clicked.connect(self._on_export_unity_fbx_clicked)

        btn_row.addWidget(self.page_export_bvh_btn)
        btn_row.addWidget(self.page_open_blender_btn)
        btn_row.addWidget(self.page_export_fbx_btn)
        btn_row.addStretch(1)
        export_card.body_layout.addLayout(btn_row)

        self.export_3d_status = QLabel(
            "Load or analyze a dance in Home / Studio, then export .BVH or retarget in Blender 5.3.0.",
            export_card,
        )
        self.export_3d_status.setObjectName("MutedText")
        export_card.body_layout.addWidget(self.export_3d_status)

        layout.addWidget(export_card)
        layout.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # Page 3: Dataset & Pose Extraction
    # ------------------------------------------------------------------

    def _build_dataset_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 22, 24, 24)
        layout.setSpacing(16)

        layout.addWidget(
            create_section_header(
                "Dataset & 3D Pose Extraction",
                "Inspect class video counts, isolate a target performer with YOLO + ByteTrack, and extract 33 MediaPipe 3D landmarks to CSV.",
            )
        )

        classes_card = create_card(
            title="Dataset Inventory",
            subtitle=f"Class folders under {self.raw_videos_dir} and extracted CSVs in {self.extracted_csv_dir}",
            badge_text=f"{len(self._dance_classes)} Dance Classes",
            badge_variant="accent" if self._dance_classes else "warning",
        )
        self._classes_card_badge = getattr(classes_card, "badge", None) or classes_card.findChild(StatusBadge)
        inv_top = QHBoxLayout()
        self.csv_count_badge = create_badge("0 CSVs Extracted", variant="neutral", parent=classes_card)
        self.ds_load_csv_3d_btn = QPushButton("Load CSV to 3D...", classes_card)
        self.ds_load_csv_3d_btn.setProperty("variant", "secondary")
        self.ds_load_csv_3d_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ds_load_csv_3d_btn.setToolTip("Open an extracted pose CSV and replay it directly in the 3D Studio viewport")
        self.ds_load_csv_3d_btn.clicked.connect(self._on_studio_load_csv)
        refresh_btn = QPushButton("Refresh Counts", classes_card)
        refresh_btn.setProperty("variant", "ghost")
        refresh_btn.clicked.connect(self.refresh_dataset_counts)
        inv_top.addWidget(self.csv_count_badge)
        inv_top.addStretch(1)
        inv_top.addWidget(self.ds_load_csv_3d_btn)
        inv_top.addWidget(refresh_btn)
        classes_card.body_layout.addLayout(inv_top)

        self._class_cards_container = QWidget(classes_card)
        self._class_cards_grid = QGridLayout(self._class_cards_container)
        self._class_cards_grid.setContentsMargins(0, 0, 0, 0)
        self._class_cards_grid.setHorizontalSpacing(14)
        self._class_cards_grid.setVerticalSpacing(12)
        self._class_count_labels: dict[str, QLabel] = {}
        self._class_count_badges: dict[str, StatusBadge] = {}

        classes_card.body_layout.addWidget(self._class_cards_container)
        layout.addWidget(classes_card)

        extract_card = create_card(
            title="YOLO + ByteTrack + MediaPipe Pose Extraction",
            subtitle="Single-video or batch-folder extraction writing data/extracted_csv/",
            badge_text="Stage 1 • CV Pipeline",
            badge_variant="neutral",
        )
        form = QGridLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)

        self.ds_video_edit = QLineEdit("", extract_card)
        self.ds_video_edit.setPlaceholderText("Select a video file for single extraction or dancer detection...")
        ds_vid_browse = QPushButton("Browse Video...", extract_card)
        ds_vid_browse.setProperty("variant", "ghost")
        ds_vid_browse.clicked.connect(self._browse_dataset_video)

        self.ds_label_combo = QComboBox(extract_card)
        for cls_name in self._dance_classes:
            self.ds_label_combo.addItem(self._display_label(cls_name), cls_name)

        self.ds_batch_dir_edit = QLineEdit(str(self.raw_videos_dir), extract_card)
        ds_batch_browse = QPushButton("Browse Folder...", extract_card)
        ds_batch_browse.setProperty("variant", "ghost")
        ds_batch_browse.clicked.connect(lambda: self._browse_directory(self.ds_batch_dir_edit, "Select Raw Videos Root"))

        self.ds_mode_combo = QComboBox(extract_card)
        self.ds_mode_combo.addItem("Single Dancer", TrackingMode.SINGLE_DANCER.value)
        self.ds_mode_combo.addItem("Multi-Dancer Tracking", TrackingMode.MULTI_DANCER.value)
        self.ds_mode_combo.currentIndexChanged.connect(self._on_ds_mode_changed)

        self.ds_track_id_spin = QSpinBox(extract_card)
        self.ds_track_id_spin.setRange(0, 999)
        self.ds_track_id_spin.setSpecialValueText("Auto")
        self.ds_track_id_spin.setEnabled(False)

        self.ds_detected_combo = QComboBox(extract_card)
        self.ds_detected_combo.addItem("Run 'Detect Dancers' first", None)
        self.ds_detected_combo.currentIndexChanged.connect(self._on_detected_id_picked)

        self.ds_overwrite_chk = QCheckBox("Overwrite existing CSV files", extract_card)
        self.ds_overwrite_chk.setChecked(True)

        form.addWidget(QLabel("Single Video:", extract_card), 0, 0)
        form.addWidget(self.ds_video_edit, 0, 1, 1, 2)
        form.addWidget(ds_vid_browse, 0, 3)

        form.addWidget(QLabel("Dance Label:", extract_card), 1, 0)
        form.addWidget(self.ds_label_combo, 1, 1)
        form.addWidget(QLabel("Tracking Mode:", extract_card), 1, 2)
        form.addWidget(self.ds_mode_combo, 1, 3)

        form.addWidget(QLabel("Target Track ID:", extract_card), 2, 0)
        form.addWidget(self.ds_track_id_spin, 2, 1)
        form.addWidget(QLabel("Detected Dancers:", extract_card), 2, 2)
        form.addWidget(self.ds_detected_combo, 2, 3)

        form.addWidget(QLabel("Batch Root Folder:", extract_card), 3, 0)
        form.addWidget(self.ds_batch_dir_edit, 3, 1, 1, 2)
        form.addWidget(ds_batch_browse, 3, 3)
        form.addWidget(self.ds_overwrite_chk, 4, 1, 1, 3)

        extract_card.body_layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.ds_detect_btn = QPushButton("Detect Dancers", extract_card)
        self.ds_detect_btn.setProperty("variant", "secondary")
        self.ds_detect_btn.clicked.connect(self._start_dancer_detection)

        self.ds_extract_single_btn = QPushButton("Extract Single Video", extract_card)
        self.ds_extract_single_btn.clicked.connect(self._start_single_extraction)

        self.ds_extract_batch_btn = QPushButton("Extract Batch Folder", extract_card)
        self.ds_extract_batch_btn.setProperty("variant", "secondary")
        self.ds_extract_batch_btn.clicked.connect(self._start_batch_extraction)

        self.ds_cancel_btn = QPushButton("Cancel Extraction", extract_card)
        self.ds_cancel_btn.setProperty("variant", "ghost")
        self.ds_cancel_btn.setEnabled(False)
        self.ds_cancel_btn.clicked.connect(self._cancel_extraction)

        btn_row.addWidget(self.ds_detect_btn)
        btn_row.addWidget(self.ds_extract_single_btn)
        btn_row.addWidget(self.ds_extract_batch_btn)
        btn_row.addWidget(self.ds_cancel_btn)
        btn_row.addStretch(1)
        extract_card.body_layout.addLayout(btn_row)

        prog_row = QHBoxLayout()
        prog_row.setSpacing(10)
        self.ds_progress = QProgressBar(extract_card)
        self.ds_progress.setRange(0, 100)
        self.ds_progress.setValue(0)
        self.ds_status_label = QLabel("Idle — Select a video or batch folder to extract poses.", extract_card)
        self.ds_status_label.setObjectName("MutedText")
        prog_row.addWidget(self.ds_progress, 1)
        prog_row.addWidget(self.ds_status_label)
        extract_card.body_layout.addLayout(prog_row)

        self.ds_preview_label = QLabel("Live dancer tracking & skeleton preview appears here during detection/extraction.", extract_card)
        self.ds_preview_label.setObjectName("StageSurface")
        self.ds_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ds_preview_label.setMinimumHeight(250)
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
        layout.setContentsMargins(24, 22, 24, 24)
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
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)

        self.settings_pose_task_edit = QLineEdit(str(self.models_dir / "pose_landmarker_heavy.task"), tools_card)
        pose_browse = QPushButton("Browse...", tools_card)
        pose_browse.setProperty("variant", "ghost")
        pose_browse.clicked.connect(lambda: self._browse_open_file(self.settings_pose_task_edit, "Select MediaPipe Pose Task", "MediaPipe Task (*.task);;All Files (*)"))

        self.settings_lstm_ckpt_edit = QLineEdit(str(self.models_dir / "dance_lstm.pt"), tools_card)
        ckpt_browse = QPushButton("Browse...", tools_card)
        ckpt_browse.setProperty("variant", "ghost")
        ckpt_browse.clicked.connect(lambda: self._browse_open_file(self.settings_lstm_ckpt_edit, "Select LSTM Checkpoint", "PyTorch Checkpoint (*.pt *.pth);;All Files (*)"))

        detected_blender = find_blender_executable()
        self.settings_blender_edit = QLineEdit(str(detected_blender) if detected_blender else "", tools_card)
        self.settings_blender_edit.setPlaceholderText("Auto-detect Blender 5.3.0 or browse to blender.exe...")
        blender_browse = QPushButton("Browse...", tools_card)
        blender_browse.setProperty("variant", "ghost")
        blender_browse.clicked.connect(lambda: self._browse_open_file(self.settings_blender_edit, "Select Blender 5.3.0 Executable", "Executable (*.exe);;All Files (*)"))

        self.settings_character_edit = QLineEdit("", tools_card)
        self.settings_character_edit.setPlaceholderText("Optional target character (.blend, .fbx, .glb, .gltf)")
        char_browse = QPushButton("Browse...", tools_card)
        char_browse.setProperty("variant", "ghost")
        char_browse.clicked.connect(lambda: self._browse_open_file(self.settings_character_edit, "Select Target Character Rig", "3D Character (*.blend *.fbx *.glb *.gltf);;All Files (*)"))

        form.addWidget(QLabel("MediaPipe Pose Task:", tools_card), 0, 0)
        form.addWidget(self.settings_pose_task_edit, 0, 1)
        form.addWidget(pose_browse, 0, 2)

        form.addWidget(QLabel("LSTM Checkpoint (.pt):", tools_card), 1, 0)
        form.addWidget(self.settings_lstm_ckpt_edit, 1, 1)
        form.addWidget(ckpt_browse, 1, 2)

        form.addWidget(QLabel("Blender 5.3.0 Executable:", tools_card), 2, 0)
        form.addWidget(self.settings_blender_edit, 2, 1)
        form.addWidget(blender_browse, 2, 2)

        form.addWidget(QLabel("Target Character Asset:", tools_card), 3, 0)
        form.addWidget(self.settings_character_edit, 3, 1)
        form.addWidget(char_browse, 3, 2)

        tools_card.body_layout.addLayout(form)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        apply_btn = QPushButton("Apply & Refresh Status", tools_card)
        apply_btn.clicked.connect(self._apply_settings)

        auto_blender_btn = QPushButton("Auto-Detect Blender", tools_card)
        auto_blender_btn.setProperty("variant", "ghost")
        auto_blender_btn.clicked.connect(self._auto_detect_blender)

        actions.addWidget(apply_btn)
        actions.addWidget(auto_blender_btn)
        actions.addStretch(1)
        tools_card.body_layout.addLayout(actions)
        layout.addWidget(tools_card)

        paths_card = create_card(
            title="Workspace Directories & Runtime",
            subtitle="Verified directory roots and active 3D renderer status",
            badge_text="Verified",
            badge_variant="success",
        )
        viewport_state = "Hardware Quick3D Active" if self.studio_workspace.viewer_3d.is_3d_ready() else "Fallback Mode"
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
                ("Target Blender / Unity", "Blender 5.3.0 (core/blender_retarget.py) • Unity 6.6 FBX/BVH"),
            ),
        )
        layout.addWidget(paths_card)
        layout.addStretch(1)
        return page

    def _add_bullet_rows(
        self,
        card: CardWidget,
        items: tuple[tuple[str, str], ...],
    ) -> None:
        for label_text, desc_text in items:
            row = QHBoxLayout()
            row.setContentsMargins(0, 2, 0, 2)
            row.setSpacing(10)
            key_label = QLabel(f"• {label_text}:", card)
            key_label.setStyleSheet(f"color: {Palette.TEXT_PRIMARY}; font-weight: 600;")
            key_label.setFixedWidth(210)
            row.addWidget(key_label, 0, Qt.AlignmentFlag.AlignTop)

            val_label = QLabel(desc_text, card)
            val_label.setObjectName("MutedText")
            val_label.setWordWrap(True)
            row.addWidget(val_label, 1)
            card.body_layout.addLayout(row)

    # ------------------------------------------------------------------
    # Signal Wiring & Studio Handlers
    # ------------------------------------------------------------------

    def _wire_studio_signals(self) -> None:
        sw = self.studio_workspace
        sw.import_video_clicked.connect(self._on_studio_import_video)
        sw.load_csv_clicked.connect(self._on_studio_load_csv)
        sw.detect_dancers_clicked.connect(self._on_studio_detect_dancers)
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
            f"Loaded '{path.name}' — Detect Dancers or click Run Analysis."
        )
        self.pipeline_stepper.set_active_stage(0)
        self.log(f"Imported video for studio analysis: {path}", "INFO")

    def _on_studio_detect_dancers(self) -> None:
        if self._studio_video_path is None or not self._studio_video_path.is_file():
            QMessageBox.warning(self, APP_NAME, "Please import a valid video file first.")
            return
        if self._studio_detection_worker is not None and self._studio_detection_worker.isRunning():
            return

        sw = self.studio_workspace
        track_id_val = int(sw.track_id_spin.value())
        cfg = ExtractionConfig(
            pose_model_path=self._pose_task_path(),
            tracking_mode=TrackingMode.MULTI_DANCER,
            target_track_id=track_id_val if track_id_val > 0 else None,
            crop_padding_ratio=0.15,
            device=self._preferred_torch_device(),
        )
        worker = DancerDetectionWorker(self._studio_video_path, cfg, frame_index=0, parent=self)
        worker.log_message.connect(self.log)
        worker.status_changed.connect(sw.progress_label.setText)
        worker.result_ready.connect(self._on_studio_detection_finished)
        worker.error.connect(lambda msg: QMessageBox.critical(self, f"{APP_NAME} — Detection Error", msg))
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
        sw.detected_dancers_combo.addItem("Auto (Highest Conf)", None)
        for person in tracked:
            sw.detected_dancers_combo.addItem(
                f"Track ID #{person.track_id} ({person.confidence * 100:.0f}%)",
                person.track_id,
            )
        if tracked:
            sw.detected_dancers_combo.setCurrentIndex(1)
        sw.detected_dancers_combo.blockSignals(False)

        if tracked:
            top_id = int(tracked[0].track_id)
            if len(tracked) > 1:
                multi_idx = sw.tracking_mode_combo.findData(TrackingMode.MULTI_DANCER.value)
                if multi_idx >= 0:
                    sw.tracking_mode_combo.setCurrentIndex(multi_idx)
            if str(sw.tracking_mode_combo.currentData()) == TrackingMode.MULTI_DANCER.value:
                sw.track_id_spin.setValue(top_id)
            else:
                # Default to Multi-Dancer lock when the user explicitly ran Detect Dancers.
                multi_idx = sw.tracking_mode_combo.findData(TrackingMode.MULTI_DANCER.value)
                if multi_idx >= 0:
                    sw.tracking_mode_combo.setCurrentIndex(multi_idx)
                sw.track_id_spin.setValue(top_id)
            sw.progress_label.setText(
                f"Detected {len(tracked)} dancer(s) — Locked Track ID #{top_id} (15% padded crop)."
            )
            self.pipeline_stepper.set_active_stage(1)
        else:
            sw.progress_label.setText("No dancers detected on frame 0 — check video or use Single Dancer mode.")

    def _on_studio_run_analysis(self) -> None:
        if self._studio_video_path is None or not self._studio_video_path.is_file():
            QMessageBox.warning(self, APP_NAME, "Please import a valid video file first.")
            return
        if self._studio_worker is not None and self._studio_worker.isRunning():
            return

        sw = self.studio_workspace
        mode = str(sw.tracking_mode_combo.currentData())
        track_id_val = int(sw.track_id_spin.value())
        target_id = track_id_val if (mode == TrackingMode.MULTI_DANCER.value and track_id_val > 0) else None

        ext_cfg = ExtractionConfig(
            pose_model_path=self._pose_task_path(),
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
                badge_variant="success",
                confidence_text=f"{pred.confidence * 100:.1f}%",
                class_probabilities=pred.class_probabilities,
                movement_tags=result.movement_tags,
                label_names=merged_labels,
            )
            sw.progress_label.setText(
                f"Detected {display_name} ({pred.confidence * 100:.1f}%) • "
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
                f"3D pose ready ({result.detected_frames}/{result.total_frames} frames). "
                "Train LSTM model in 'Dance Analysis' for dance classification."
            )

        self.pipeline_stepper.set_active_stage(3)

    def _on_studio_analysis_cancelled(self) -> None:
        self.studio_workspace.progress_label.setText("Studio analysis cancelled.")
        self.log("Studio analysis cancelled by user.", "WARNING")

    def _on_studio_analysis_error(self, message: str) -> None:
        self.studio_workspace.progress_label.setText(f"Error: {message}")
        QMessageBox.critical(self, f"{APP_NAME} — Analysis Error", message)

    def _on_studio_worker_cleanup(self) -> None:
        sw = self.studio_workspace
        sw.run_analysis_btn.setEnabled(self._studio_video_path is not None)
        sw.import_btn.setEnabled(True)
        sw.load_csv_btn.setEnabled(True)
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
        sw.run_analysis_btn.setEnabled(False)
        self.ds_load_csv_3d_btn.setEnabled(False)
        sw.cancel_btn.setEnabled(True)
        sw.progress_bar.setValue(0)
        worker.start()

    def _on_csv_load_finished(self, result: CSVReplayResult) -> None:
        loaded = result.loaded_csv
        self._studio_video_path = None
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
            badge_variant = "success"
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
            f"Loaded CSV '{result.csv_path.name}' • Label: {display_name} ({raw_label}) • "
            f"{loaded.total_frames} frames ({loaded.detected_frames} detected) @ {loaded.fps:.1f} FPS"
        )
        self.pipeline_stepper.set_active_stage(3)

    def _on_csv_load_cancelled(self) -> None:
        self.studio_workspace.progress_label.setText("CSV load cancelled.")
        self.log("CSV pose load cancelled by user.", "WARNING")

    def _on_csv_load_error(self, message: str) -> None:
        self.studio_workspace.progress_label.setText(f"CSV Error: {message}")
        QMessageBox.critical(self, f"{APP_NAME} — CSV Load Error", message)

    def _on_csv_worker_cleanup(self) -> None:
        sw = self.studio_workspace
        sw.load_csv_btn.setEnabled(True)
        sw.import_btn.setEnabled(True)
        sw.run_analysis_btn.setEnabled(self._studio_video_path is not None)
        self.ds_load_csv_3d_btn.setEnabled(True)
        sw.cancel_btn.setEnabled(False)

    def _on_studio_load_demo(self, style: str) -> None:
        kin = SkeletonKinematics()
        landmarks = kin.generate_sample_dance_landmarks(style, num_frames=120, fps=30.0)
        seq = kin.generate_sample_sequence(style, num_frames=120, fps=30.0)

        self._studio_video_path = None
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
            badge_variant="accent",
            confidence_text=f"{top_conf * 100:.1f}%",
            class_probabilities=seq.confidence_scores,
            movement_tags=seq.movement_tags,
            label_names=self._label_names,
        )
        sw.progress_bar.setValue(100)
        sw.progress_label.setText(f"Playing synthetic {display_name} demo sequence in 3D.")
        self.pipeline_stepper.set_active_stage(3)
        self.log(f"Loaded synthetic 3D demo sequence: {display_name}", "INFO")

    def _on_studio_reset(self) -> None:
        self._studio_video_path = None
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
            QMessageBox.warning(
                self,
                f"{APP_NAME} — Blender Not Found",
                "Could not locate Blender 5.3.0 executable.\n"
                "Install Blender 5.3.0 or configure its path under the Settings tab.",
            )
            return

        if self._last_bvh_path is not None and self._last_bvh_path.is_file():
            self._launch_blender_gui(self._last_bvh_path, blender_exe)
            return

        if not self._current_landmarks_3d:
            QMessageBox.information(
                self,
                APP_NAME,
                "Import & analyze a video (or load a Demo 3D dance) first to generate motion for Blender.",
            )
            return

        self._pending_blender_after_bvh = True
        self._start_bvh_export()

    def _on_export_unity_fbx_clicked(self) -> None:
        if self._blender_worker is not None and self._blender_worker.isRunning():
            return
        blender_exe = self._resolved_blender_executable()
        if blender_exe is None:
            QMessageBox.warning(
                self,
                f"{APP_NAME} — Blender Not Found",
                "Could not locate Blender 5.3.0 executable.\nConfigure its path in Settings first.",
            )
            return
        if self._last_bvh_path is None or not self._last_bvh_path.is_file():
            QMessageBox.information(
                self,
                APP_NAME,
                "Export a .BVH file first (or analyze a video and click Export Current Sequence (.BVH)).",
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
        worker.result_ready.connect(
            lambda path: self.export_3d_status.setText(f"Unity 6.6 FBX exported: {path}")
        )
        worker.error.connect(
            lambda msg: QMessageBox.critical(self, f"{APP_NAME} — Unity FBX Export Error", msg)
        )
        worker.finished.connect(lambda: self.page_export_fbx_btn.setEnabled(True))
        self._blender_worker = worker
        self.page_export_fbx_btn.setEnabled(False)
        worker.start()

    def _start_bvh_export(self) -> None:
        if not self._current_landmarks_3d:
            QMessageBox.information(
                self,
                APP_NAME,
                "No 3D motion sequence is loaded. Analyze a video or click 'Preview Demo 3D' first.",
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
        worker.error.connect(lambda msg: QMessageBox.critical(self, f"{APP_NAME} — BVH Export Error", msg))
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
        except Exception as exc:
            self.log(f"Failed to launch Blender: {exc}", "ERROR")
            QMessageBox.critical(self, f"{APP_NAME} — Blender Launch Error", str(exc))

    # ------------------------------------------------------------------
    # Dataset & Dancer Detection Handlers
    # ------------------------------------------------------------------

    def _on_ds_mode_changed(self) -> None:
        is_multi = str(self.ds_mode_combo.currentData()) == TrackingMode.MULTI_DANCER.value
        self.ds_track_id_spin.setEnabled(is_multi)

    def _on_detected_id_picked(self) -> None:
        picked = self.ds_detected_combo.currentData()
        if picked is not None:
            self.ds_mode_combo.setCurrentIndex(1)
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
            target_track_id=target_id,
            crop_padding_ratio=0.15,
            tracking_mode=mode,
            device=self._preferred_torch_device(),
            preview_stride=2,
        )

    def _start_dancer_detection(self) -> None:
        video_text = self.ds_video_edit.text().strip()
        if not video_text or not Path(video_text).is_file():
            QMessageBox.warning(self, APP_NAME, "Select an existing video file in 'Single Video' first.")
            return
        if self._detection_worker is not None and self._detection_worker.isRunning():
            return

        cfg = self._build_dataset_extraction_config()
        worker = DancerDetectionWorker(Path(video_text), cfg, frame_index=0, parent=self)
        worker.log_message.connect(self.log)
        worker.status_changed.connect(self.ds_status_label.setText)
        worker.result_ready.connect(self._on_dancer_detection_finished)
        worker.error.connect(lambda msg: QMessageBox.critical(self, f"{APP_NAME} — Detection Error", msg))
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
        self.ds_detected_combo.addItem("Auto (Highest Conf)", None)
        for person in tracked:
            self.ds_detected_combo.addItem(
                f"Track ID #{person.track_id} ({person.confidence * 100:.0f}%)",
                person.track_id,
            )
        if tracked:
            self.ds_detected_combo.setCurrentIndex(1)
        self.ds_detected_combo.blockSignals(False)

        if tracked:
            self.ds_mode_combo.setCurrentIndex(1)
            self.ds_track_id_spin.setValue(tracked[0].track_id)
            self.ds_status_label.setText(f"Detected {len(tracked)} dancer(s). Selected Track ID #{tracked[0].track_id}.")
        else:
            self.ds_status_label.setText("No dancers detected on frame 0.")

    def _start_single_extraction(self) -> None:
        video_text = self.ds_video_edit.text().strip()
        if not video_text or not Path(video_text).is_file():
            QMessageBox.warning(self, APP_NAME, "Select a valid video file first.")
            return
        if self._extraction_worker is not None and self._extraction_worker.isRunning():
            return

        video_path = Path(video_text)
        raw_label = self.ds_label_combo.currentData()
        if not raw_label:
            QMessageBox.warning(
                self,
                APP_NAME,
                f"No dance categories found under {self.raw_videos_dir}.\nCreate at least one subfolder first.",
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
            QMessageBox.warning(self, APP_NAME, f"Batch folder not found:\n{batch_dir}")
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
        worker.cancelled.connect(lambda: self.ds_status_label.setText("Extraction cancelled."))
        worker.error.connect(lambda msg: QMessageBox.critical(self, f"{APP_NAME} — Extraction Error", msg))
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
            self.ds_status_label.setText(f"Batch complete: {len(payload)} video CSV(s) written.")
        else:
            self.ds_status_label.setText(
                f"Done: {payload.extracted_frames}/{payload.total_frames} frames -> {payload.output_csv_path.name}"
            )

    def _on_extraction_cleanup(self) -> None:
        self.ds_extract_single_btn.setEnabled(True)
        self.ds_extract_batch_btn.setEnabled(True)
        self.ds_cancel_btn.setEnabled(False)

    def _set_dataset_preview_qimage(self, qimage: QImage) -> None:
        if qimage.isNull():
            return
        pixmap = QPixmap.fromImage(qimage)
        scaled = pixmap.scaled(
            self.ds_preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.ds_preview_label.setPixmap(scaled)

    # ------------------------------------------------------------------
    # LSTM Training Handlers
    # ------------------------------------------------------------------

    def _start_training(self) -> None:
        if self._training_worker is not None and self._training_worker.isRunning():
            return

        csv_dir = Path(self.train_csv_dir_edit.text().strip() or str(self.extracted_csv_dir))
        if not csv_dir.is_dir():
            QMessageBox.warning(self, APP_NAME, f"Extracted CSV directory not found:\n{csv_dir}")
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
        worker.cancelled.connect(lambda: self.train_status_label.setText("Training cancelled."))
        worker.error.connect(lambda msg: QMessageBox.critical(self, f"{APP_NAME} — Training Error", msg))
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
            f"Epoch: {epoch}/{total_epochs}  |  Train Acc: {train_acc * 100:.1f}%  |  "
            f"Val Acc: {val_acc * 100:.1f}%  |  Val Loss: {val_loss:.4f}"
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
            f"Finished! Best Val Acc: {report.accuracy * 100:.2f}% | Checkpoint: {report.checkpoint_path}"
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
                    item.setBackground(QColor(16, 185, 129, 55))
                self.confusion_table.setItem(r, c, item)
        self.refresh_status_badges()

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
                variant="crimson" if n > 0 else "neutral",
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
        self.log(
            f"Settings applied (pose={self._pose_task_path().name}, ckpt={self._checkpoint_path().name}, "
            f"blender={'found' if blender_exe else 'not found'}).",
            "SUCCESS",
        )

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

    def _on_reset_custom_mesh_clicked(self) -> None:
        self.studio_workspace.viewer_3d.set_custom_mesh_path(None)
        self.custom_mesh_label.setText("Viewport Character: Built-in Moroccan Dancer Rig")
        current_char = self._target_character_path()
        if current_char is not None and current_char.suffix.lower() in {".glb", ".gltf", ".mesh"}:
            self.settings_character_edit.clear()
        self.log("Reset 3D viewport to built-in Moroccan dancer rig.", "INFO")

    def _auto_detect_blender(self) -> None:
        found = find_blender_executable()
        if found is not None:
            self.settings_blender_edit.setText(str(found))
            self.log(f"Detected Blender executable: {found}", "SUCCESS")
        else:
            self.log("Blender executable could not be auto-detected on this system.", "WARNING")
            QMessageBox.warning(
                self,
                APP_NAME,
                "Blender 5.3.0 was not found in standard installation paths.\n"
                "Use Browse... to select blender.exe manually.",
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
            btn.setProperty("active", key == preset_key)
            repolish(btn)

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
                f"{len(self._dance_classes)} Dance {noun}",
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
            empty_notice = QLabel(
                f"No dance category subfolders found under {self.raw_videos_dir}. "
                "Create subfolders (e.g. ahidous/, gnawa/, reggada/, marakchiya/) and click Refresh Counts.",
                self._class_cards_container,
            )
            empty_notice.setObjectName("MutedText")
            empty_notice.setWordWrap(True)
            self._class_cards_grid.addWidget(empty_notice, 0, 0)
        else:
            for idx, dance_key in enumerate(self._dance_classes):
                folder_path = self._class_folders[dance_key]
                display_name = self._display_label(dance_key)
                count = count_videos_in_folder(folder_path)
                subcard = create_card(
                    title=display_name,
                    subtitle=f"{folder_path.name}/  •  key: {dance_key}",
                    badge_text="Ready" if count > 0 else "Empty",
                    badge_variant="success" if count > 0 else "neutral",
                )
                row_layout = QHBoxLayout()
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(8)
                value_label = QLabel(f"{count} videos", subcard)
                value_label.setObjectName("MetricValue")
                edit_btn = QPushButton("Edit Label", subcard)
                edit_btn.setProperty("variant", "ghost")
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
                self.ds_label_combo.addItem(self._display_label(dance_key), dance_key)
            if prev_selected is not None:
                restore_idx = self.ds_label_combo.findData(prev_selected)
                if restore_idx >= 0:
                    self.ds_label_combo.setCurrentIndex(restore_idx)
        else:
            self.ds_label_combo.addItem("No categories found", None)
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
        self.refresh_dataset_counts()

    def _toggle_logs_from_sidebar(self) -> None:
        self.log_drawer.toggle_expanded()

    def _on_stepper_clicked(self, stage_idx: int) -> None:
        self.switch_section(0)
        self.log(f"Selected pipeline stage: {PIPELINE_STAGES[stage_idx]}", "INFO")

    def switch_section(self, index: int) -> None:
        """Switch active stacked page and update sidebar/breadcrumb indicators."""
        if not 0 <= index < len(NAV_SECTIONS):
            return
        self.page_stack.setCurrentIndex(index)
        self.header_breadcrumb.setText(NAV_SECTIONS[index].subtitle)
        for idx, btn in enumerate(self.nav_buttons):
            is_active = idx == index
            btn.setChecked(is_active)
            btn.setProperty("active", is_active)
            repolish(btn)

    def set_page_widget(self, index: int, widget: QWidget) -> None:
        """Replace a stacked page widget cleanly."""
        if not 0 <= index < self.page_stack.count():
            raise IndexError(f"Page index out of range: {index}")
        old_widget = self.page_stack.widget(index)
        self.page_stack.insertWidget(index, widget)
        self.page_stack.removeWidget(old_widget)
        if old_widget is not None:
            old_widget.deleteLater()
        if self.page_stack.currentIndex() == index:
            self.page_stack.setCurrentWidget(widget)

    def refresh_status_badges(self) -> None:
        """Refresh top bar compute device, LSTM checkpoint, and pose model badges."""
        device_text, device_variant = detect_compute_device()
        self.device_badge.set_status(device_text, variant=device_variant)

        model_text, model_variant = detect_model_status(self.models_dir, self._checkpoint_path())
        self.model_badge.set_status(model_text, variant=model_variant)

        pose_text, pose_variant = detect_pose_task_status(self._pose_task_path())
        self.pose_badge.set_status(pose_text, variant=pose_variant)

    def log(self, message: str, level: str = "INFO") -> None:
        """Thread-safe logging helper usable from GUI or background worker threads."""
        self.log_requested.emit(message, level)

    def _emit_startup_logs(self) -> None:
        device_text, _ = detect_compute_device()
        model_text, _ = detect_model_status(self.models_dir, self._checkpoint_path())
        is_3d = self.studio_workspace.viewer_3d.is_3d_ready()
        self.log(f"{APP_NAME} full 3-stage pipeline GUI initialized.", "SUCCESS")
        self.log(f"Workspace root: {self.workspace_root}", "INFO")
        self.log(f"Compute runtime: {device_text} | Model: {model_text} | Quick3D ready: {is_3d}", "INFO")

    def closeEvent(self, event: QCloseEvent) -> None:
        """Cancel active QThread workers and release OpenCV handles before closing."""
        workers = (
            self._detection_worker,
            self._studio_detection_worker,
            self._extraction_worker,
            self._training_worker,
            self._studio_worker,
            self._csv_load_worker,
            self._bvh_worker,
            self._blender_worker,
        )
        for worker in workers:
            if worker is not None and worker.isRunning():
                worker.cancel()
                worker.wait(2000)
        self.studio_workspace.video_canvas.release_capture()
        super().closeEvent(event)
