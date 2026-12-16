"""Main Studio & 3D Replay workspace combining 2D pose preview, live Quick3D viewport, and prediction strip."""

from __future__ import annotations

from pathlib import Path
import math
from typing import Any

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPaintEvent, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core import DANCE_CLASSES
from core.exmr_importer import ExMRClip, load_exmr_npz
from core.skeleton_kinematics import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    POSE_SKELETON_EDGES,
    KinematicsSequence,
    PoseFrame,
    SkeletonKinematics,
)
from ui.theme import Palette, StatusBadge, create_badge, create_card
from ui.viewer_3d import CharacterViewer3D

SAMPLE_PRESETS: tuple[tuple[str, str], ...] = (
    ("ahidous", "Ahidous (Demo)"),
    ("gnawa", "Gnawa (Demo)"),
    ("reggada", "Reggada (Demo)"),
    ("idle", "Idle Stance"),
)

LEFT_LANDMARKS = frozenset({1, 2, 3, 7, 9, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, 17, 19, 21, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, 29, 31})

# SMPL-X 22-joint body connections (indices 0..21)
SMPLX_LEFT_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 4), (4, 7), (7, 10),
    (9, 13), (13, 16), (16, 18), (18, 20),
)
SMPLX_RIGHT_EDGES: tuple[tuple[int, int], ...] = (
    (0, 2), (2, 5), (5, 8), (8, 11),
    (9, 14), (14, 17), (17, 19), (19, 21),
)
SMPLX_SPINE_EDGES: tuple[tuple[int, int], ...] = (
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
)
SMPLX_BODY_EDGES: tuple[tuple[int, int], ...] = (
    *SMPLX_LEFT_EDGES,
    *SMPLX_RIGHT_EDGES,
    *SMPLX_SPINE_EDGES,
)
SMPLX_LEFT_EDGE_SET: frozenset[tuple[int, int]] = frozenset(SMPLX_LEFT_EDGES)
SMPLX_RIGHT_EDGE_SET: frozenset[tuple[int, int]] = frozenset(SMPLX_RIGHT_EDGES)
SMPLX_HAND_INDEX_START: int = 25
SMPLX_HAND_INDEX_END: int = 55  # exclusive -> indices 25..54


def find_paired_exmr_video(npz_path: Path | str) -> Path | None:
    """Auto-detect a paired `.mp4` video in `npz_path.parent` (`*_30fps.mp4` preferred)."""
    parent = Path(npz_path).parent
    if not parent.is_dir():
        return None
    preferred = sorted(
        (p for p in parent.glob("*_30fps.mp4") if p.is_file()),
        key=lambda p: p.name.lower(),
    )
    if preferred:
        return preferred[0]
    fallback = sorted(
        (p for p in parent.glob("*.mp4") if p.is_file()),
        key=lambda p: p.name.lower(),
    )
    return fallback[0] if fallback else None


def draw_smplx_2d_overlay(
    painter: QPainter,
    target_rect: QRect | QRectF,
    joints_2d_frame: Any,
    src_size: tuple[int, int] | None,
    bbx_xyxy: Any = None,
    *,
    show_bbox: bool = True,
) -> None:
    """Render SMPL-X 2D body limbs (`0..21`), hand points (`25..54`), and optional thin bbox."""
    if joints_2d_frame is None:
        return
    num_joints = len(joints_2d_frame)
    if num_joints < 22:
        return

    rect_f = QRectF(target_rect)
    if rect_f.width() <= 2.0 or rect_f.height() <= 2.0:
        return

    if src_size is not None and src_size[0] > 0 and src_size[1] > 0:
        ox = rect_f.x()
        oy = rect_f.y()
        sx = rect_f.width() / float(src_size[0])
        sy = rect_f.height() / float(src_size[1])

        def _map_pt(px: float, py: float) -> QPointF:
            return QPointF(ox + px * sx, oy + py * sy)
    else:
        # 3D-only / no-video fallback: auto-fit finite body coordinates into target_rect
        xs: list[float] = []
        ys: list[float] = []
        for idx in range(min(num_joints, 22)):
            px = float(joints_2d_frame[idx][0])
            py = float(joints_2d_frame[idx][1])
            if math.isfinite(px) and math.isfinite(py):
                xs.append(px)
                ys.append(py)
        if not xs:
            return
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(1.0, max_x - min_x)
        span_y = max(1.0, max_y - min_y)
        pad_w = rect_f.width() * 0.80
        pad_h = rect_f.height() * 0.80
        scale = min(pad_w / span_x, pad_h / span_y)
        cx_src = 0.5 * (min_x + max_x)
        cy_src = 0.5 * (min_y + max_y)
        cx_dst = rect_f.center().x()
        cy_dst = rect_f.center().y()

        def _map_pt(px: float, py: float) -> QPointF:
            return QPointF(cx_dst + (px - cx_src) * scale, cy_dst + (py - cy_src) * scale)

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # Optional thin bounding box (Marrakech Terracotta)
    if show_bbox and bbx_xyxy is not None and len(bbx_xyxy) >= 4:
        bx1_raw, by1_raw, bx2_raw, by2_raw = (
            float(bbx_xyxy[0]),
            float(bbx_xyxy[1]),
            float(bbx_xyxy[2]),
            float(bbx_xyxy[3]),
        )
        if all(math.isfinite(v) for v in (bx1_raw, by1_raw, bx2_raw, by2_raw)):
            p1 = _map_pt(bx1_raw, by1_raw)
            p2 = _map_pt(bx2_raw, by2_raw)
            bx1 = max(rect_f.left(), min(rect_f.right(), p1.x()))
            by1 = max(rect_f.top(), min(rect_f.bottom(), p1.y()))
            bx2 = max(rect_f.left(), min(rect_f.right(), p2.x()))
            by2 = max(rect_f.top(), min(rect_f.bottom(), p2.y()))
            if bx2 > bx1 + 2.0 and by2 > by1 + 2.0:
                box_pen = QPen(QColor(200, 93, 59, 200), 1.0)
                box_pen.setCosmetic(True)
                painter.setPen(box_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(QRectF(bx1, by1, bx2 - bx1, by2 - by1))

                tag = "ExMR"
                tag_font = QFont(painter.font())
                tag_font.setPixelSize(10)
                tag_font.setBold(True)
                painter.setFont(tag_font)
                fm = painter.fontMetrics()
                tag_w = float(fm.horizontalAdvance(tag) + 8)
                tag_h = float(fm.height() + 2)
                tag_x = max(rect_f.left(), min(bx1, rect_f.right() - tag_w))
                tag_y = by1 - tag_h if (by1 - tag_h) >= rect_f.top() else (by1 + 1.0)
                tag_rect = QRectF(tag_x, tag_y, tag_w, tag_h)
                painter.fillRect(tag_rect, QColor(200, 93, 59, 210))
                painter.setPen(QColor(Palette.TEXT_PRIMARY))
                painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag)

    # Pre-map body points 0..21
    body_pts: list[QPointF | None] = []
    for idx in range(22):
        px = float(joints_2d_frame[idx][0])
        py = float(joints_2d_frame[idx][1])
        body_pts.append(_map_pt(px, py) if (math.isfinite(px) and math.isfinite(py)) else None)

    # Draw SMPL-X limb connections (0..21)
    left_pen = QPen(QColor(Palette.ACCENT), 2.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    right_pen = QPen(QColor(Palette.SUCCESS), 2.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    spine_pen = QPen(QColor(Palette.BRASS), 2.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)

    for a, b in SMPLX_BODY_EDGES:
        pa = body_pts[a]
        pb = body_pts[b]
        if pa is None or pb is None:
            continue
        if (a, b) in SMPLX_LEFT_EDGE_SET:
            painter.setPen(left_pen)
        elif (a, b) in SMPLX_RIGHT_EDGE_SET:
            painter.setPen(right_pen)
        else:
            painter.setPen(spine_pen)
        painter.drawLine(pa, pb)

    # Subtle hand keypoints (25..54)
    hand_end = min(num_joints, SMPLX_HAND_INDEX_END)
    if hand_end > SMPLX_HAND_INDEX_START:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(200, 164, 93, 185))
        for idx in range(SMPLX_HAND_INDEX_START, hand_end):
            px = float(joints_2d_frame[idx][0])
            py = float(joints_2d_frame[idx][1])
            if math.isfinite(px) and math.isfinite(py):
                painter.drawEllipse(_map_pt(px, py), 1.6, 1.6)

    # Body joint markers (0..21)
    painter.setPen(QPen(QColor(Palette.BG_APP), 1.0))
    painter.setBrush(QColor(Palette.TEXT_PRIMARY))
    for pt in body_pts:
        if pt is not None:
            painter.drawEllipse(pt, 2.8, 2.8)

    painter.restore()


def _format_timecode(seconds: float) -> str:
    clamped = max(0.0, seconds)
    mins = int(clamped // 60)
    secs = clamped % 60.0
    return f"{mins:02d}:{secs:04.1f}"


class PosePreviewCanvas(QFrame):
    """Aspect-preserved (16:9) dark studio canvas rendering 2D pose projection or empty placeholder."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StageSurface")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(300)

        self._landmarks: tuple[tuple[float, float, float], ...] | None = None
        self._source_title: str = "No Video Loaded"
        self._dancer_label: str = "Auto / Primary"
        self._frame_idx: int = 0
        self._total_frames: int = 0
        self._fps: float = 30.0
        self._video_path: Path | None = None

        # ExMR paired video + SMPL-X 2D overlay state
        self._cv2: Any = None
        self._video_cap: Any = None
        self._last_read_idx: int = -1
        self._video_frame_count: int = 0
        self._video_frame_size: tuple[int, int] = (0, 0)
        self._cached_frame_idx: int = -1
        self._cached_video_pixmap: QPixmap | None = None
        self._exmr_joints_2d: Any = None
        self._exmr_bbx_xyxy: Any = None
        self._overlay_enabled: bool = True

    def _get_cv2(self) -> Any:
        if self._cv2 is None:
            try:
                import cv2  # type: ignore[import-not-found]
            except ImportError:
                return None
            self._cv2 = cv2
        return self._cv2

    def release_capture(self) -> None:
        if self._video_cap is not None:
            try:
                self._video_cap.release()
            except Exception:
                pass
            self._video_cap = None
            self._last_read_idx = -1

    def set_overlay_enabled(self, enabled: bool) -> None:
        self._overlay_enabled = bool(enabled)
        self.update()

    def set_exmr_data(
        self,
        video_path: Path | None,
        joints_2d: Any,
        bbx_xyxy: Any = None,
        source_title: str = "",
    ) -> None:
        """Attach an ExMR clip's 2D joints/bbox and optional paired video for synced playback."""
        self.release_capture()
        self._landmarks = None
        self._video_path = Path(video_path) if video_path is not None else None
        self._video_frame_count = 0
        self._video_frame_size = (0, 0)
        self._cached_frame_idx = -1
        self._cached_video_pixmap = None
        self._exmr_joints_2d = joints_2d
        self._exmr_bbx_xyxy = bbx_xyxy
        self._frame_idx = 0
        self._source_title = source_title or (self._video_path.name if self._video_path else "ExMR 3D-Only")
        if self._video_path is not None:
            self._load_video_frame(0)
        self.update()

    def _load_video_frame(self, frame_idx: int) -> None:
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
        if read_idx == self._cached_frame_idx and self._cached_video_pixmap is not None:
            return

        delta = read_idx - self._last_read_idx
        if delta == 1:
            pass
        elif 2 <= delta <= 4:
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
        src_h, src_w = frame_bgr.shape[:2]
        self._video_frame_size = (int(src_w), int(src_h))
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        qimage = QImage(rgb.data, src_w, src_h, int(rgb.strides[0]), QImage.Format.Format_RGB888).copy()
        self._cached_video_pixmap = QPixmap.fromImage(qimage)
        self._cached_frame_idx = read_idx

    def set_frame_state(
        self,
        pose_frame: PoseFrame | None,
        frame_idx: int,
        total_frames: int,
        fps: float,
        source_title: str,
        dancer_label: str,
    ) -> None:
        """Update rendered skeleton landmarks and HUD overlay telemetry."""
        self._landmarks = pose_frame.landmarks_3d if pose_frame is not None else None
        self._frame_idx = frame_idx
        self._total_frames = total_frames
        self._fps = fps
        self._source_title = source_title
        self._dancer_label = dancer_label
        if self._exmr_joints_2d is not None and self._video_path is not None:
            self._load_video_frame(frame_idx)
        self.update()

    def set_video_path(self, path: Path | None) -> None:
        """Store selected raw video file path for preview metadata."""
        self.release_capture()
        self._exmr_joints_2d = None
        self._exmr_bbx_xyxy = None
        self._cached_frame_idx = -1
        self._cached_video_pixmap = None
        self._video_frame_size = (0, 0)
        self._video_frame_count = 0
        self._video_path = path
        self.update()

    def clear_preview(self) -> None:
        """Reset canvas back to placeholder state."""
        self.release_capture()
        self._landmarks = None
        self._exmr_joints_2d = None
        self._exmr_bbx_xyxy = None
        self._cached_frame_idx = -1
        self._cached_video_pixmap = None
        self._video_frame_size = (0, 0)
        self._video_frame_count = 0
        self._frame_idx = 0
        self._total_frames = 0
        self._source_title = "No Video Loaded"
        self.update()

    def _compute_aspect_rect(self) -> QRectF:
        margin = 10.0
        avail_w = max(80.0, self.width() - 2.0 * margin)
        avail_h = max(60.0, self.height() - 2.0 * margin)
        target_ratio = 16.0 / 9.0
        if avail_w / avail_h > target_ratio:
            rect_h = avail_h
            rect_w = rect_h * target_ratio
        else:
            rect_w = avail_w
            rect_h = rect_w / target_ratio
        left = (self.width() - rect_w) * 0.5
        top = (self.height() - rect_h) * 0.5
        return QRectF(left, top, rect_w, rect_h)

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        stage = self._compute_aspect_rect()

        # Inner 16:9 viewport fill + frame border
        painter.setPen(QPen(QColor(Palette.BORDER), 1.0))
        painter.setBrush(QColor("#0D1017"))
        painter.drawRoundedRect(stage, 8.0, 8.0)

        # Subtle studio perspective grid inside stage
        grid_pen = QPen(QColor("#1A1F2B"), 1.0)
        painter.setPen(grid_pen)
        cols = 6
        rows = 4
        for c in range(1, cols):
            x = stage.left() + (stage.width() * c / cols)
            painter.drawLine(int(x), int(stage.top() + 8), int(x), int(stage.bottom() - 8))
        for r in range(1, rows):
            y = stage.top() + (stage.height() * r / rows)
            painter.drawLine(int(stage.left() + 8), int(y), int(stage.right() - 8), int(y))

        # Ground baseline inside stage
        floor_y = stage.top() + stage.height() * 0.84
        painter.setPen(QPen(QColor("#2A3142"), 1.5))
        painter.drawLine(int(stage.left() + 24), int(floor_y), int(stage.right() - 24), int(floor_y))

        if self._exmr_joints_2d is not None:
            self._paint_exmr_stage(painter, stage)
        elif self._landmarks:
            self._paint_skeleton(painter, stage)
        else:
            self._paint_placeholder(painter, stage)

        self._paint_hud(painter, stage)
        painter.end()

    def _paint_exmr_stage(self, painter: QPainter, stage: QRectF) -> None:
        joints_frame = (
            self._exmr_joints_2d[self._frame_idx]
            if 0 <= self._frame_idx < len(self._exmr_joints_2d)
            else None
        )
        bbx_frame = (
            self._exmr_bbx_xyxy[self._frame_idx]
            if self._exmr_bbx_xyxy is not None and 0 <= self._frame_idx < len(self._exmr_bbx_xyxy)
            else None
        )
        if self._cached_video_pixmap is not None and not self._cached_video_pixmap.isNull():
            stage_rect = stage.toRect()
            fitted = self._cached_video_pixmap.size().scaled(
                stage_rect.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
            )
            x = stage_rect.x() + (stage_rect.width() - fitted.width()) // 2
            y = stage_rect.y() + (stage_rect.height() - fitted.height()) // 2
            target_rect = QRect(x, y, fitted.width(), fitted.height())
            painter.drawPixmap(target_rect, self._cached_video_pixmap)
            if self._overlay_enabled and joints_frame is not None:
                draw_smplx_2d_overlay(
                    painter,
                    target_rect,
                    joints_frame,
                    self._video_frame_size,
                    bbx_frame,
                    show_bbox=True,
                )
        elif self._overlay_enabled and joints_frame is not None:
            draw_smplx_2d_overlay(
                painter,
                stage.adjusted(16.0, 28.0, -16.0, -16.0),
                joints_frame,
                None,
                None,
                show_bbox=False,
            )

    def _paint_placeholder(self, painter: QPainter, stage: QRectF) -> None:
        painter.setPen(QColor(Palette.TEXT_PRIMARY))
        title_font = QFont("Segoe UI", 11, QFont.Weight.DemiBold)
        painter.setFont(title_font)

        if self._video_path is not None:
            headline = f"Video Staged: {self._video_path.name}"
            detail = (
                "Click 'Analyze' or pick a Demo Sequence to preview synchronized 2D/3D choreography.\n"
                "Full YOLO + MediaPipe extraction connects in Phase 2."
            )
        else:
            headline = "Video & 2D Pose Preview Stage (16:9)"
            detail = (
                "Load a dance video or select a Moroccan dance sample above,\n"
                "then click 'Analyze' to inspect synchronized 2D landmarks and 3D motion."
            )

        center_rect = QRectF(stage.left() + 24, stage.top() + 30, stage.width() - 48, stage.height() - 60)
        painter.drawText(center_rect, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, f"{headline}\n\n{detail}")

    def _paint_skeleton(self, painter: QPainter, stage: QRectF) -> None:
        assert self._landmarks is not None
        cx = stage.center().x()
        cy = stage.top() + stage.height() * 0.50
        scale = min(stage.width(), stage.height()) * 0.44

        projected: list[tuple[float, float]] = []
        min_x = float("inf")
        max_x = float("-inf")
        min_y = float("inf")
        max_y = float("-inf")

        for x, y, _z in self._landmarks:
            px = cx + x * scale
            py = cy + y * scale
            projected.append((px, py))
            min_x = min(min_x, px)
            max_x = max(max_x, px)
            min_y = min(min_y, py)
            max_y = max(max_y, py)

        # Simulated tracker bounding box around target dancer
        if min_x < max_x and min_y < max_y:
            pad = 16.0
            bbox = QRectF(min_x - pad, min_y - pad, (max_x - min_x) + 2 * pad, (max_y - min_y) + 2 * pad)
            box_pen = QPen(QColor(Palette.ACCENT), 1.2, Qt.PenStyle.DashLine)
            painter.setPen(box_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(bbox, 6.0, 6.0)

            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.setPen(QColor("#C4B5FD"))
            painter.drawText(
                QRectF(bbox.left(), max(stage.top() + 6, bbox.top() - 18), 160, 16),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"TARGET: {self._dancer_label.upper()}",
            )

        # Draw anatomical edges
        for idx_a, idx_b in POSE_SKELETON_EDGES:
            if idx_a >= len(projected) or idx_b >= len(projected):
                continue
            ax, ay = projected[idx_a]
            bx, by = projected[idx_b]

            if idx_a in LEFT_LANDMARKS and idx_b in LEFT_LANDMARKS:
                color = Palette.ACCENT
            elif idx_a <= 10 and idx_b <= 10:
                color = Palette.GOLD
            elif idx_a in {11, 12, 23, 24} and idx_b in {11, 12, 23, 24}:
                color = Palette.CRIMSON
            else:
                color = Palette.SUCCESS

            painter.setPen(QPen(QColor(color), 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(int(ax), int(ay), int(bx), int(by))

        # Draw joint dots
        for idx, (px, py) in enumerate(projected):
            is_major = idx in {0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28}
            radius = 4.0 if is_major else 2.2
            fill = Palette.TEXT_PRIMARY if is_major else Palette.TEXT_SECONDARY
            painter.setPen(QPen(QColor("#0D1017"), 1.0))
            painter.setBrush(QColor(fill))
            painter.drawEllipse(QRectF(px - radius, py - radius, radius * 2.0, radius * 2.0))

    def _paint_hud(self, painter: QPainter, stage: QRectF) -> None:
        painter.setFont(QFont("Cascadia Code", 9))
        painter.setPen(QColor(Palette.TEXT_SECONDARY))
        top_rect = QRectF(stage.left() + 12, stage.top() + 8, stage.width() - 24, 20)
        painter.drawText(top_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._source_title)

        frame_label = (
            f"Frame {self._frame_idx + 1:03d}/{self._total_frames:03d}  |  {self._fps:.0f} FPS"
            if self._total_frames > 0
            else "Idle"
        )
        painter.drawText(top_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, frame_label)


class StudioWorkspace(QWidget):
    """Primary Moroccan Dance AI studio workspace (left 2D pose + right 3D viewer + bottom summary)."""

    stage_changed = Signal(int)
    log_message = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kinematics = SkeletonKinematics()
        self._sequence: KinematicsSequence | None = None
        self._exmr_clip: ExMRClip | None = None
        self._selected_video: Path | None = None
        self._last_exmr_dir: Path | None = None
        self._analysis_step: int = 0

        self._analysis_timer = QTimer(self)
        self._analysis_timer.setInterval(260)
        self._analysis_timer.timeout.connect(self._advance_analysis_step)

        self._class_bars: dict[str, QProgressBar] = {}
        self._class_pct_labels: dict[str, QLabel] = {}
        self._movement_pills: list[QLabel] = []

        self._build_ui()
        self._wire_signals()

        # Preload default sample in paused state so user can scrub or analyze immediately
        self.load_demo_sample("ahidous", auto_play=False, mark_analyzed=False)

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(16, 12, 16, 14)
        root_layout.setSpacing(12)

        # Dual-pane main stage (Left 2D Preview + Right Live 3D Character)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(6)

        left_card = self._build_left_video_panel()
        right_card = self._build_right_3d_panel()

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        root_layout.addWidget(splitter, 1)

        # Bottom prediction & movement summary strip
        root_layout.addWidget(self._build_bottom_summary_strip())

    def _build_left_video_panel(self) -> QWidget:
        card = create_card(
            title="Input Video & 2D Pose Preview",
            subtitle="Target dancer selection, skeleton overlay, and timeline scrubber",
            badge_text="Stage 1-2",
            badge_variant="neutral",
            parent=self,
        )
        self.video_card_badge = card.header_badge

        # Source & dancer controls
        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(8)

        self.load_video_btn = QPushButton("Load Video…", card)
        self.load_video_btn.setProperty("variant", "secondary")
        self.load_video_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.load_video_btn.clicked.connect(self._on_load_video_clicked)
        controls.addWidget(self.load_video_btn)

        self.import_exmr_btn = QPushButton("Import ExMR (.npz)", card)
        self.import_exmr_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_exmr_btn.setToolTip("Import offline ExMR results.npz into synced 2D/3D playback")
        self.import_exmr_btn.setStyleSheet(
            f"QPushButton {{ background-color: {Palette.BG_SURFACE}; color: {Palette.TEXT_PRIMARY}; "
            f"border: 1px solid {Palette.ACCENT}; border-radius: 6px; padding: 6px 12px; font-weight: 600; }}"
            f"QPushButton:hover {{ background-color: {Palette.CRIMSON_SOFT}; border-color: {Palette.ACCENT_HOVER}; }}"
            f"QPushButton:pressed {{ background-color: {Palette.ACCENT_PRESSED}; }}"
        )
        self.import_exmr_btn.clicked.connect(self._on_import_exmr_clicked)
        controls.addWidget(self.import_exmr_btn)

        self.overlay_toggle_btn = QPushButton("Overlay", card)
        self.overlay_toggle_btn.setCheckable(True)
        self.overlay_toggle_btn.setChecked(True)
        self.overlay_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.overlay_toggle_btn.setToolTip("Toggle 2D SMPL-X skeleton and bounding box overlay")
        self.overlay_toggle_btn.setStyleSheet(
            f"QPushButton {{ background-color: {Palette.BG_SURFACE}; color: {Palette.TEXT_SECONDARY}; "
            f"border: 1px solid {Palette.BORDER}; border-radius: 6px; padding: 6px 10px; }}"
            f"QPushButton:checked {{ background-color: {Palette.CRIMSON_SOFT}; color: {Palette.TEXT_PRIMARY}; "
            f"border-color: {Palette.ACCENT}; }}"
        )
        controls.addWidget(self.overlay_toggle_btn)

        self.sample_combo = QComboBox(card)
        for key, label in SAMPLE_PRESETS:
            self.sample_combo.addItem(label, key)
        self.sample_combo.setToolTip("Preview procedural 33-landmark Moroccan dance sequences")
        self.sample_combo.currentIndexChanged.connect(self._on_sample_combo_changed)
        controls.addWidget(self.sample_combo, 1)

        self.dancer_combo = QComboBox(card)
        self.dancer_combo.addItems(["Auto / Primary", "Dancer #1 (Stub)", "Dancer #2 (Stub)"])
        self.dancer_combo.setToolTip("Target dancer track ID (powered by YOLO + ByteTrack in Phase 2)")
        controls.addWidget(self.dancer_combo)

        card.body_layout.addLayout(controls)

        # Aspect-preserved 2D pose preview stage
        self.pose_canvas = PosePreviewCanvas(card)
        self.overlay_toggle_btn.toggled.connect(self.pose_canvas.set_overlay_enabled)
        card.body_layout.addWidget(self.pose_canvas, 1)

        # Transport & scrubber row
        transport = QHBoxLayout()
        transport.setContentsMargins(0, 0, 0, 0)
        transport.setSpacing(8)

        self.play_btn = QPushButton("Play", card)
        self.play_btn.setProperty("variant", "primary")
        self.play_btn.setFixedWidth(74)
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        transport.addWidget(self.play_btn)

        self.step_back_btn = QPushButton("◀", card)
        self.step_back_btn.setProperty("variant", "ghost")
        self.step_back_btn.setFixedWidth(32)
        self.step_back_btn.setToolTip("Previous frame")
        transport.addWidget(self.step_back_btn)

        self.step_fwd_btn = QPushButton("▶", card)
        self.step_fwd_btn.setProperty("variant", "ghost")
        self.step_fwd_btn.setFixedWidth(32)
        self.step_fwd_btn.setToolTip("Next frame")
        transport.addWidget(self.step_fwd_btn)

        self.timeline_slider = QSlider(Qt.Orientation.Horizontal, card)
        self.timeline_slider.setMinimum(0)
        self.timeline_slider.setMaximum(0)
        self.timeline_slider.setEnabled(False)
        transport.addWidget(self.timeline_slider, 1)

        self.time_readout = QLabel("00:00.0 / 00:00.0 | F000/000", card)
        self.time_readout.setStyleSheet(
            f"color: {Palette.TEXT_SECONDARY}; font-family: 'Cascadia Code', 'Consolas', monospace; font-size: 11px;"
        )
        transport.addWidget(self.time_readout)

        card.body_layout.addLayout(transport)
        return card

    def _build_right_3d_panel(self) -> QWidget:
        card = create_card(
            title="Live 3D Character Viewport",
            subtitle="QtQuick3D hierarchical 13-joint Moroccan dancer rig",
            badge_text="QtQuick3D",
            badge_variant="accent",
            parent=self,
        )

        self.viewer_3d = CharacterViewer3D(parent=card)
        card.body_layout.addWidget(self.viewer_3d, 1)

        # Quick export placeholder footer inside 3D card
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 2, 0, 0)
        footer.setSpacing(8)

        self.bvh_btn = QPushButton("Export .BVH", card)
        self.bvh_btn.setProperty("variant", "secondary")
        self.bvh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.bvh_btn.clicked.connect(self._on_export_bvh_clicked)
        footer.addWidget(self.bvh_btn)

        self.blender_btn = QPushButton("Launch Blender 5.3.0", card)
        self.blender_btn.setProperty("variant", "crimson")
        self.blender_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.blender_btn.clicked.connect(self._on_launch_blender_clicked)
        footer.addWidget(self.blender_btn)

        footer.addStretch(1)

        self.rig_info_label = QLabel("13 Joints • Moroccan Attire Rig", card)
        self.rig_info_label.setObjectName("MutedText")
        footer.addWidget(self.rig_info_label)

        card.body_layout.addLayout(footer)
        return card

    def _build_bottom_summary_strip(self) -> QWidget:
        card = create_card(parent=self)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(20)

        # Left summary: detected dance + confidence %
        pred_col = QVBoxLayout()
        pred_col.setSpacing(4)

        pred_title = QLabel("DETECTED DANCE STYLE", card)
        pred_title.setStyleSheet(
            f"color: {Palette.TEXT_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 0.9px;"
        )
        pred_col.addWidget(pred_title)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(10)
        self.detected_dance_badge: StatusBadge = create_badge("Ready", variant="neutral", parent=card)
        badge_row.addWidget(self.detected_dance_badge)

        self.confidence_value_label = QLabel("--%", card)
        self.confidence_value_label.setObjectName("ConfidenceBigValue")
        badge_row.addWidget(self.confidence_value_label)
        badge_row.addStretch(1)
        pred_col.addLayout(badge_row)

        self.prediction_subtitle = QLabel("Click 'Analyze' to classify sequence & animate 3D rig", card)
        self.prediction_subtitle.setObjectName("MutedText")
        pred_col.addWidget(self.prediction_subtitle)

        row.addLayout(pred_col, 2)

        # Center summary: per-class confidence bars + detected movement pills
        center_col = QVBoxLayout()
        center_col.setSpacing(8)

        bars_grid = QGridLayout()
        bars_grid.setHorizontalSpacing(10)
        bars_grid.setVerticalSpacing(4)

        for idx, dance_name in enumerate(DANCE_CLASSES):
            lbl = QLabel(dance_name.capitalize(), card)
            lbl.setStyleSheet(f"color: {Palette.TEXT_PRIMARY}; font-weight: 600; font-size: 12px;")
            lbl.setFixedWidth(70)
            bars_grid.addWidget(lbl, idx, 0)

            bar = QProgressBar(card)
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(9)
            bar.setProperty("danceBar", dance_name)
            bars_grid.addWidget(bar, idx, 1)
            self._class_bars[dance_name] = bar

            pct = QLabel("0%", card)
            pct.setStyleSheet(f"color: {Palette.TEXT_SECONDARY}; font-family: 'Cascadia Code', monospace; font-size: 11px;")
            pct.setFixedWidth(36)
            pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            bars_grid.addWidget(pct, idx, 2)
            self._class_pct_labels[dance_name] = pct

        center_col.addLayout(bars_grid)

        # Movement pills row
        pills_row = QHBoxLayout()
        pills_row.setSpacing(6)
        pills_caption = QLabel("Movements:", card)
        pills_caption.setObjectName("MutedText")
        pills_row.addWidget(pills_caption)

        self.pills_container = QHBoxLayout()
        self.pills_container.setSpacing(6)
        pills_row.addLayout(self.pills_container)
        pills_row.addStretch(1)
        center_col.addLayout(pills_row)

        row.addLayout(center_col, 3)

        # Right action cluster
        actions_col = QVBoxLayout()
        actions_col.setSpacing(8)

        top_actions = QHBoxLayout()
        top_actions.setSpacing(8)

        self.analyze_btn = QPushButton("Analyze", card)
        self.analyze_btn.setProperty("variant", "primary")
        self.analyze_btn.setMinimumWidth(110)
        self.analyze_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.analyze_btn.clicked.connect(self.start_analysis)
        top_actions.addWidget(self.analyze_btn)

        self.reset_btn = QPushButton("Reset", card)
        self.reset_btn.setProperty("variant", "secondary")
        self.reset_btn.setMinimumWidth(88)
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.clicked.connect(self.reset_workspace)
        top_actions.addWidget(self.reset_btn)

        actions_col.addLayout(top_actions)

        self.export_blender_btn = QPushButton("Export / Blender 5.3.0", card)
        self.export_blender_btn.setProperty("variant", "crimson")
        self.export_blender_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_blender_btn.clicked.connect(self._on_launch_blender_clicked)
        actions_col.addWidget(self.export_blender_btn)

        row.addLayout(actions_col, 0)
        card.body_layout.addLayout(row)

        self._set_movement_pills(("Awaiting Analysis",))
        return card

    def _wire_signals(self) -> None:
        self.play_btn.clicked.connect(self.viewer_3d.toggle_playback)
        self.step_back_btn.clicked.connect(lambda: self._step_relative(-1))
        self.step_fwd_btn.clicked.connect(lambda: self._step_relative(1))
        self.timeline_slider.sliderPressed.connect(self.viewer_3d.begin_scrub)
        self.timeline_slider.sliderReleased.connect(self.viewer_3d.end_scrub)
        self.timeline_slider.valueChanged.connect(self._on_slider_moved)

        self.viewer_3d.frame_changed.connect(self._on_viewer_frame_changed)
        self.viewer_3d.playback_state_changed.connect(self._on_playback_state_changed)
        self.viewer_3d.status_message.connect(self.log_message)

    def _set_movement_pills(self, tags: tuple[str, ...]) -> None:
        for pill in self._movement_pills:
            self.pills_container.removeWidget(pill)
            pill.deleteLater()
        self._movement_pills.clear()

        for tag in tags:
            pill = QLabel(tag, self)
            pill.setProperty("pill", True)
            self.pills_container.addWidget(pill)
            self._movement_pills.append(pill)

    def _update_prediction_ui(
        self,
        dance_label: str,
        scores: dict[str, float],
        tags: tuple[str, ...],
        subtitle: str,
    ) -> None:
        variant_map = {
            "ahidous": "accent",
            "gnawa": "success",
            "reggada": "crimson",
        }
        if dance_label in variant_map:
            self.detected_dance_badge.set_status(dance_label.capitalize(), variant=variant_map[dance_label])
            top_score = scores.get(dance_label, 0.0)
            self.confidence_value_label.setText(f"{top_score * 100:.0f}%")
        else:
            self.detected_dance_badge.set_status("Idle / Ready", variant="neutral")
            self.confidence_value_label.setText("--%")

        for cls_name in DANCE_CLASSES:
            pct = int(round(scores.get(cls_name, 0.0) * 100.0))
            self._class_bars[cls_name].setValue(pct)
            self._class_pct_labels[cls_name].setText(f"{pct}%")

        self.prediction_subtitle.setText(subtitle)
        self._set_movement_pills(tags or ("No Tags",))

    def load_demo_sample(
        self,
        style_key: str,
        auto_play: bool = False,
        mark_analyzed: bool = False,
    ) -> None:
        """Load a synthetic 3D dance sample into both 2D pose preview and Live 3D viewport."""
        seq = self.kinematics.generate_sample_sequence(style_key, num_frames=120, fps=30.0)
        self._exmr_clip = None
        self._sequence = seq
        self.pose_canvas.set_video_path(self._selected_video)

        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setMaximum(max(0, seq.num_frames - 1))
        self.timeline_slider.setValue(0)
        self.timeline_slider.setEnabled(seq.num_frames > 1)
        self.timeline_slider.blockSignals(False)

        self.viewer_3d.load_sequence(seq, auto_play=auto_play)
        if seq.frames:
            self._on_viewer_frame_changed(0, seq.num_frames)

        if mark_analyzed:
            self._update_prediction_ui(
                dance_label=seq.dance_label,
                scores=seq.confidence_scores,
                tags=seq.movement_tags,
                subtitle=f"Demo preview classification • Source: {seq.source_name}",
            )
            self.stage_changed.emit(3)
        else:
            self._update_prediction_ui(
                dance_label="idle",
                scores={},
                tags=("Demo Staged", "Ready to Analyze"),
                subtitle=f"Loaded {seq.source_name} ({seq.num_frames} frames) — press Play or Analyze",
            )
            self.stage_changed.emit(0)

    def _on_import_exmr_clicked(self) -> None:
        downloads = Path.home() / "Downloads"
        start_dir = self._last_exmr_dir or (downloads if downloads.is_dir() else Path.cwd())
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import ExMR Motion (.npz)",
            str(start_dir),
            "ExMR Results (results.npz *.npz);;NumPy Archives (*.npz);;All Files (*)",
        )
        if not file_path:
            return
        self.load_exmr_file(Path(file_path), auto_play=True)

    def load_exmr_file(self, npz_path: Path | str, *, auto_play: bool = True) -> ExMRClip | None:
        """Load an offline ExMR `.npz` clip into synced 2D video/overlay + 3D rig playback."""
        path = Path(npz_path)
        self._last_exmr_dir = path.parent
        try:
            clip = load_exmr_npz(path)
        except Exception as exc:
            self.log_message.emit(f"Failed to load ExMR .npz '{path.name}': {exc}", "ERROR")
            return None

        paired_video = find_paired_exmr_video(path)
        self._exmr_clip = clip
        self._sequence = clip.sequence
        self._selected_video = paired_video

        source_title = (
            f"{paired_video.name} • {path.name}" if paired_video is not None else f"{path.name} (3D-only)"
        )
        self.pose_canvas.set_exmr_data(
            video_path=paired_video,
            joints_2d=clip.joints_2d,
            bbx_xyxy=clip.bbx_xyxy,
            source_title=source_title,
        )
        self.pose_canvas.set_overlay_enabled(self.overlay_toggle_btn.isChecked())

        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setMaximum(max(0, clip.sequence.num_frames - 1))
        self.timeline_slider.setValue(0)
        self.timeline_slider.setEnabled(clip.sequence.num_frames > 1)
        self.timeline_slider.blockSignals(False)

        self.viewer_3d.load_sequence(clip.sequence, auto_play=auto_play)
        if clip.sequence.frames:
            self._on_viewer_frame_changed(0, clip.sequence.num_frames)

        if self.video_card_badge is not None:
            self.video_card_badge.set_status(
                "ExMR 2D+3D" if paired_video is not None else "ExMR 3D-Only",
                variant="accent",
            )
        self._update_prediction_ui(
            dance_label="idle",
            scores={},
            tags=("ExMR SMPL-X", f"{clip.fps:.0f} FPS", "2D+3D Sync" if paired_video else "3D Only"),
            subtitle=f"Loaded {path.name} ({clip.sequence.num_frames} frames @ {clip.fps:.1f} FPS)",
        )
        self.stage_changed.emit(3)
        self.log_message.emit(
            f"Loaded ExMR clip '{path.name}' ({clip.sequence.num_frames} frames, {clip.fps:.1f} FPS"
            + (f", paired video: {paired_video.name}" if paired_video else ", 3D-only mode")
            + ").",
            "SUCCESS",
        )
        return clip

    def _on_load_video_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Moroccan Dance Video",
            str(Path.cwd() / "data" / "raw_videos"),
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)",
        )
        if not file_path:
            return
        self._exmr_clip = None
        self._selected_video = Path(file_path)
        self.pose_canvas.set_video_path(self._selected_video)
        if self.video_card_badge is not None:
            self.video_card_badge.set_status("Video Loaded", variant="success")
        self.stage_changed.emit(0)
        self.log_message.emit(
            f"Staged input video: {self._selected_video.name} (YOLO + MediaPipe extraction runs in Phase 2).",
            "INFO",
        )

    def _on_sample_combo_changed(self, index: int) -> None:
        style_key = self.sample_combo.itemData(index)
        if isinstance(style_key, str):
            self.load_demo_sample(style_key, auto_play=False, mark_analyzed=False)
            self.log_message.emit(f"Switched studio preview sequence to '{style_key}'.", "INFO")

    def _on_slider_moved(self, value: int) -> None:
        self.viewer_3d.seek_frame(value)

    def _step_relative(self, delta: int) -> None:
        if self._sequence is None or not self._sequence.frames:
            return
        self.viewer_3d.pause()
        next_idx = (self.timeline_slider.value() + delta) % self._sequence.num_frames
        self.viewer_3d.seek_frame(next_idx)

    def _on_viewer_frame_changed(self, frame_idx: int, total_frames: int) -> None:
        self.timeline_slider.blockSignals(True)
        if total_frames > 0:
            self.timeline_slider.setValue(frame_idx)
        else:
            self.timeline_slider.setValue(0)
        self.timeline_slider.blockSignals(False)

        if self._sequence and total_frames > 0:
            fps = max(1.0, self._sequence.fps)
            cur_sec = frame_idx / fps
            tot_sec = total_frames / fps
            self.time_readout.setText(
                f"{_format_timecode(cur_sec)} / {_format_timecode(tot_sec)} | F{frame_idx + 1:03d}/{total_frames:03d}"
            )
            pose_frame = self._sequence.frames[frame_idx]
            self.pose_canvas.set_frame_state(
                pose_frame=pose_frame,
                frame_idx=frame_idx,
                total_frames=total_frames,
                fps=fps,
                source_title=self._selected_video.name if self._selected_video else self._sequence.source_name,
                dancer_label=self.dancer_combo.currentText(),
            )
        else:
            self.time_readout.setText("00:00.0 / 00:00.0 | F000/000")
            self.pose_canvas.clear_preview()

    def _on_playback_state_changed(self, playing: bool) -> None:
        self.play_btn.setText("Pause" if playing else "Play")

    def start_analysis(self) -> None:
        """Run non-blocking demo pipeline progression across stages 1..4 and launch playback."""
        style_key = self.sample_combo.currentData()
        if not isinstance(style_key, str) or style_key == "idle":
            style_key = "ahidous"
            self.sample_combo.setCurrentIndex(0)

        self._analysis_step = 0
        self.analyze_btn.setEnabled(False)
        self.stage_changed.emit(0)
        self.log_message.emit("Starting preview pipeline: 1. Video -> 2. Detection -> 3. Recognition -> 4. 3D Animation", "INFO")
        self._analysis_timer.start()

    def _advance_analysis_step(self) -> None:
        self._analysis_step += 1
        if self._analysis_step < 3:
            self.stage_changed.emit(self._analysis_step)
            return

        self._analysis_timer.stop()
        self.analyze_btn.setEnabled(True)
        style_key = str(self.sample_combo.currentData() or "ahidous")
        self.load_demo_sample(style_key, auto_play=True, mark_analyzed=True)
        self.log_message.emit(
            f"Demo analysis complete: predicted '{style_key.capitalize()}' and launched synchronized 3D replay.",
            "SUCCESS",
        )

    def reset_workspace(self) -> None:
        """Stop playback, reset pipeline stage to 1, and return 3D character to smooth idle breathing."""
        self._analysis_timer.stop()
        self.analyze_btn.setEnabled(True)
        self._selected_video = None
        self._sequence = None
        self._exmr_clip = None
        self.pose_canvas.set_video_path(None)
        self.pose_canvas.clear_preview()
        if self.video_card_badge is not None:
            self.video_card_badge.set_status("Stage 1-2", variant="neutral")

        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setMaximum(0)
        self.timeline_slider.setValue(0)
        self.timeline_slider.setEnabled(False)
        self.timeline_slider.blockSignals(False)

        self.viewer_3d.reset_pose()
        self._update_prediction_ui(
            dance_label="idle",
            scores={},
            tags=("Awaiting Analysis",),
            subtitle="Workspace reset — character returned to smooth idle stance",
        )
        self.stage_changed.emit(0)
        self.log_message.emit("Studio workspace reset to idle stance.", "INFO")

    def _on_export_bvh_clicked(self) -> None:
        self.log_message.emit(
            "BVH exporter stub ready (core/bvh_exporter.py). Full Euler HIERARCHY/MOTION export activates in Phase 4.",
            "WARNING",
        )

    def _on_launch_blender_clicked(self) -> None:
        self.log_message.emit(
            "Blender 5.3.0 CLI retargeting stub ready (core/blender_retarget.py). Rigged FBX/BVH launch activates in Phase 4.",
            "WARNING",
        )
