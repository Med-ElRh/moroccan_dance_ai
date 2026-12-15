"""Live QtQuick3D character viewport widget with camera presets and sequence playback."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from PySide6.QtCore import Q_ARG, QMetaObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor
from PySide6.QtQuickWidgets import QQuickWidget
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.skeleton_kinematics import (
    KinematicsSequence,
    LoadedPoseCSV,
    PoseFrame,
    SkeletonKinematics,
    blend_pose_frames,
    build_pose_json_cache,
    build_pose_json_cache_from_arrays,
    extract_pose_arrays,
    serialize_pose_frame_json,
    smooth_pose_arrays,
)
from ui.theme import Palette, StatusBadge, create_badge, repolish

DEFAULT_SMOOTHING_PERCENT: int = 30
RENDER_FPS_CAP: int = 30
_RENDER_INTERVAL_MS: int = 33
_SMOOTHING_DEBOUNCE_MS: int = 80

CAMERA_PRESETS: tuple[tuple[str, str], ...] = (
    ("front", "Front / Normal"),
    ("side", "Side"),
    ("three_quarter", "3/4 View"),
    ("reset", "Reset Camera"),
)

_SUPPORTED_CUSTOM_MESH_SUFFIXES = frozenset({".glb", ".gltf", ".mesh"})


class CharacterViewer3D(QWidget):
    """Embedded QtQuick3D studio viewport rendering the articulated Moroccan dancer rig."""

    frame_changed = Signal(int, int)
    playback_state_changed = Signal(bool)
    camera_preset_changed = Signal(str)
    smoothing_changed = Signal(int)
    status_message = Signal(str, str)

    def __init__(
        self,
        qml_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.qml_path = (
            qml_path
            or Path(__file__).resolve().parent / "qml" / "CharacterScene.qml"
        ).resolve()

        self._sequence: KinematicsSequence | None = None
        self._current_frame_idx: int = 0
        self._playhead_frame: float = 0.0
        self._playback_start_wall: float = 0.0
        self._playback_start_frame: int = 0
        self._last_rendered_frame_idx: int = -1
        self._is_scrubbing: bool = False
        self._pose_json_cache: list[str] = []
        self._cached_raw_arrays: Any = None
        self._cached_smooth_arrays: Any = None
        self._smoothing_cache_dirty: bool = False
        self._custom_mesh_path: Path | None = None
        self._playing: bool = False
        self._3d_ready: bool = False
        self._active_preset: str = "three_quarter"
        self._playback_speed: float = 1.0
        self._smoothing_percent: int = DEFAULT_SMOOTHING_PERCENT
        self._smoothing_factor: float = DEFAULT_SMOOTHING_PERCENT / 100.0
        self._preset_buttons: dict[str, QPushButton] = {}
        self._qml_error_logged: set[str] = set()

        self._playback_timer = QTimer(self)
        self._playback_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._playback_timer.setInterval(_RENDER_INTERVAL_MS)
        self._playback_timer.timeout.connect(self._advance_frame)

        self._smoothing_rebuild_timer = QTimer(self)
        self._smoothing_rebuild_timer.setSingleShot(True)
        self._smoothing_rebuild_timer.setInterval(_SMOOTHING_DEBOUNCE_MS)
        self._smoothing_rebuild_timer.timeout.connect(self._on_smoothing_rebuild_timeout)

        self._build_ui()
        self._initialize_quick_scene()
        self.set_camera_preset("three_quarter")

    def _build_ui(self) -> None:
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(10)

        # Header controls row inside 3D panel
        controls_row = QHBoxLayout()
        controls_row.setContentsMargins(0, 0, 0, 0)
        controls_row.setSpacing(6)

        for preset_key, preset_label in CAMERA_PRESETS:
            btn = QPushButton(preset_label, self)
            btn.setProperty("preset", True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, key=preset_key: self.set_camera_preset(key))
            controls_row.addWidget(btn)
            self._preset_buttons[preset_key] = btn

        controls_row.addStretch(1)
        root_layout.addLayout(controls_row)

        # Viewport stage frame
        stage_frame = QFrame(self)
        stage_frame.setObjectName("StageSurface")
        stage_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        stage_layout = QVBoxLayout(stage_frame)
        stage_layout.setContentsMargins(2, 2, 2, 2)
        stage_layout.setSpacing(0)

        self.viewport_stack = QStackedWidget(stage_frame)
        self.viewport_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.viewport_stack.setMinimumSize(300, 220)

        self.quick_widget: QQuickWidget | None = None
        try:
            self.quick_widget = QQuickWidget(self.viewport_stack)
            self.quick_widget.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Expanding,
            )
            self.quick_widget.setMinimumSize(300, 220)
            self.quick_widget.setResizeMode(QQuickWidget.ResizeMode.SizeRootObjectToView)
            self.quick_widget.setClearColor(QColor(Palette.BG_APP))
            self.quick_widget.statusChanged.connect(self._on_quick_status_changed)
            self.viewport_stack.addWidget(self.quick_widget)
        except Exception as exc:
            self.quick_widget = None
            self._fallback_reason = str(exc)
        else:
            self._fallback_reason = "QtQuick3D scene could not initialize."

        self.fallback_widget = self._build_fallback_widget()
        self.viewport_stack.addWidget(self.fallback_widget)

        stage_layout.addWidget(self.viewport_stack)
        root_layout.addWidget(stage_frame, 1)

        # Compact bottom playback & status line
        hint_row = QHBoxLayout()
        hint_row.setContentsMargins(2, 0, 2, 0)
        hint_row.setSpacing(8)

        self.play_btn = QPushButton("Play 3D", self)
        self.play_btn.setProperty("variant", "secondary")
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_btn.clicked.connect(self.toggle_playback)
        hint_row.addWidget(self.play_btn)

        self.reset_pose_btn = QPushButton("Reset Pose", self)
        self.reset_pose_btn.setProperty("variant", "ghost")
        self.reset_pose_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_pose_btn.clicked.connect(self.reset_pose)
        hint_row.addWidget(self.reset_pose_btn)

        self.hint_label = QLabel(
            "Drag to orbit • Scroll to zoom • Double-click viewport to reset camera",
            self,
        )
        self.hint_label.setObjectName("MutedText")
        self.hint_label.setMinimumWidth(0)
        self.hint_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        hint_row.addWidget(self.hint_label, 1)

        self.mode_badge: StatusBadge = create_badge("Idle Stance", variant="accent", parent=self)
        hint_row.addWidget(self.mode_badge)

        self.frame_badge = create_badge("Idle Loop", variant="neutral", parent=self, show_dot=False)
        hint_row.addWidget(self.frame_badge)
        root_layout.addLayout(hint_row)

    def _build_fallback_widget(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(28, 28, 28, 28)
        layout.setSpacing(10)
        layout.addStretch(1)

        badge = create_badge("3D Viewport Fallback", variant="warning", parent=panel)
        layout.addWidget(badge, 0, Qt.AlignmentFlag.AlignCenter)

        title = QLabel("QtQuick3D GPU Renderer Unavailable", panel)
        title.setObjectName("CardTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        self.fallback_detail_label = QLabel(
            "QtQuick3D could not initialize an OpenGL/Direct3D context on this display.\n"
            "All timeline scrubbing, pose previewing, and playback controls remain active.",
            panel,
        )
        self.fallback_detail_label.setObjectName("MutedText")
        self.fallback_detail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.fallback_detail_label.setWordWrap(True)
        layout.addWidget(self.fallback_detail_label)

        layout.addStretch(1)
        return panel

    def _initialize_quick_scene(self) -> None:
        if self.quick_widget is None:
            self._switch_to_fallback(self._fallback_reason)
            return

        if not self.qml_path.is_file():
            self._switch_to_fallback(f"Missing QML file: {self.qml_path}")
            return

        try:
            self.quick_widget.setSource(QUrl.fromLocalFile(str(self.qml_path)))
            if not self._3d_ready and self.quick_widget.status() == QQuickWidget.Status.Ready:
                self._on_quick_status_changed(QQuickWidget.Status.Ready)
        except Exception as exc:
            self._switch_to_fallback(str(exc))

    def _on_quick_status_changed(self, status: QQuickWidget.Status) -> None:
        if self.quick_widget is None:
            return
        if status == QQuickWidget.Status.Ready:
            self._3d_ready = True
            self.viewport_stack.setCurrentWidget(self.quick_widget)
            self._call_qml("setCameraPreset", self._active_preset)
            if self._custom_mesh_path is not None and self._custom_mesh_path.is_file():
                self._call_qml("setCustomMeshSource", QUrl.fromLocalFile(str(self._custom_mesh_path)).toString())
            if self._sequence and self._sequence.frames:
                self._call_qml("setIdleEnabled", False)
                self._apply_cached_frame(self._current_frame_idx)
            else:
                self._call_qml("setIdleEnabled", True)
                self.mode_badge.set_status("Idle Stance", variant="accent")
        elif status == QQuickWidget.Status.Error:
            errors = "; ".join(err.toString() for err in self.quick_widget.errors())
            self._switch_to_fallback(errors or "Unknown QML compilation error.")

    def _switch_to_fallback(self, reason: str) -> None:
        self._3d_ready = False
        self.viewport_stack.setCurrentWidget(self.fallback_widget)
        self.mode_badge.set_status("3D Fallback", variant="warning")
        self.fallback_detail_label.setText(
            "QtQuick3D could not initialize hardware 3D rendering on this display.\n"
            f"Details: {reason}"
        )
        self.status_message.emit(f"3D Viewport switched to fallback mode: {reason}", "WARNING")

    def _call_qml(self, method_name: str, *args: Any) -> bool:
        if not self._3d_ready or self.quick_widget is None:
            return False
        root_obj = self.quick_widget.rootObject()
        if root_obj is None:
            return False
        try:
            method = getattr(root_obj, method_name, None)
            if callable(method):
                method(*args)
                return True
            if args:
                q_args = [Q_ARG("QVariant", arg) for arg in args]
                return bool(QMetaObject.invokeMethod(root_obj, method_name, *q_args))
            return bool(QMetaObject.invokeMethod(root_obj, method_name))
        except Exception as exc:
            if method_name not in self._qml_error_logged:
                self._qml_error_logged.add(method_name)
                self.status_message.emit(
                    f"3D QML bridge error in '{method_name}': {exc}",
                    "WARNING",
                )
            return False

    def is_3d_ready(self) -> bool:
        """Return whether the QtQuick3D root scene loaded cleanly."""
        return self._3d_ready

    def is_playing(self) -> bool:
        """Return whether sequence playback is currently active."""
        return self._playing

    def current_frame_index(self) -> int:
        """Return the current zero-based frame index."""
        return self._current_frame_idx

    def total_frames(self) -> int:
        """Return the number of frames in the active sequence."""
        return len(self._sequence.frames) if self._sequence else 0

    def sequence(self) -> KinematicsSequence | None:
        """Return the currently loaded `KinematicsSequence`, if any."""
        return self._sequence

    def active_camera_preset(self) -> str:
        """Return the currently selected camera preset key."""
        return self._active_preset

    def custom_mesh_path(self) -> Path | None:
        """Return the active custom Quick3D/GLB mesh asset path, if configured."""
        return self._custom_mesh_path

    def set_custom_mesh_path(self, mesh_path: Path | str | None) -> bool:
        """Attach or clear an optional `.glb`/`.gltf`/`.mesh` character model in QML."""
        if mesh_path is None or str(mesh_path).strip() == "":
            self._custom_mesh_path = None
            self._call_qml("setCustomMeshSource", "")
            self.status_message.emit("Reverted 3D viewport to built-in Moroccan dancer rig.", "INFO")
            return True

        candidate = Path(mesh_path).expanduser()
        if not candidate.is_file():
            self.status_message.emit(f"Custom 3D mesh file not found: {candidate}", "WARNING")
            return False

        if candidate.suffix.lower() not in _SUPPORTED_CUSTOM_MESH_SUFFIXES:
            self.status_message.emit(
                (
                    f"Unsupported viewport mesh format '{candidate.suffix}'. "
                    "Use .glb, .gltf, or .mesh for QtQuick3D (use Blender 5.3.0 Settings for .blend/.fbx)."
                ),
                "WARNING",
            )
            return False

        resolved = candidate.resolve()
        self._custom_mesh_path = resolved
        if self._3d_ready:
            self._call_qml("setCustomMeshSource", QUrl.fromLocalFile(str(resolved)).toString())
        self.status_message.emit(f"Loaded custom 3D viewport mesh: {resolved.name}", "INFO")
        return True

    def _update_playback_interval(self) -> None:
        # Cap UI/3D render ticks at ~30 FPS (33 ms); wall-clock sync skips excess source frames.
        self._playback_timer.setInterval(_RENDER_INTERVAL_MS)

    def rebase_playback_clock(self, frame_index: int | None = None) -> None:
        """Anchor wall-clock playback timing to the current or specified frame."""
        if frame_index is not None:
            self._playback_start_frame = max(0, int(frame_index))
        else:
            self._playback_start_frame = self._current_frame_idx
        self._playback_start_wall = time.perf_counter()

    def begin_scrub(self) -> None:
        """Hold timer stepping while the user actively drags the timeline scrubber."""
        self._is_scrubbing = True
        self.rebase_playback_clock()

    def end_scrub(self) -> None:
        """Release scrubber lock and rebase wall-clock playback to the scrubbed frame."""
        self._is_scrubbing = False
        self.rebase_playback_clock()

    def set_playback_speed(self, speed: float) -> None:
        """Set playback speed multiplier (clamped to 0.25x..2.0x) and rebase wall-clock sync."""
        self._playback_speed = max(0.25, min(2.0, float(speed)))
        self.rebase_playback_clock()
        self._update_playback_interval()

    def smoothing_percent(self) -> int:
        """Return active 3D motion smoothing percentage (`0` = raw, `100` = full smoothing)."""
        return self._smoothing_percent

    def _frame_at(self, frame_idx: int) -> PoseFrame:
        """Resolve a single pose frame blended between raw (0%) and smoothed (100%)."""
        assert self._sequence is not None and self._sequence.frames
        total = len(self._sequence.frames)
        idx = max(0, min(int(frame_idx), total - 1))
        raw_list = (
            self._sequence.raw_frames
            if len(self._sequence.raw_frames) == total
            else self._sequence.frames
        )
        smooth_list = (
            self._sequence.smoothed_frames
            if len(self._sequence.smoothed_frames) == total
            else self._sequence.frames
        )
        return blend_pose_frames(raw_list[idx], smooth_list[idx], self._smoothing_factor)

    def _rebuild_pose_json_cache(self) -> None:
        """Rebuild serialized per-frame JSON pose cache from precomputed rig poses."""
        if self._sequence is None or not self._sequence.frames:
            self._pose_json_cache = []
            self._smoothing_cache_dirty = False
            return

        if self._cached_raw_arrays is not None:
            self._pose_json_cache = build_pose_json_cache_from_arrays(
                self._cached_raw_arrays,
                self._cached_smooth_arrays,
                smoothing_factor=self._smoothing_factor,
                fps=float(self._sequence.fps),
            )
        else:
            total = len(self._sequence.frames)
            raw_list = (
                self._sequence.raw_frames
                if len(self._sequence.raw_frames) == total
                else self._sequence.frames
            )
            smooth_list = (
                self._sequence.smoothed_frames
                if len(self._sequence.smoothed_frames) == total
                else None
            )
            self._pose_json_cache = build_pose_json_cache(
                raw_list,
                smooth_list,
                smoothing_factor=self._smoothing_factor,
                fps=float(self._sequence.fps),
            )
        self._smoothing_cache_dirty = False

    def _on_smoothing_rebuild_timeout(self) -> None:
        self._rebuild_pose_json_cache()
        if self._sequence and self._sequence.frames and not self._playing:
            self._apply_cached_frame(self._current_frame_idx)

    def _apply_cached_frame(self, frame_idx: int) -> None:
        """Apply a frame from the precomputed JSON cache (or single-frame fallback during debounce)."""
        if (
            not self._smoothing_cache_dirty
            and 0 <= frame_idx < len(self._pose_json_cache)
        ):
            self._call_qml("applyPoseJson", self._pose_json_cache[frame_idx])
            return
        if self._sequence and self._sequence.frames:
            self.apply_pose_frame(self._frame_at(frame_idx))

    def set_smoothing_percent(self, percent: int) -> None:
        """Dynamically adjust 3D smoothing (`0..100`%) with debounced JSON cache rebuild."""
        clamped = max(0, min(100, int(round(percent))))
        changed = clamped != self._smoothing_percent
        if not changed and not self._smoothing_cache_dirty and self._pose_json_cache:
            return
        self._smoothing_percent = clamped
        self._smoothing_factor = clamped / 100.0

        if self._sequence and self._sequence.frames:
            self._smoothing_cache_dirty = True
            if not self._playing:
                self._apply_cached_frame(self._current_frame_idx)
            self._smoothing_rebuild_timer.start(_SMOOTHING_DEBOUNCE_MS)

        if changed:
            self.smoothing_changed.emit(clamped)

    def set_camera_preset(self, preset_name: str) -> None:
        """Apply a named camera preset (`front`, `side`, `three_quarter`, `reset`)."""
        normalized = preset_name.strip().lower()
        if normalized not in self._preset_buttons:
            normalized = "reset"
        self._active_preset = "three_quarter" if normalized == "reset" else normalized

        for key, btn in self._preset_buttons.items():
            is_active = key == normalized
            btn.setProperty("active", is_active)
            repolish(btn)

        self._call_qml("setCameraPreset", normalized)
        self.camera_preset_changed.emit(normalized)

    def set_idle_mode(self, enabled: bool) -> None:
        """Enable or disable the ambient breathing idle animation loop."""
        self._call_qml("setIdleEnabled", bool(enabled))
        if enabled:
            self.mode_badge.set_status("Idle Stance", variant="accent")
            self.frame_badge.set_status("Idle Loop", variant="neutral", show_dot=False)

    def load_sequence(
        self,
        sequence: KinematicsSequence | None,
        auto_play: bool = False,
    ) -> None:
        """Load a `KinematicsSequence`, precompute its JSON pose cache, and optionally play."""
        self.pause()
        self._smoothing_rebuild_timer.stop()
        self._smoothing_cache_dirty = False
        self._is_scrubbing = False
        self._sequence = sequence
        self._current_frame_idx = 0
        self._playhead_frame = 0.0
        self._playback_start_frame = 0
        self._playback_start_wall = time.perf_counter()
        self._last_rendered_frame_idx = -1
        self._pose_json_cache = []
        self._cached_raw_arrays = None
        self._cached_smooth_arrays = None

        if sequence is None or not sequence.frames:
            self.set_idle_mode(True)
            self.frame_changed.emit(0, 0)
            return

        total = len(sequence.frames)
        raw_list = (
            sequence.raw_frames
            if len(sequence.raw_frames) == total
            else sequence.frames
        )
        self._cached_raw_arrays = extract_pose_arrays(raw_list)
        if (
            len(sequence.smoothed_frames) == total
            and sequence.smoothed_frames is not raw_list
        ):
            self._cached_smooth_arrays = extract_pose_arrays(sequence.smoothed_frames)
        else:
            self._cached_smooth_arrays = smooth_pose_arrays(
                self._cached_raw_arrays[0],
                self._cached_raw_arrays[1],
                fps=float(sequence.fps),
            )
        self._rebuild_pose_json_cache()

        self._update_playback_interval()
        self._call_qml("setIdleEnabled", False)
        self.seek_frame(0)
        if auto_play:
            self.play()
        else:
            self.mode_badge.set_status("Paused", variant="neutral")

    def load_pose_csv(
        self,
        csv_path: Path | str,
        *,
        default_fps: float = 30.0,
        smooth: bool = True,
        auto_play: bool = True,
    ) -> tuple[LoadedPoseCSV, KinematicsSequence]:
        """Parse an exported pose CSV, convert to 3D kinematics, and play it on the rig."""
        loaded, sequence = SkeletonKinematics().load_csv_to_kinematics(
            csv_path,
            default_fps=default_fps,
            smooth=smooth,
        )
        self.load_sequence(sequence, auto_play=auto_play)
        self.status_message.emit(
            (
                f"Loaded CSV '{loaded.csv_path.name}' into 3D viewport "
                f"(label={loaded.dance_label}, frames={loaded.total_frames}, "
                f"detected={loaded.detected_frames}, fps={loaded.fps:.1f})."
            ),
            "SUCCESS",
        )
        return loaded, sequence

    def apply_pose_frame(self, frame: PoseFrame) -> None:
        """Apply a single `PoseFrame` directly to the driven Mixamo rig joints via JSON."""
        self._call_qml("applyPoseJson", serialize_pose_frame_json(frame))

    def seek_frame(self, frame_index: int) -> None:
        """Seek to a specific frame index in the active sequence and rebase wall-clock sync."""
        if self._sequence is None or not self._sequence.frames:
            self.frame_changed.emit(0, 0)
            return

        total = len(self._sequence.frames)
        clamped = max(0, min(int(frame_index), total - 1))
        self._current_frame_idx = clamped
        self._playhead_frame = float(clamped)
        self.rebase_playback_clock(clamped)

        if clamped == self._last_rendered_frame_idx and not self._smoothing_cache_dirty:
            return

        self._call_qml("setIdleEnabled", False)
        self._apply_cached_frame(clamped)
        self._last_rendered_frame_idx = clamped
        self.frame_badge.set_status(
            f"Frame {clamped + 1}/{total}",
            variant="neutral",
            show_dot=False,
        )
        self.frame_changed.emit(clamped, total)

    def play(self) -> None:
        """Start wall-clock synchronized sequence playback on the 3D rig."""
        if self._sequence is None or not self._sequence.frames:
            self.set_idle_mode(True)
            return
        self._playing = True
        self.rebase_playback_clock(self._current_frame_idx)
        self._call_qml("setIdleEnabled", False)
        self._playback_timer.start()
        self.play_btn.setText("Pause 3D")
        self.mode_badge.set_status("Playing 3D", variant="success")
        self.playback_state_changed.emit(True)

    def pause(self) -> None:
        """Pause sequence playback and rebase wall-clock sync without clearing the sequence."""
        was_playing = self._playing
        self._playing = False
        self._playback_timer.stop()
        self.rebase_playback_clock(self._current_frame_idx)
        self.play_btn.setText("Play 3D")
        if self._sequence and self._sequence.frames:
            self.mode_badge.set_status("Paused", variant="neutral")
        elif self._3d_ready:
            self.mode_badge.set_status("Idle Stance", variant="accent")
        if was_playing:
            self.playback_state_changed.emit(False)

    def toggle_playback(self) -> None:
        """Toggle between play and pause states."""
        if self._playing:
            self.pause()
        else:
            self.play()

    def reset_pose(self) -> None:
        """Stop playback, clear sequence caches, and restore idle stance."""
        self.pause()
        self._smoothing_rebuild_timer.stop()
        self._smoothing_cache_dirty = False
        self._is_scrubbing = False
        self._sequence = None
        self._current_frame_idx = 0
        self._playhead_frame = 0.0
        self._playback_start_frame = 0
        self._playback_start_wall = 0.0
        self._last_rendered_frame_idx = -1
        self._pose_json_cache = []
        self._cached_raw_arrays = None
        self._cached_smooth_arrays = None
        self._call_qml("resetPose")
        self.set_idle_mode(True)
        self.set_camera_preset("reset")
        self.frame_changed.emit(0, 0)

    def _advance_frame(self) -> None:
        if self._sequence is None or not self._sequence.frames:
            self.pause()
            return
        if self._is_scrubbing:
            return

        total = len(self._sequence.frames)
        if total <= 1:
            return

        now = time.perf_counter()
        source_fps = max(1.0, float(self._sequence.fps)) * self._playback_speed
        elapsed = max(0.0, now - self._playback_start_wall)
        target_frame = (self._playback_start_frame + int(elapsed * source_fps)) % total

        if target_frame == self._last_rendered_frame_idx:
            return

        self._current_frame_idx = target_frame
        self._playhead_frame = float(target_frame)
        self._last_rendered_frame_idx = target_frame

        self._apply_cached_frame(target_frame)
        self.frame_badge.set_status(
            f"Frame {target_frame + 1}/{total}",
            variant="neutral",
            show_dot=False,
        )
        self.frame_changed.emit(target_frame, total)
