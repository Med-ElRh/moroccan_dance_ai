"""Moroccan Dark Studio Fluent theme tokens, Khatam motif helpers, and scoped studio widgets."""

from __future__ import annotations

from dataclasses import dataclass
import math
import types
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import SimpleCardWidget, Theme, setTheme, setThemeColor


@dataclass(frozen=True)
class Palette:
    """Moroccan Dark Studio color tokens (warm obsidian + Marrakech terracotta + muted brass)."""

    BG_APP: str = "#141210"
    BG_SURFACE: str = "#1D1A17"
    BORDER: str = "#2E2924"
    ACCENT: str = "#C85D3B"
    BRASS: str = "#C8A45D"
    SUCCESS: str = "#5E9E75"
    WARNING: str = "#C8A45D"
    ERROR: str = "#C95A52"

    # Supporting surface & typography tokens
    BG_INPUT: str = "#181512"
    BG_HOVER: str = "#26221E"
    BG_STAGE: str = "#100E0C"
    ACCENT_HOVER: str = "#D46D4C"
    ACCENT_PRESSED: str = "#B24E2E"
    CRIMSON: str = "#9B3D2E"
    CRIMSON_HOVER: str = "#B24938"
    CRIMSON_SOFT: str = "#261B17"
    GOLD: str = "#C8A45D"
    TEXT_PRIMARY: str = "#F3EFEA"
    TEXT_SECONDARY: str = "#C7BFB6"
    TEXT_MUTED: str = "#9E958C"


PALETTE: dict[str, str] = {
    "BG_APP": Palette.BG_APP,
    "BG_SURFACE": Palette.BG_SURFACE,
    "BORDER": Palette.BORDER,
    "ACCENT": Palette.ACCENT,
    "BRASS": Palette.BRASS,
    "SUCCESS": Palette.SUCCESS,
    "WARNING": Palette.WARNING,
    "ERROR": Palette.ERROR,
    "BG_INPUT": Palette.BG_INPUT,
    "BG_HOVER": Palette.BG_HOVER,
    "BG_STAGE": Palette.BG_STAGE,
    "ACCENT_HOVER": Palette.ACCENT_HOVER,
    "ACCENT_PRESSED": Palette.ACCENT_PRESSED,
    "CRIMSON": Palette.CRIMSON,
    "CRIMSON_HOVER": Palette.CRIMSON_HOVER,
    "CRIMSON_SOFT": Palette.CRIMSON_SOFT,
    "GOLD": Palette.GOLD,
    "TEXT_PRIMARY": Palette.TEXT_PRIMARY,
    "TEXT_SECONDARY": Palette.TEXT_SECONDARY,
    "TEXT_MUTED": Palette.TEXT_MUTED,
}

VALID_BADGE_VARIANTS = frozenset(
    {"accent", "brass", "success", "warning", "error", "neutral", "crimson"}
)


def paint_khatam_star(
    painter: QPainter,
    cx: float,
    cy: float,
    radius: float,
    color: str | QColor = Palette.ACCENT,
    stroke_width: float = 1.5,
) -> None:
    """Draw a minimal crisp 8-pointed Moroccan Khatam geometric star (two rotated squares)."""
    if radius <= 1.0:
        return

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), float(stroke_width))
    pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    half = float(radius) / math.sqrt(2.0)

    # First axis-aligned square (corners at 45, 135, 225, 315 deg)
    square_a = QPainterPath()
    square_a.moveTo(QPointF(cx - half, cy - half))
    square_a.lineTo(QPointF(cx + half, cy - half))
    square_a.lineTo(QPointF(cx + half, cy + half))
    square_a.lineTo(QPointF(cx - half, cy + half))
    square_a.closeSubpath()
    painter.drawPath(square_a)

    # Second 45-degree rotated square (corners at 0, 90, 180, 270 deg)
    r = float(radius)
    square_b = QPainterPath()
    square_b.moveTo(QPointF(cx, cy - r))
    square_b.lineTo(QPointF(cx + r, cy))
    square_b.lineTo(QPointF(cx, cy + r))
    square_b.lineTo(QPointF(cx - r, cy))
    square_b.closeSubpath()
    painter.drawPath(square_b)
    painter.restore()


def create_khatam_icon(
    color: str = Palette.ACCENT,
    size: int = 24,
    stroke_width: float = 1.5,
) -> QIcon:
    """Render a flat 8-pointed Khatam icon for window chrome."""
    px_size = max(16, int(size))
    pixmap = QPixmap(px_size, px_size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    paint_khatam_star(
        painter,
        cx=px_size / 2.0,
        cy=px_size / 2.0,
        radius=(px_size * 0.5) - 3.0,
        color=color,
        stroke_width=stroke_width,
    )
    painter.end()
    return QIcon(pixmap)


def get_stylesheet() -> str:
    """Return scoped Moroccan Dark Studio QSS rules that never override native Fluent controls."""
    p = Palette
    return f"""
    /* ===== Safe Fallback for Plain QLabels ===== */
    QLabel {{
        color: {p.TEXT_PRIMARY};
        background-color: transparent;
    }}

    /* ===== Custom Dividers & Stage Surfaces ===== */
    QFrame#HorizontalDivider {{
        background-color: {p.BORDER};
        min-height: 1px;
        max-height: 1px;
        border: none;
    }}

    QFrame#StageSurface {{
        background-color: {p.BG_STAGE};
        border: 1px solid {p.BORDER};
        border-radius: 8px;
    }}

    QFrame#PipelineStepper {{
        background-color: {p.BG_INPUT};
        border-bottom: 1px solid {p.BORDER};
    }}

    QSplitter {{
        background: transparent;
        border: none;
    }}

    QSplitter::handle {{
        background-color: transparent;
        border-radius: 1px;
    }}

    QSplitter::handle:horizontal {{
        margin: 12px 2px;
        background-color: {p.BORDER};
    }}

    QSplitter::handle:vertical {{
        margin: 2px 12px;
        background-color: {p.BORDER};
    }}

    QSplitter::handle:hover,
    QSplitter::handle:pressed {{
        background-color: {p.ACCENT};
    }}

    QScrollArea {{
        background: transparent;
        border: none;
    }}

    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}

    QWidget#TelemetryViewport,
    QWidget#TelemetryContent {{
        background: transparent;
        border: none;
    }}

    QScrollArea#TelemetryScroll QScrollBar:vertical {{
        background: transparent;
        width: 6px;
        margin: 2px 0px;
    }}

    QScrollArea#TelemetryScroll QScrollBar::handle:vertical {{
        background: {p.BORDER};
        border-radius: 3px;
        min-height: 24px;
    }}

    QScrollArea#TelemetryScroll QScrollBar::handle:vertical:hover {{
        background: {p.ACCENT};
    }}

    QScrollArea#TelemetryScroll QScrollBar::add-line:vertical,
    QScrollArea#TelemetryScroll QScrollBar::sub-line:vertical,
    QScrollArea#TelemetryScroll QScrollBar::add-page:vertical,
    QScrollArea#TelemetryScroll QScrollBar::sub-page:vertical {{
        background: transparent;
        height: 0px;
    }}

    /* ===== Typography Hierarchy (Weights 400-600 Only) ===== */
    QLabel#SectionTitle {{
        color: {p.TEXT_PRIMARY};
        font-size: 18px;
        font-weight: 600;
    }}

    QLabel#SectionSubtitle {{
        color: {p.TEXT_SECONDARY};
        font-size: 13px;
        font-weight: 400;
    }}

    QLabel#CardTitle {{
        color: {p.TEXT_PRIMARY};
        font-size: 14px;
        font-weight: 600;
    }}

    QLabel#CardSubtitle {{
        color: {p.TEXT_MUTED};
        font-size: 12px;
        font-weight: 400;
    }}

    QLabel#MutedText {{
        color: {p.TEXT_MUTED};
        font-size: 12px;
        font-weight: 400;
    }}

    QLabel#MetricValue {{
        color: {p.TEXT_PRIMARY};
        font-size: 20px;
        font-weight: 600;
    }}

    QLabel#ConfidenceBigValue {{
        color: {p.BRASS};
        font-size: 22px;
        font-weight: 600;
    }}

    QLabel#LogHeaderTitle {{
        color: {p.TEXT_PRIMARY};
        font-size: 12px;
        font-weight: 600;
    }}

    QLabel#StepArrow {{
        color: {p.TEXT_MUTED};
        font-size: 12px;
        font-weight: 400;
        padding: 0px 2px;
    }}

    /* ===== Quiet Status Badges (No Decorative Dots or Glows) ===== */
    QLabel[badge="true"] {{
        border-radius: 6px;
        padding: 4px 8px;
        font-size: 11px;
        font-weight: 500;
        border: 1px solid {p.BORDER};
        background-color: {p.BG_INPUT};
        color: {p.TEXT_SECONDARY};
    }}

    QLabel[badge="true"][badgeVariant="accent"] {{
        background-color: #261B17;
        border: 1px solid #593225;
        color: #E79B81;
    }}

    QLabel[badge="true"][badgeVariant="brass"] {{
        background-color: #241F16;
        border: 1px solid #5A4A2B;
        color: {p.BRASS};
    }}

    QLabel[badge="true"][badgeVariant="success"] {{
        background-color: #16231B;
        border: 1px solid #2E523B;
        color: {p.SUCCESS};
    }}

    QLabel[badge="true"][badgeVariant="warning"] {{
        background-color: #241F16;
        border: 1px solid #5A4A2B;
        color: {p.BRASS};
    }}

    QLabel[badge="true"][badgeVariant="error"] {{
        background-color: #291817;
        border: 1px solid #5F2D2A;
        color: {p.ERROR};
    }}

    QLabel[badge="true"][badgeVariant="neutral"] {{
        background-color: {p.BG_INPUT};
        border: 1px solid {p.BORDER};
        color: {p.TEXT_MUTED};
    }}

    QLabel[badge="true"][badgeVariant="crimson"] {{
        background-color: #261B17;
        border: 1px solid #5A4A2B;
        color: {p.BRASS};
    }}

    /* ===== Pipeline Stepper Pills (Muted Brass Active Highlight) ===== */
    QPushButton#StepPill {{
        background-color: {p.BG_SURFACE};
        border: 1px solid {p.BORDER};
        border-radius: 6px;
        padding: 4px 12px;
        font-size: 12px;
        font-weight: 500;
        color: {p.TEXT_SECONDARY};
    }}

    QPushButton#StepPill:hover {{
        background-color: {p.BG_HOVER};
        border-color: #3E3730;
        color: {p.TEXT_PRIMARY};
    }}

    QPushButton#StepPill[stepState="active"] {{
        background-color: #241F16;
        border: 1px solid {p.BRASS};
        color: {p.BRASS};
        font-weight: 600;
    }}

    QPushButton#StepPill[stepState="completed"] {{
        background-color: #16231B;
        border: 1px solid #2E523B;
        color: {p.SUCCESS};
    }}

    QPushButton#StepPill[stepState="pending"] {{
        background-color: {p.BG_SURFACE};
        border: 1px solid {p.BORDER};
        color: {p.TEXT_MUTED};
    }}

    /* ===== Scoped Viewport QPushButton Rules (ui/viewer_3d.py Controls) ===== */
    QPushButton[preset="true"] {{
        background-color: {p.BG_INPUT};
        border: 1px solid {p.BORDER};
        color: {p.TEXT_SECONDARY};
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 500;
    }}

    QPushButton[preset="true"]:hover {{
        background-color: {p.BG_HOVER};
        color: {p.TEXT_PRIMARY};
    }}

    QPushButton[preset="true"][active="true"] {{
        background-color: #261B17;
        border: 1px solid {p.ACCENT};
        color: {p.TEXT_PRIMARY};
    }}

    QPushButton[variant="secondary"] {{
        background-color: {p.BG_SURFACE};
        border: 1px solid {p.BORDER};
        color: {p.TEXT_PRIMARY};
        border-radius: 6px;
        padding: 5px 12px;
        font-size: 12px;
        font-weight: 500;
    }}

    QPushButton[variant="secondary"]:hover {{
        background-color: {p.BG_HOVER};
        border-color: {p.ACCENT};
    }}

    QPushButton[variant="ghost"] {{
        background-color: transparent;
        border: 1px solid transparent;
        color: {p.TEXT_SECONDARY};
        border-radius: 6px;
        padding: 5px 10px;
        font-size: 12px;
        font-weight: 500;
    }}

    QPushButton[variant="ghost"]:hover {{
        background-color: {p.BG_HOVER};
        color: {p.TEXT_PRIMARY};
    }}

    /* ===== Collapsible Bottom Log Drawer ===== */
    QFrame#LogDrawer {{
        background-color: {p.BG_SURFACE};
        border-top: 1px solid {p.BORDER};
    }}

    QFrame#LogHeader {{
        background-color: {p.BG_SURFACE};
    }}

    QPlainTextEdit#LogConsole {{
        background-color: {p.BG_APP};
        color: {p.TEXT_SECONDARY};
        border: 1px solid {p.BORDER};
        border-radius: 8px;
        padding: 8px 10px;
        font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
        font-size: 12px;
    }}
    """


def repolish(widget: QWidget) -> None:
    """Re-evaluate QSS rules after dynamic property changes."""
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


def apply_theme(app: QApplication) -> None:
    """Configure Fluent Dark Studio theme, Marrakech Terracotta accent, QPalette, and scoped QSS."""
    setTheme(Theme.DARK, save=False)
    setThemeColor(Palette.ACCENT, save=False)

    qt_palette = app.palette()
    qt_palette.setColor(QPalette.ColorRole.Window, QColor(Palette.BG_APP))
    qt_palette.setColor(QPalette.ColorRole.Base, QColor(Palette.BG_SURFACE))
    qt_palette.setColor(QPalette.ColorRole.AlternateBase, QColor(Palette.BG_INPUT))
    qt_palette.setColor(QPalette.ColorRole.WindowText, QColor(Palette.TEXT_PRIMARY))
    qt_palette.setColor(QPalette.ColorRole.Text, QColor(Palette.TEXT_PRIMARY))
    qt_palette.setColor(QPalette.ColorRole.ButtonText, QColor(Palette.TEXT_PRIMARY))
    qt_palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(Palette.TEXT_MUTED))
    qt_palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(Palette.TEXT_MUTED))
    qt_palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(Palette.TEXT_MUTED))
    qt_palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(Palette.TEXT_MUTED))
    app.setPalette(qt_palette)

    base_font = QFont("Segoe UI", 10)
    base_font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    app.setFont(base_font)
    app.setStyleSheet(get_stylesheet())


class StatusBadge(QLabel):
    """Quiet semantic text badge supporting Moroccan Dark Studio status variants."""

    def __init__(
        self,
        text: str,
        variant: str = "neutral",
        show_dot: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("badge", True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_status(text=text, variant=variant, show_dot=show_dot)

    def set_status(
        self,
        text: str,
        variant: str = "neutral",
        show_dot: bool = False,
    ) -> None:
        """Update badge text and semantic color variant without decorative status dots."""
        _ = show_dot
        normalized_variant = variant if variant in VALID_BADGE_VARIANTS else "neutral"
        self.setText(text)
        self.setProperty("badgeVariant", normalized_variant)
        repolish(self)


def create_badge(
    text: str,
    variant: str = "neutral",
    parent: QWidget | None = None,
    show_dot: bool = False,
) -> StatusBadge:
    """Factory helper for creating a quiet StatusBadge."""
    return StatusBadge(text=text, variant=variant, show_dot=show_dot, parent=parent)


class StudioSimpleCard(SimpleCardWidget):
    """Warm obsidian SimpleCardWidget (#1D1A17 surface, 1px #2E2924 border, 12px radius)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setBorderRadius(12)

    def paintEvent(self, e: object) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(QColor(Palette.BG_SURFACE))
        painter.setPen(QPen(QColor(Palette.BORDER), 1.0))
        r = float(self.borderRadius)
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), r, r)


class CardWidget(StudioSimpleCard):
    """Fluent Studio surface card with 20px padding, optional header, divider, and body layout."""

    def __init__(
        self,
        title: str | None = None,
        subtitle: str | None = None,
        badge_text: str | None = None,
        badge_variant: str = "neutral",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(20, 16, 20, 16)
        root_layout.setSpacing(12)

        self.header_layout: QHBoxLayout | None = None
        self.header_badge: StatusBadge | None = None
        self.badge: StatusBadge | None = None

        if title or subtitle or badge_text:
            header_row = QHBoxLayout()
            self.header_layout = header_row
            header_row.setContentsMargins(0, 0, 0, 0)
            header_row.setSpacing(12)

            title_col = QVBoxLayout()
            title_col.setContentsMargins(0, 0, 0, 0)
            title_col.setSpacing(4)

            if title:
                title_label = QLabel(title, self)
                title_label.setObjectName("CardTitle")
                title_col.addWidget(title_label)

            if subtitle:
                subtitle_label = QLabel(subtitle, self)
                subtitle_label.setObjectName("CardSubtitle")
                subtitle_label.setWordWrap(True)
                title_col.addWidget(subtitle_label)

            header_row.addLayout(title_col, 1)

            if badge_text:
                self.header_badge = create_badge(
                    text=badge_text,
                    variant=badge_variant,
                    parent=self,
                )
                self.badge = self.header_badge
                header_row.addWidget(
                    self.header_badge,
                    0,
                    Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight,
                )

            root_layout.addLayout(header_row)

            divider = QFrame(self)
            divider.setObjectName("HorizontalDivider")
            root_layout.addWidget(divider)

        self.body_layout = QVBoxLayout()
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(12)
        root_layout.addLayout(self.body_layout, 1)


def create_card(
    title: str | None = None,
    subtitle: str | None = None,
    badge_text: str | None = None,
    badge_variant: str = "neutral",
    parent: QWidget | None = None,
) -> CardWidget:
    """Factory helper for creating a styled Fluent CardWidget."""
    return CardWidget(
        title=title,
        subtitle=subtitle,
        badge_text=badge_text,
        badge_variant=badge_variant,
        parent=parent,
    )


def create_section_header(
    title: str,
    subtitle: str = "",
    parent: QWidget | None = None,
) -> QWidget:
    """Create a calm section title + subtitle header block on a 4px spacing grid."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 4)
    layout.setSpacing(4)

    title_label = QLabel(title, container)
    title_label.setObjectName("SectionTitle")
    layout.addWidget(title_label)

    if subtitle:
        subtitle_label = QLabel(subtitle, container)
        subtitle_label.setObjectName("SectionSubtitle")
        subtitle_label.setWordWrap(True)
        layout.addWidget(subtitle_label)

    return container


def _paint_title_bar_button(btn: Any, kind: str, event: Any) -> None:
    """Paint a compact rounded-pill window control button in Moroccan Dark Studio colors."""
    _ = event
    painter = QPainter(btn)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    color, bg_color = btn._getColors()

    if bg_color.alpha() > 0:
        painter.setBrush(bg_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(QRectF(btn.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6.0, 6.0)

    painter.setBrush(Qt.BrushStyle.NoBrush)
    pen = QPen(color, 1.2)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)

    cx = btn.width() * 0.5
    cy = btn.height() * 0.5

    if kind == "min":
        painter.drawLine(QPointF(cx - 5.0, cy), QPointF(cx + 5.0, cy))
    elif kind == "max":
        if getattr(btn, "_isMax", False):
            # Stacked restore squares
            front = QRectF(cx - 4.5, cy - 2.5, 7.5, 7.5)
            painter.drawRect(front)
            back = QPainterPath(QPointF(cx - 2.5, cy - 2.5))
            back.lineTo(QPointF(cx - 2.5, cy - 4.5))
            back.lineTo(QPointF(cx + 5.0, cy - 4.5))
            back.lineTo(QPointF(cx + 5.0, cy + 3.0))
            back.lineTo(QPointF(cx + 3.0, cy + 3.0))
            painter.drawPath(back)
        else:
            painter.drawRect(QRectF(cx - 4.5, cy - 4.5, 9.0, 9.0))
    else:
        painter.drawLine(QPointF(cx - 4.5, cy - 4.5), QPointF(cx + 4.5, cy + 4.5))
        painter.drawLine(QPointF(cx + 4.5, cy - 4.5), QPointF(cx - 4.5, cy + 4.5))


def style_fluent_title_bar(title_bar: QWidget) -> None:
    """Theme and inset native FluentTitleBar window controls without replacing TitleBarButton instances."""
    p = Palette
    title_bar.setFixedHeight(48)
    title_bar.setStyleSheet(
        f"""
        FluentTitleBar {{
            background-color: transparent;
        }}
        FluentTitleBar > QLabel#titleLabel {{
            background: transparent;
            color: {p.TEXT_PRIMARY};
            font-size: 13px;
            font-weight: 600;
            padding: 0 4px;
        }}
        MinimizeButton, MaximizeButton {{
            qproperty-normalColor: {p.TEXT_MUTED};
            qproperty-hoverColor: {p.TEXT_PRIMARY};
            qproperty-pressedColor: {p.TEXT_PRIMARY};
            qproperty-normalBackgroundColor: transparent;
            qproperty-hoverBackgroundColor: {p.BG_HOVER};
            qproperty-pressedBackgroundColor: {p.BORDER};
            margin: 0px;
            padding: 0px;
            border: none;
            border-radius: 6px;
        }}
        CloseButton {{
            qproperty-normalColor: {p.TEXT_MUTED};
            qproperty-hoverColor: {p.TEXT_PRIMARY};
            qproperty-pressedColor: {p.TEXT_PRIMARY};
            qproperty-normalBackgroundColor: transparent;
            qproperty-hoverBackgroundColor: {p.ACCENT};
            qproperty-pressedBackgroundColor: #A4472A;
            margin: 0px;
            padding: 0px;
            border: none;
            border-radius: 6px;
        }}
        """
    )

    normal_icon = QColor(p.TEXT_MUTED)
    active_icon = QColor(p.TEXT_PRIMARY)
    transparent_bg = QColor(0, 0, 0, 0)

    button_specs: tuple[tuple[str, str, QColor, QColor], ...] = (
        ("minBtn", "min", QColor(p.BG_HOVER), QColor(p.BORDER)),
        ("maxBtn", "max", QColor(p.BG_HOVER), QColor(p.BORDER)),
        ("closeBtn", "close", QColor(p.ACCENT), QColor("#A4472A")),
    )
    for attr_name, kind, hover_bg, pressed_bg in button_specs:
        btn = getattr(title_bar, attr_name, None)
        if btn is None:
            continue
        btn.setFixedSize(34, 28)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setNormalColor(normal_icon)
        btn.setHoverColor(active_icon)
        btn.setPressedColor(active_icon)
        btn.setNormalBackgroundColor(transparent_bg)
        btn.setHoverBackgroundColor(hover_bg)
        btn.setPressedBackgroundColor(pressed_bg)
        btn.paintEvent = types.MethodType(
            lambda self_btn, event, button_kind=kind: _paint_title_bar_button(self_btn, button_kind, event),
            btn,
        )

    h_layout = getattr(title_bar, "hBoxLayout", None)
    if h_layout is not None:
        h_layout.setContentsMargins(0, 0, 0, 0)

    v_layout = getattr(title_bar, "vBoxLayout", None)
    if v_layout is not None:
        v_layout.setContentsMargins(0, 0, 0, 0)

    btn_layout = getattr(title_bar, "buttonLayout", None)
    if btn_layout is not None:
        btn_layout.setSpacing(4)
        btn_layout.setContentsMargins(0, 8, 20, 6)
        btn_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

    def _custom_is_drag_region(tb: Any, pos: Any) -> bool:
        right_edges = [
            btn.x()
            for btn in (getattr(tb, "minBtn", None), getattr(tb, "maxBtn", None), getattr(tb, "closeBtn", None))
            if btn is not None and btn.isVisible()
        ]
        right_bound = min(right_edges) if right_edges else tb.width()
        return 0 < pos.x() < right_bound

    title_bar._isDragRegion = types.MethodType(_custom_is_drag_region, title_bar)
