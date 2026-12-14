"""Centralized dark studio QSS theme, palette constants, and reusable UI helpers."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class Palette:
    """Dark studio color palette for Moroccan Dance AI."""

    BG_APP: str = "#0F1117"
    BG_SURFACE: str = "#171A23"
    BORDER: str = "#232836"
    ACCENT: str = "#7C5CFF"
    SUCCESS: str = "#10B981"
    WARNING: str = "#F59E0B"
    ERROR: str = "#EF4444"

    # Supporting surface & typography tokens
    BG_INPUT: str = "#12151E"
    BG_HOVER: str = "#1E2230"
    BG_STAGE: str = "#0B0D12"
    ACCENT_HOVER: str = "#8F73FF"
    ACCENT_PRESSED: str = "#6845F0"
    CRIMSON: str = "#9B1C31"
    CRIMSON_HOVER: str = "#B5243D"
    CRIMSON_SOFT: str = "#2A161D"
    GOLD: str = "#D4AF37"
    TEXT_PRIMARY: str = "#F3F4F6"
    TEXT_SECONDARY: str = "#9CA3AF"
    TEXT_MUTED: str = "#6B7280"


PALETTE: dict[str, str] = {
    "BG_APP": Palette.BG_APP,
    "BG_SURFACE": Palette.BG_SURFACE,
    "BORDER": Palette.BORDER,
    "ACCENT": Palette.ACCENT,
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

VALID_BADGE_VARIANTS = frozenset({"accent", "success", "warning", "error", "neutral", "crimson"})


def get_stylesheet() -> str:
    """Return the complete dark studio QSS stylesheet."""
    p = Palette
    return f"""
    /* ===== Base & Containers ===== */
    QMainWindow {{
        background-color: {p.BG_APP};
        color: {p.TEXT_PRIMARY};
    }}

    QWidget {{
        background-color: transparent;
        color: {p.TEXT_PRIMARY};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: 13px;
    }}

    QScrollArea,
    QScrollArea > QWidget > QWidget {{
        background-color: transparent;
        border: none;
    }}

    QToolTip {{
        background-color: {p.BG_SURFACE};
        color: {p.TEXT_PRIMARY};
        border: 1px solid {p.BORDER};
        border-radius: 6px;
        padding: 6px 10px;
    }}

    QFrame#HorizontalDivider {{
        background-color: {p.BORDER};
        min-height: 1px;
        max-height: 1px;
        border: none;
    }}

    /* ===== Sidebar Navigation ===== */
    QFrame#Sidebar {{
        background-color: {p.BG_SURFACE};
        border-right: 1px solid {p.BORDER};
    }}

    QFrame#BrandBadge {{
        background-color: rgba(124, 92, 255, 0.16);
        border: 1px solid rgba(124, 92, 255, 0.45);
        border-radius: 10px;
    }}

    QLabel#BrandIconLabel {{
        color: {p.ACCENT};
        font-size: 15px;
        font-weight: 700;
    }}

    QLabel#BrandTitle {{
        color: {p.TEXT_PRIMARY};
        font-size: 15px;
        font-weight: 700;
        letter-spacing: 0.2px;
    }}

    QLabel#BrandSubtitle {{
        color: {p.TEXT_SECONDARY};
        font-size: 11px;
        font-weight: 500;
    }}

    QLabel#SidebarSectionLabel {{
        color: {p.TEXT_MUTED};
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1px;
        padding: 8px 12px 4px 12px;
    }}

    QPushButton#SidebarNavButton {{
        background-color: transparent;
        color: {p.TEXT_SECONDARY};
        border: none;
        border-left: 3px solid transparent;
        border-radius: 0px;
        text-align: left;
        padding: 12px 16px;
        font-size: 13px;
        font-weight: 600;
    }}

    QPushButton#SidebarNavButton:hover {{
        background-color: {p.BG_HOVER};
        color: {p.TEXT_PRIMARY};
    }}

    QPushButton#SidebarNavButton[active="true"] {{
        background-color: rgba(124, 92, 255, 0.14);
        color: {p.TEXT_PRIMARY};
        border-left: 3px solid {p.ACCENT};
    }}

    QLabel#SidebarFooterVersion {{
        color: {p.TEXT_MUTED};
        font-size: 11px;
    }}

    /* ===== Top Header Bar ===== */
    QFrame#TopBar {{
        background-color: {p.BG_SURFACE};
        border-bottom: 1px solid {p.BORDER};
    }}

    QLabel#HeaderTitle {{
        color: {p.TEXT_PRIMARY};
        font-size: 16px;
        font-weight: 700;
    }}

    QLabel#HeaderBreadcrumb {{
        color: {p.TEXT_SECONDARY};
        font-size: 12px;
        font-weight: 500;
    }}

    /* ===== Section Headers & Cards ===== */
    QLabel#SectionTitle {{
        color: {p.TEXT_PRIMARY};
        font-size: 18px;
        font-weight: 700;
    }}

    QLabel#SectionSubtitle {{
        color: {p.TEXT_SECONDARY};
        font-size: 13px;
    }}

    QFrame[card="true"] {{
        background-color: {p.BG_SURFACE};
        border: 1px solid {p.BORDER};
        border-radius: 10px;
    }}

    QLabel#CardTitle {{
        color: {p.TEXT_PRIMARY};
        font-size: 14px;
        font-weight: 600;
    }}

    QLabel#CardSubtitle {{
        color: {p.TEXT_SECONDARY};
        font-size: 12px;
    }}

    QLabel#MutedText {{
        color: {p.TEXT_SECONDARY};
        font-size: 12px;
    }}

    QLabel#MetricValue {{
        color: {p.TEXT_PRIMARY};
        font-size: 20px;
        font-weight: 700;
    }}

    /* ===== Status Badges ===== */
    QLabel[badge="true"] {{
        border-radius: 11px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 600;
        border: 1px solid {p.BORDER};
        background-color: {p.BG_HOVER};
        color: {p.TEXT_SECONDARY};
    }}

    QLabel[badge="true"][badgeVariant="accent"] {{
        background-color: rgba(124, 92, 255, 0.16);
        border: 1px solid rgba(124, 92, 255, 0.45);
        color: #C4B5FD;
    }}

    QLabel[badge="true"][badgeVariant="success"] {{
        background-color: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.45);
        color: {p.SUCCESS};
    }}

    QLabel[badge="true"][badgeVariant="warning"] {{
        background-color: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: {p.WARNING};
    }}

    QLabel[badge="true"][badgeVariant="error"] {{
        background-color: rgba(239, 68, 68, 0.14);
        border: 1px solid rgba(239, 68, 68, 0.45);
        color: {p.ERROR};
    }}

    QLabel[badge="true"][badgeVariant="neutral"] {{
        background-color: {p.BG_HOVER};
        border: 1px solid {p.BORDER};
        color: {p.TEXT_SECONDARY};
    }}

    QLabel[badge="true"][badgeVariant="crimson"] {{
        background-color: rgba(155, 28, 49, 0.22);
        border: 1px solid rgba(155, 28, 49, 0.65);
        color: #FCA5A5;
    }}

    QLabel[pill="true"] {{
        background-color: {p.BG_HOVER};
        border: 1px solid {p.BORDER};
        border-radius: 9px;
        padding: 3px 9px;
        font-size: 11px;
        font-weight: 600;
        color: {p.TEXT_PRIMARY};
    }}

    QLabel#ConfidenceBigValue {{
        color: {p.TEXT_PRIMARY};
        font-size: 26px;
        font-weight: 700;
    }}

    /* ===== Buttons ===== */
    QPushButton {{
        background-color: {p.BG_HOVER};
        color: {p.TEXT_PRIMARY};
        border: 1px solid {p.BORDER};
        border-radius: 8px;
        padding: 7px 14px;
        font-weight: 600;
    }}

    QPushButton:hover {{
        background-color: #262B3D;
        border-color: #323950;
    }}

    QPushButton:pressed {{
        background-color: {p.BG_SURFACE};
    }}

    QPushButton:disabled {{
        color: {p.TEXT_MUTED};
        background-color: {p.BG_INPUT};
        border-color: {p.BORDER};
    }}

    QPushButton[variant="primary"] {{
        background-color: {p.ACCENT};
        border: 1px solid {p.ACCENT};
        color: #FFFFFF;
    }}

    QPushButton[variant="primary"]:hover {{
        background-color: {p.ACCENT_HOVER};
        border-color: {p.ACCENT_HOVER};
    }}

    QPushButton[variant="primary"]:pressed {{
        background-color: {p.ACCENT_PRESSED};
        border-color: {p.ACCENT_PRESSED};
    }}

    QPushButton[variant="secondary"] {{
        background-color: {p.BG_SURFACE};
        border: 1px solid {p.BORDER};
        color: {p.TEXT_PRIMARY};
    }}

    QPushButton[variant="secondary"]:hover {{
        background-color: {p.BG_HOVER};
        border-color: {p.ACCENT};
    }}

    QPushButton[variant="ghost"] {{
        background-color: transparent;
        border: 1px solid transparent;
        color: {p.TEXT_SECONDARY};
        padding: 5px 10px;
    }}

    QPushButton[variant="ghost"]:hover {{
        background-color: {p.BG_HOVER};
        color: {p.TEXT_PRIMARY};
    }}

    QPushButton[variant="danger"] {{
        background-color: rgba(239, 68, 68, 0.16);
        border: 1px solid rgba(239, 68, 68, 0.5);
        color: {p.ERROR};
    }}

    QPushButton[variant="danger"]:hover {{
        background-color: rgba(239, 68, 68, 0.25);
        border-color: {p.ERROR};
    }}

    QPushButton[variant="crimson"] {{
        background-color: {p.CRIMSON};
        border: 1px solid rgba(212, 175, 55, 0.35);
        color: #FFFFFF;
    }}

    QPushButton[variant="crimson"]:hover {{
        background-color: {p.CRIMSON_HOVER};
        border-color: {p.GOLD};
    }}

    QPushButton[variant="crimson"]:pressed {{
        background-color: #7E1526;
    }}

    QPushButton[preset="true"] {{
        background-color: {p.BG_INPUT};
        border: 1px solid {p.BORDER};
        color: {p.TEXT_SECONDARY};
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 600;
    }}

    QPushButton[preset="true"]:hover {{
        background-color: {p.BG_HOVER};
        color: {p.TEXT_PRIMARY};
    }}

    QPushButton[preset="true"][active="true"] {{
        background-color: rgba(124, 92, 255, 0.20);
        border: 1px solid {p.ACCENT};
        color: #E0D7FF;
    }}

    /* ===== Inputs & Editors ===== */
    QLineEdit,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QPlainTextEdit,
    QTextEdit {{
        background-color: {p.BG_INPUT};
        color: {p.TEXT_PRIMARY};
        border: 1px solid {p.BORDER};
        border-radius: 8px;
        padding: 7px 10px;
        selection-background-color: {p.ACCENT};
        selection-color: #FFFFFF;
    }}

    QLineEdit:focus,
    QComboBox:focus,
    QSpinBox:focus,
    QDoubleSpinBox:focus,
    QPlainTextEdit:focus,
    QTextEdit:focus {{
        border: 1px solid {p.ACCENT};
    }}

    QComboBox::drop-down {{
        border: none;
        width: 24px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {p.BG_SURFACE};
        color: {p.TEXT_PRIMARY};
        border: 1px solid {p.BORDER};
        selection-background-color: {p.ACCENT};
    }}

    /* ===== Progress Bars, Tables & Lists ===== */
    QProgressBar {{
        background-color: {p.BG_INPUT};
        border: 1px solid {p.BORDER};
        border-radius: 6px;
        height: 10px;
        text-align: center;
        color: {p.TEXT_PRIMARY};
        font-size: 10px;
    }}

    QProgressBar::chunk {{
        background-color: {p.ACCENT};
        border-radius: 5px;
    }}

    QProgressBar[danceBar="ahidous"]::chunk {{
        background-color: {p.ACCENT};
        border-radius: 5px;
    }}

    QProgressBar[danceBar="gnawa"]::chunk {{
        background-color: {p.SUCCESS};
        border-radius: 5px;
    }}

    QProgressBar[danceBar="reggada"]::chunk {{
        background-color: {p.CRIMSON};
        border-radius: 5px;
    }}

    /* ===== Pipeline Stepper & Studio Stage ===== */
    QFrame#PipelineStepper {{
        background-color: {p.BG_INPUT};
        border-bottom: 1px solid {p.BORDER};
    }}

    QPushButton#StepPill {{
        background-color: {p.BG_SURFACE};
        border: 1px solid {p.BORDER};
        border-radius: 14px;
        padding: 4px 12px;
        font-size: 12px;
        font-weight: 600;
        color: {p.TEXT_SECONDARY};
    }}

    QPushButton#StepPill:hover {{
        border-color: #363D52;
        color: {p.TEXT_PRIMARY};
    }}

    QPushButton#StepPill[stepState="active"] {{
        background-color: rgba(124, 92, 255, 0.18);
        border: 1px solid {p.ACCENT};
        color: #E5DEFF;
    }}

    QPushButton#StepPill[stepState="completed"] {{
        background-color: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.55);
        color: {p.SUCCESS};
    }}

    QPushButton#StepPill[stepState="pending"] {{
        background-color: {p.BG_SURFACE};
        border: 1px solid {p.BORDER};
        color: {p.TEXT_MUTED};
    }}

    QLabel#StepArrow {{
        color: {p.TEXT_MUTED};
        font-size: 12px;
        font-weight: 700;
        padding: 0px 2px;
    }}

    QFrame#StageSurface {{
        background-color: {p.BG_STAGE};
        border: 1px solid {p.BORDER};
        border-radius: 10px;
    }}

    QSlider::groove:horizontal {{
        background: {p.BG_INPUT};
        border: 1px solid {p.BORDER};
        height: 6px;
        border-radius: 3px;
    }}

    QSlider::sub-page:horizontal {{
        background: {p.ACCENT};
        border-radius: 3px;
    }}

    QSlider::handle:horizontal {{
        background: {p.TEXT_PRIMARY};
        border: 2px solid {p.ACCENT};
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 8px;
    }}

    QSlider::handle:horizontal:hover {{
        background: #FFFFFF;
        border-color: {p.ACCENT_HOVER};
    }}

    QTableWidget,
    QListWidget {{
        background-color: {p.BG_INPUT};
        border: 1px solid {p.BORDER};
        border-radius: 8px;
        gridline-color: {p.BORDER};
        alternate-background-color: {p.BG_SURFACE};
    }}

    QHeaderView::section {{
        background-color: {p.BG_SURFACE};
        color: {p.TEXT_SECONDARY};
        border: none;
        border-bottom: 1px solid {p.BORDER};
        border-right: 1px solid {p.BORDER};
        padding: 6px 10px;
        font-weight: 600;
        font-size: 12px;
    }}

    QSplitter::handle {{
        background-color: {p.BORDER};
    }}

    /* ===== Scrollbars ===== */
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px 0px 2px 0px;
    }}

    QScrollBar::handle:vertical {{
        background: {p.BORDER};
        min-height: 28px;
        border-radius: 4px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: #363D52;
    }}

    QScrollBar::add-line:vertical,
    QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical,
    QScrollBar::sub-page:vertical {{
        background: none;
        height: 0px;
    }}

    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 0px 2px 0px 2px;
    }}

    QScrollBar::handle:horizontal {{
        background: {p.BORDER};
        min-width: 28px;
        border-radius: 4px;
    }}

    QScrollBar::handle:horizontal:hover {{
        background: #363D52;
    }}

    QScrollBar::add-line:horizontal,
    QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal,
    QScrollBar::sub-page:horizontal {{
        background: none;
        width: 0px;
    }}

    /* ===== Collapsible Bottom Log Drawer ===== */
    QFrame#LogDrawer {{
        background-color: {p.BG_SURFACE};
        border-top: 1px solid {p.BORDER};
    }}

    QFrame#LogHeader {{
        background-color: {p.BG_SURFACE};
    }}

    QLabel#LogHeaderTitle {{
        color: {p.TEXT_PRIMARY};
        font-size: 12px;
        font-weight: 600;
    }}

    QPlainTextEdit#LogConsole {{
        background-color: {p.BG_APP};
        color: {p.TEXT_SECONDARY};
        border: 1px solid {p.BORDER};
        border-radius: 6px;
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
    """Apply Fusion style, base application font, and the dark studio QSS theme."""
    app.setStyle("Fusion")
    base_font = QFont("Segoe UI", 10)
    base_font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    app.setFont(base_font)
    app.setStyleSheet(get_stylesheet())


class StatusBadge(QLabel):
    """Pill badge widget supporting semantic color variants."""

    def __init__(
        self,
        text: str,
        variant: str = "neutral",
        show_dot: bool = True,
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
        show_dot: bool = True,
    ) -> None:
        """Update badge text and semantic color variant."""
        normalized_variant = variant if variant in VALID_BADGE_VARIANTS else "neutral"
        display_text = f"● {text}" if show_dot else text
        self.setText(display_text)
        self.setProperty("badgeVariant", normalized_variant)
        repolish(self)


def create_badge(
    text: str,
    variant: str = "neutral",
    parent: QWidget | None = None,
    show_dot: bool = True,
) -> StatusBadge:
    """Factory helper for creating a styled StatusBadge."""
    return StatusBadge(text=text, variant=variant, show_dot=show_dot, parent=parent)


class CardWidget(QFrame):
    """Reusable styled surface card with optional title, subtitle, and badge."""

    def __init__(
        self,
        title: str | None = None,
        subtitle: str | None = None,
        badge_text: str | None = None,
        badge_variant: str = "neutral",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("card", True)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(18, 16, 18, 16)
        root_layout.setSpacing(12)

        self.header_badge: StatusBadge | None = None

        if title or subtitle or badge_text:
            header_row = QHBoxLayout()
            header_row.setContentsMargins(0, 0, 0, 0)
            header_row.setSpacing(10)

            title_col = QVBoxLayout()
            title_col.setContentsMargins(0, 0, 0, 0)
            title_col.setSpacing(2)

            if title:
                title_label = QLabel(title)
                title_label.setObjectName("CardTitle")
                title_col.addWidget(title_label)

            if subtitle:
                subtitle_label = QLabel(subtitle)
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
                header_row.addWidget(
                    self.header_badge,
                    0,
                    Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight,
                )

            root_layout.addLayout(header_row)

            divider = QFrame()
            divider.setObjectName("HorizontalDivider")
            root_layout.addWidget(divider)

        self.body_layout = QVBoxLayout()
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(10)
        root_layout.addLayout(self.body_layout)


def create_card(
    title: str | None = None,
    subtitle: str | None = None,
    badge_text: str | None = None,
    badge_variant: str = "neutral",
    parent: QWidget | None = None,
) -> CardWidget:
    """Factory helper for creating a styled CardWidget."""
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
    """Create a consistent section title + subtitle header block."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 4)
    layout.setSpacing(4)

    title_label = QLabel(title)
    title_label.setObjectName("SectionTitle")
    layout.addWidget(title_label)

    if subtitle:
        subtitle_label = QLabel(subtitle)
        subtitle_label.setObjectName("SectionSubtitle")
        subtitle_label.setWordWrap(True)
        layout.addWidget(subtitle_label)

    return container
