---
trigger: glob
globs: "**/ui/*.py, **/ui/**/*.qml"
description: Moroccan Dark Studio theme, PySide6-Fluent-Widgets invariants, and 3D viewport safety rules.
---

# UI & 3D Viewport Rules (`ui/`)

## Visual System (Moroccan Dark Studio — Zero AI-Slop)
- **Theme:** `setTheme(Theme.DARK)` + `setThemeColor("#C85D3B")` (Terracotta).
- **Palette:** Canvas `#141210`, cards `#1D1A17`, 1px borders `#2E2924`, primary text `#F3EFEA`, muted text `#9E958C`, muted brass `#C8A45D` (active stepper/top prediction only).
- **Banned:** Gradients, neon glow, patterned backgrounds behind text, nested card-in-card layouts, decorative status dots, or novelty fonts.
- **Labels:** Never leave unstyled `QLabel` or raw `QFormLayout.addRow("str", ...)` labels (they default to black text). Use `BodyLabel`/`CaptionLabel` or enforce `#F3EFEA`/`#9E958C` via `QPalette`.

## PySide6-Fluent-Widgets & QtQuick3D Safety
- Every widget passed to `FluentWindow.addSubInterface(...)` MUST have a unique `setObjectName(...)`.
- Preserve `Viewer3D` (`QQuickWidget`) embedding, RHI/OpenGL init, and `ui/workers.py` `QThread` signal wiring.
- In QML (`CharacterScene.qml`), use `Quaternion.fromEulerAngles(...)` (from `QtQuick3D`), never `Qt.fromEulerAngles(...)`.
- Verify edits ONLY with `.venv\Scripts\python.exe -c "import ui.theme, ui.viewer_3d, ui.main_window"`. Never launch the GUI or run `pip`.