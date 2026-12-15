# Project Status
- **Branch:** `main` | **Last Commit:** `c441afa Edited the 3D Viewport`
- **Working Tree:** `clean`

## Completed This Session
- Refactored Studio tab into an asymmetric 2-column mocap layout (slim single-row action bar, main horizontal `QSplitter` 42/58, left vertical `QSplitter` 58/42, full-height 3D hero right pane) in `ui/main_window.py`.
- Wrapped bottom-left Tracking, Detected Dance & Export controls in a frameless `QScrollArea` (`setMinimumHeight(110)`) and lowered `VideoPoseCanvas` minimum height to fix vertical splitter snap-back in `ui/main_window.py`.
- Added fluid `CharacterViewer3D`/`QQuickWidget` sizing (`setMinimumSize(320, 260)`), compact header camera presets + one-click `Expand` toggle (`left_splitter` hide/show), and single-row footer controls in `ui/viewer_3d.py` and `ui/main_window.py`.
- Styled Moroccan Dark Studio `QSplitter::handle` (`#2E2924` / `#C85D3B` hover) and transparent `QScrollArea`/dark telemetry scrollbars, plus exposed `CardWidget.header_layout` in `ui/theme.py`.

## Known Issues / Blockers
- None.

## Next Task
- Run end-to-end tests: pose extraction (`core/tracker_extractor.py`), LSTM training (`core/preprocessor.py`, `core/lstm_model.py`), and BVH/Blender export (`core/bvh_exporter.py`, `core/blender_retarget.py`).
- Visually verify the new 2-column Studio splitters, scrollable telemetry card, and 3D expand toggle in `python main.py` (`ui/main_window.py`, `ui/theme.py`).
