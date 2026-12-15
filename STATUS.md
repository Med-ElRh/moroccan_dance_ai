# Project Status
- **Branch:** `main` | **Last Commit:** `0659b20 Layout revamp`
- **Working Tree:** `clean`

## Completed This Session
- Refactored Studio tab into an asymmetric 2-column mocap layout (slim single-row action bar, main horizontal `QSplitter` 42/58, left vertical `QSplitter` 58/42 with frameless scrollable telemetry card, full-height 3D hero + expand toggle) in `ui/main_window.py`, `ui/viewer_3d.py`, and `ui/theme.py`.
- Removed the unused top-left navigation back button (`setReturnButtonVisible(False)` + removed `returnButton` from `topLayout`) in `ui/main_window.py`.
- Themed and inset native `FluentTitleBar` controls (`minBtn`/`maxBtn`/`closeBtn`, `34x28`, `6px` rounded pills, `#C85D3B` terracotta close hover) and fixed maximized-state clipping via `_sync_titlebar_insets()` (`changeEvent`/`resizeEvent`, `contentsRect()`, zero QSS button margins) in `ui/theme.py` and `ui/main_window.py`.
- Implemented mandatory task-aware `closeEvent` confirmation using `qfluentwidgets.MessageBox` + `_get_active_tasks()` with clean worker shutdown (`cancel()`, `requestInterruption()`, `quit()`, `wait(2000)`) in `ui/main_window.py`.

## Known Issues / Blockers
- None.

## Next Task
- Run end-to-end tests: pose extraction (`core/tracker_extractor.py`), LSTM training (`core/preprocessor.py`, `core/lstm_model.py`), and BVH/Blender export (`core/bvh_exporter.py`, `core/blender_retarget.py`).
- Smoke-test maximized/restored window chrome, exit dialog (idle + active task), and 2-column Studio splitters in `python main.py` (`ui/main_window.py`, `ui/theme.py`).
