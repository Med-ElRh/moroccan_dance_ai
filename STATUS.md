# Project Status
- **Branch:** `main` | **Last Commit:** `323165f Migrate UI to PySide6-Fluent-Widgets and Moroccan Dark Studio theme`
- **Working Tree:** `clean`

## Completed This Session
- Added direct CSV-to-3D loading (`load_pose_csv`, `CSVPoseLoadWorker`, Studio/Dataset actions) in `core/skeleton_kinematics.py`, `ui/viewer_3d.py`, `ui/workers.py`, `ui/main_window.py`.
- Added live 0–100% 3D motion smoothing slider blending raw and smoothed kinematics (`blend_pose_frames`) in `core/skeleton_kinematics.py`, `ui/viewer_3d.py`, `ui/main_window.py`.
- Initialized Git (`main`, `.gitignore`, remote `origin`), migrated `ui/theme.py` & `ui/main_window.py` to Moroccan Dark Studio (`FluentWindow` + `qfluentwidgets`), and committed to `main`.
- Fixed dark-theme label contrast (`QPalette`, `BodyLabel`/`CaptionLabel`) and `LogDrawer` chevron `TransparentToolButton` in `ui/theme.py` & `ui/main_window.py`.

## Known Issues / Blockers
- None.

## Next Task
- Run end-to-end tests: pose extraction (`core/tracker_extractor.py`), LSTM training (`core/preprocessor.py`, `core/lstm_model.py`), and BVH/Blender export (`core/bvh_exporter.py`, `core/blender_retarget.py`).
- Visually inspect all tabs in `python main.py` after any further UI/3D refinements.
