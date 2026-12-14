# Moroccan Dance AI — Project Map & Agent Rules

## Stack & Paths
- **Environment:** Python 3.12 (`.venv\Scripts\python.exe`), PySide6 6.12.1 (`QtQuick3D`), MediaPipe (`models/pose_landmarker_heavy.task`), Ultralytics YOLO + ByteTrack, PyTorch LSTM (`models/dance_lstm.pt`), SciPy/NumPy/Pandas, Blender 5.3.0 CLI.
- **Data & Outputs:** `data/raw_videos/<category_key>/` (dynamic classes), `data/raw_videos/labels.json` (`{"key": "Display Label"}`), `data/extracted_csv/`, `data/processed_tensors/`, `exports/bvh/`.

## Module Map (Read Only Relevant Targets)
- `main.py` — App entrypoint (`create_application`).
- `core/__init__.py` — Dynamic category discovery from `data/raw_videos/` + `labels.json` display name resolution.
- `core/tracker_extractor.py` — Stage 1: Single-dancer or YOLO+ByteTrack `track_id` isolation (+15% padded crop) -> MediaPipe `PoseLandmarker` (`VIDEO` mode) -> CSV (`frame_idx,timestamp_ms,dance_label,detected,landmark_id,landmark_name,x,y,z,world_x,world_y,world_z,visibility`).
- `core/preprocessor.py` — Stage 2a: Gap interpolation, mid-hip centering (23/24), torso-length scaling (11/12) -> `(T, 99)` sliding windows (`seq_len=60`).
- `core/lstm_model.py` — Stage 2b: Pure-PyTorch 2-layer LSTM (`DanceLSTM`), training loop, and self-describing `.pt` checkpoint (`classes`, `label_names`, hyperparameters).
- `core/skeleton_kinematics.py` — Temporal smoothing + 33-landmark 3D sequence -> root position & joint `QQuaternion` rotations.
- `core/bvh_exporter.py` — Stage 3a: Smoothed 3D joints -> Euler rotations + `.bvh` writer (`exports/bvh/`).
- `core/blender_retarget.py` — Stage 3b: Standalone Blender 5.3.0 (`bpy`) CLI script for `.bvh` import, character retargeting, and `.fbx` export.
- `ui/theme.py` — Dark studio palette and styling.
- `ui/workers.py` — Cancellable `QThread` workers bridging `core/` to `ui/`.
- `ui/viewer_3d.py` & `ui/qml/CharacterScene.qml` — Live Qt Quick 3D viewport (`QQuickWidget` + `View3D`) with interpolated joint playback and camera presets.
- `ui/main_window.py` — Studio replay stage, 4-stage pipeline stepper, Dataset/Training controls, and Settings.

## Operating Rules (Strict)
1. **Token Discipline:** Never run directory scans (`Get-ChildItem`, `ls`, `find`) or read files unrelated to the user's request.
2. **Colab & Portability:** Keep `core/tracker_extractor.py`, `core/preprocessor.py`, `core/lstm_model.py`, and `core/bvh_exporter.py` free of `PySide6` imports; use `pathlib.Path` (no hardcoded Windows paths).
3. **Execution:** Never run `pip` or launch the GUI inside agent turns; verify changes with a lightweight `.venv\Scripts\python.exe -c "import ..."` check only.