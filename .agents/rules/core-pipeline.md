---
trigger: glob
globs: "**/core/*.py"
description: Headless portability, dynamic dataset schema, and kinematics invariants for core/ modules.
---

# Core Pipeline Rules (`core/`)

- **Zero GUI Imports:** `tracker_extractor.py`, `preprocessor.py`, `lstm_model.py`, and `bvh_exporter.py` must NEVER import `PySide6` or `qfluentwidgets` (must run headless in Google Colab).
- **Portability:** Use `pathlib.Path` everywhere; no hardcoded Windows paths.
- **Dynamic Categories:** Never hardcode dance classes. Discover canonical keys from non-hidden subdirectories of `data/raw_videos/` and resolve display names via `data/raw_videos/labels.json`.
- **CSV Schema Contract:** Preserve exact columns: `frame_idx,timestamp_ms,dance_label,detected,landmark_id,landmark_name,x,y,z,world_x,world_y,world_z,visibility`.
- **Verification:** Run `.venv\Scripts\python.exe -c "import core.<module>"` only. Never run `pip` or scan `data/`, `models/`, or `.venv/`.