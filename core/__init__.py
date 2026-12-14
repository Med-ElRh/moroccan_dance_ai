"""Core pipeline package and dynamic dance category discovery for Moroccan Dance AI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Mapping, Sequence

APP_NAME: str = "Moroccan Dance AI"
NUM_POSE_LANDMARKS: int = 33
DEFAULT_RAW_VIDEOS_DIR: Path = Path("data/raw_videos")
LABELS_JSON_FILENAME: str = "labels.json"
FALLBACK_DANCE_CLASSES: tuple[str, ...] = ("ahidous", "gnawa", "reggada")

_KEY_SEP_RE = re.compile(r"[\s\-]+")
_DISPLAY_TOKEN_RE = re.compile(r"[_\-\s]+")


def normalize_class_key(name: str) -> str:
    """Normalize a folder or label string into a canonical internal class key."""
    cleaned = str(name or "").strip().lower()
    if not cleaned:
        return ""
    cleaned = _KEY_SEP_RE.sub("_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def default_display_label(class_key: str) -> str:
    """Convert an internal class key into a clean title-cased display name."""
    raw = str(class_key or "").strip()
    if not raw:
        return "Dance"
    tokens = [tok for tok in _DISPLAY_TOKEN_RE.split(raw) if tok]
    if not tokens:
        return "Dance"
    return " ".join(tok[:1].upper() + tok[1:] for tok in tokens)


def discover_class_folders(
    raw_videos_dir: str | Path = DEFAULT_RAW_VIDEOS_DIR,
) -> dict[str, Path]:
    """Scan direct non-hidden subdirectories under raw_videos_dir, sorted by canonical key."""
    root = Path(raw_videos_dir)
    if not root.is_dir():
        return {}

    discovered: dict[str, Path] = {}
    entries = sorted(root.iterdir(), key=lambda p: p.name.lower())
    for entry in entries:
        if not entry.is_dir():
            continue
        if entry.name.startswith((".", "__")):
            continue
        key = normalize_class_key(entry.name)
        if not key:
            continue
        # Keep first deterministic match if two folder spellings normalize identically.
        if key not in discovered:
            discovered[key] = entry

    return dict(sorted(discovered.items(), key=lambda item: item[0]))


def discover_dance_classes(
    raw_videos_dir: str | Path = DEFAULT_RAW_VIDEOS_DIR,
) -> tuple[str, ...]:
    """Return sorted canonical dance class keys discovered under raw_videos_dir."""
    return tuple(discover_class_folders(raw_videos_dir).keys())


def load_label_mapping(
    raw_videos_dir: str | Path = DEFAULT_RAW_VIDEOS_DIR,
) -> dict[str, str]:
    """Load display label overrides from `<raw_videos_dir>/labels.json` if present."""
    labels_path = Path(raw_videos_dir) / LABELS_JSON_FILENAME
    if not labels_path.is_file():
        return {}

    try:
        raw_text = labels_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, ValueError, TypeError):
        return {}

    if not isinstance(data, dict):
        return {}

    mapping: dict[str, str] = {}
    for raw_key, raw_val in data.items():
        key = normalize_class_key(str(raw_key))
        if not key or raw_val is None:
            continue
        display = str(raw_val).strip()
        if display:
            mapping[key] = display
    return mapping


def save_label_mapping(
    mapping: Mapping[str, str],
    raw_videos_dir: str | Path = DEFAULT_RAW_VIDEOS_DIR,
) -> Path:
    """Atomically write display label overrides to `<raw_videos_dir>/labels.json`."""
    root = Path(raw_videos_dir)
    root.mkdir(parents=True, exist_ok=True)
    labels_path = root / LABELS_JSON_FILENAME
    tmp_path = labels_path.with_suffix(".json.tmp")

    cleaned: dict[str, str] = {}
    for raw_key, raw_val in mapping.items():
        key = normalize_class_key(str(raw_key))
        if not key or raw_val is None:
            continue
        display = str(raw_val).strip()
        if display:
            cleaned[key] = display

    ordered = dict(sorted(cleaned.items(), key=lambda item: item[0]))
    payload = json.dumps(ordered, indent=2, ensure_ascii=False) + "\n"
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, labels_path)
    return labels_path


def get_display_label(
    class_key: str,
    label_names: Mapping[str, str] | None = None,
    raw_videos_dir: str | Path | None = None,
) -> str:
    """Resolve the human-readable display name for a canonical dance class key."""
    key = normalize_class_key(class_key)
    if label_names is not None:
        if key and key in label_names and str(label_names[key]).strip():
            return str(label_names[key]).strip()
        if class_key in label_names and str(label_names[class_key]).strip():
            return str(label_names[class_key]).strip()
        for k, v in label_names.items():
            if normalize_class_key(str(k)) == key and str(v).strip():
                return str(v).strip()

    if raw_videos_dir is not None:
        file_map = load_label_mapping(raw_videos_dir)
        if key in file_map:
            return file_map[key]

    return default_display_label(key or class_key)


def build_label_names_map(
    classes: Sequence[str],
    raw_videos_dir: str | Path = DEFAULT_RAW_VIDEOS_DIR,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a complete `{class_key: display_label}` dictionary for all given classes."""
    file_mapping = load_label_mapping(raw_videos_dir)
    normalized_overrides: dict[str, str] = {}
    if overrides:
        for raw_key, raw_val in overrides.items():
            key = normalize_class_key(str(raw_key))
            if key and raw_val is not None and str(raw_val).strip():
                normalized_overrides[key] = str(raw_val).strip()

    merged: dict[str, str] = {**file_mapping, **normalized_overrides}
    result: dict[str, str] = {}
    for cls_name in classes:
        key = normalize_class_key(str(cls_name))
        if not key:
            continue
        result[key] = get_display_label(key, label_names=merged)
    return result


def discover_dance_catalog(
    raw_videos_dir: str | Path = DEFAULT_RAW_VIDEOS_DIR,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Discover dance category keys and resolve their display labels from raw_videos_dir."""
    classes = discover_dance_classes(raw_videos_dir)
    return classes, build_label_names_map(classes, raw_videos_dir=raw_videos_dir)


DANCE_CLASSES: tuple[str, ...] = (
    discover_dance_classes(DEFAULT_RAW_VIDEOS_DIR) or FALLBACK_DANCE_CLASSES
)

__all__ = [
    "APP_NAME",
    "DANCE_CLASSES",
    "DEFAULT_RAW_VIDEOS_DIR",
    "FALLBACK_DANCE_CLASSES",
    "LABELS_JSON_FILENAME",
    "NUM_POSE_LANDMARKS",
    "build_label_names_map",
    "default_display_label",
    "discover_class_folders",
    "discover_dance_catalog",
    "discover_dance_classes",
    "get_display_label",
    "load_label_mapping",
    "normalize_class_key",
    "save_label_mapping",
]
