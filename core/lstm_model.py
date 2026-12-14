"""PyTorch LSTM sequence classifier, training loop, evaluation metrics, and inference."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Callable, Mapping, Sequence

from core import (
    DEFAULT_RAW_VIDEOS_DIR,
    FALLBACK_DANCE_CLASSES,
    build_label_names_map,
    default_display_label,
    discover_dance_classes,
    normalize_class_key,
)

try:
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

_ModuleBase = nn.Module if _TORCH_AVAILABLE else object

DEFAULT_CHECKPOINT_PATH: Path = Path("models/dance_lstm.pt")


class TrainingCancelledError(RuntimeError):
    """Raised when LSTM training is cancelled by user request."""


def _require_torch() -> tuple[Any, Any]:
    if not _TORCH_AVAILABLE or torch is None or nn is None:
        raise ImportError(
            "PyTorch is required for LSTM training and inference. Install packages from requirements.txt."
        )
    return torch, nn


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "NumPy is required for LSTM data preparation. Install packages from requirements.txt."
        ) from exc
    return np


def _resolve_default_classes(
    raw_videos_dir: str | Path = DEFAULT_RAW_VIDEOS_DIR,
) -> tuple[str, ...]:
    return discover_dance_classes(raw_videos_dir) or FALLBACK_DANCE_CLASSES


def _normalize_classes_tuple(raw_classes: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    for item in raw_classes:
        key = normalize_class_key(str(item)) or str(item).strip().lower()
        if key:
            cleaned.append(key)
    return tuple(cleaned)


def _checkpoint_label_names(
    classes: Sequence[str],
    raw_label_names: Any,
) -> dict[str, str]:
    mapping = raw_label_names if isinstance(raw_label_names, Mapping) else {}
    resolved: dict[str, str] = {}
    for cls_item in classes:
        key = normalize_class_key(str(cls_item)) or str(cls_item).strip().lower()
        raw_val = mapping.get(key) or mapping.get(str(cls_item))
        if raw_val is None:
            for m_k, m_v in mapping.items():
                if normalize_class_key(str(m_k)) == key:
                    raw_val = m_v
                    break
        display = str(raw_val).strip() if raw_val is not None else ""
        resolved[key] = display or default_display_label(key)
    return resolved


@dataclass(frozen=True)
class LSTMConfig:
    """Architecture parameters for the Moroccan dance LSTM classifier."""

    input_size: int = 99
    hidden_size: int = 128
    num_layers: int = 2
    num_classes: int | None = None
    dropout: float = 0.3
    bidirectional: bool = False


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization and runtime parameters for model training."""

    epochs: int = 40
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "auto"
    val_split: float = 0.2
    random_seed: int = 42
    grad_clip: float = 1.0


@dataclass(frozen=True)
class EpochMetrics:
    """Per-epoch training and validation metrics emitted to the UI."""

    epoch: int
    total_epochs: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float


@dataclass(frozen=True)
class EvaluationReport:
    """Final validation evaluation summary including confusion matrix."""

    accuracy: float
    loss: float
    class_names: tuple[str, ...]
    label_names: dict[str, str] = field(default_factory=dict)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    checkpoint_path: Path | None = None
    history: list[EpochMetrics] = field(default_factory=list)
    cancelled: bool = False


@dataclass(frozen=True)
class PredictionResult:
    """Predicted dance class and per-class confidence distribution."""

    predicted_label: str
    confidence: float
    class_probabilities: dict[str, float] = field(default_factory=dict)
    label_names: dict[str, str] = field(default_factory=dict)
    predicted_display_label: str = ""


class DanceLSTM(_ModuleBase):  # type: ignore[misc]
    """2-layer PyTorch LSTM sequence classifier for Moroccan dance recognition."""

    def __init__(
        self,
        input_size: int = 99,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int | None = None,
        bidirectional: bool = False,
    ) -> None:
        """Build LSTM encoder and linear classification head."""
        _require_torch()
        super().__init__()
        resolved_num_classes = (
            int(num_classes)
            if num_classes is not None
            else len(_resolve_default_classes())
        )
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout_rate = float(dropout)
        self.num_classes = max(1, resolved_num_classes)
        self.bidirectional = bool(bidirectional)

        lstm_dropout = self.dropout_rate if self.num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=self.bidirectional,
        )
        out_dim = self.hidden_size * (2 if self.bidirectional else 1)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(self.dropout_rate)
        self.fc = nn.Linear(out_dim, self.num_classes)

    def forward(self, x: Any) -> Any:
        """Compute class logits for a sequence batch tensor of shape (B, T, F)."""
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        normalized = self.norm(last_hidden)
        dropped = self.dropout(normalized)
        return self.fc(dropped)


class DanceLSTMClassifier(DanceLSTM):
    """Compatibility wrapper constructing DanceLSTM from an LSTMConfig object."""

    def __init__(self, config: LSTMConfig | None = None) -> None:
        """Initialize the classifier from an LSTMConfig dataclass."""
        cfg = config or LSTMConfig()
        self.config = cfg
        resolved_num_classes = (
            int(cfg.num_classes)
            if cfg.num_classes is not None
            else len(_resolve_default_classes())
        )
        super().__init__(
            input_size=cfg.input_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
            num_classes=resolved_num_classes,
            bidirectional=cfg.bidirectional,
        )


def resolve_device(device: str = "auto") -> Any:
    """Resolve `'auto'`, `'cpu'`, or `'cuda'` into a torch.device instance."""
    torch_mod, _ = _require_torch()
    normalized = (device or "auto").strip().lower()
    if normalized == "auto":
        return torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
    return torch_mod.device(normalized)


def compute_confusion_matrix(
    y_true: Sequence[int] | Any,
    y_pred: Sequence[int] | Any,
    num_classes: int,
) -> list[list[int]]:
    """Compute a `num_classes x num_classes` integer confusion matrix."""
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for target, pred in zip(y_true, y_pred):
        t_idx = int(target)
        p_idx = int(pred)
        if 0 <= t_idx < num_classes and 0 <= p_idx < num_classes:
            matrix[t_idx][p_idx] += 1
    return matrix


def _is_cancelled(
    cancel_event: threading.Event | None,
    cancel_check: Callable[[], bool] | None,
) -> bool:
    if cancel_event is not None and cancel_event.is_set():
        return True
    if cancel_check is not None and cancel_check():
        return True
    return False


def _load_checkpoint(checkpoint_path: str | Path, map_location: Any) -> dict[str, Any]:
    """Load a saved checkpoint dictionary cleanly across PyTorch versions."""
    torch_mod, _ = _require_torch()
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"LSTM checkpoint file not found: {path}")

    try:
        checkpoint = torch_mod.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        checkpoint = torch_mod.load(path, map_location=map_location)
    except Exception:
        checkpoint = torch_mod.load(path, map_location=map_location, weights_only=False)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint format in {path}: missing 'model_state_dict'.")
    return checkpoint


def _stratified_train_val_split(
    X: Any,
    y: Any,
    val_split: float,
    random_seed: int,
) -> tuple[Any, Any, Any, Any]:
    """Create a deterministic stratified split from arrays `(X, y)`."""
    np = _require_numpy()
    x_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"Mismatched X ({x_arr.shape[0]}) and y ({y_arr.shape[0]}) lengths.")
    if val_split <= 0.0 or x_arr.shape[0] < 2:
        return (
            x_arr,
            y_arr,
            np.empty((0,) + x_arr.shape[1:], dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    rng = np.random.default_rng(random_seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for cls_id in np.unique(y_arr):
        cls_idx = np.flatnonzero(y_arr == cls_id)
        rng.shuffle(cls_idx)
        if len(cls_idx) >= 2:
            n_val = max(1, int(round(len(cls_idx) * val_split)))
            n_val = min(n_val, len(cls_idx) - 1)
            val_indices.extend(int(i) for i in cls_idx[:n_val])
            train_indices.extend(int(i) for i in cls_idx[n_val:])
        else:
            train_indices.extend(int(i) for i in cls_idx)

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return (
        x_arr[train_indices],
        y_arr[train_indices],
        x_arr[val_indices],
        y_arr[val_indices],
    )


def _evaluate_loader(
    model: DanceLSTM,
    loader: Any,
    criterion: Any,
    torch_device: Any,
    num_classes: int,
) -> tuple[float, float, list[list[int]]]:
    """Evaluate model loss, accuracy, and confusion matrix on a DataLoader."""
    torch_mod, _ = _require_torch()
    model.eval()
    total_loss = 0.0
    total_samples = 0
    correct = 0
    all_targets: list[int] = []
    all_preds: list[int] = []

    with torch_mod.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(torch_device)
            batch_y = batch_y.to(torch_device)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            preds = torch_mod.argmax(logits, dim=-1)

            batch_size = int(batch_y.size(0))
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            correct += int((preds == batch_y).sum().item())

            all_targets.extend(int(v) for v in batch_y.detach().cpu().tolist())
            all_preds.extend(int(v) for v in preds.detach().cpu().tolist())

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    accuracy = correct / total_samples if total_samples > 0 else 0.0
    conf_matrix = compute_confusion_matrix(all_targets, all_preds, num_classes)
    return avg_loss, accuracy, conf_matrix


def train_model(
    dataset_path: str | Path | None = None,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    *,
    X_train: Any | None = None,
    y_train: Any | None = None,
    X_val: Any | None = None,
    y_val: Any | None = None,
    X: Any | None = None,
    y: Any | None = None,
    input_size: int | None = None,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    bidirectional: bool = False,
    epochs: int = 40,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = "auto",
    val_split: float = 0.2,
    random_seed: int = 42,
    grad_clip: float = 1.0,
    classes: Sequence[str] | None = None,
    label_names: Mapping[str, str] | None = None,
    raw_videos_dir: str | Path = DEFAULT_RAW_VIDEOS_DIR,
    cancel_event: threading.Event | None = None,
    cancel_check: Callable[[], bool] | None = None,
    epoch_callback: Callable[[int, int, float, float, float, float], None] | None = None,
) -> EvaluationReport:
    """Train DanceLSTM on processed sequence tensors and save the best checkpoint."""
    torch_mod, nn_mod = _require_torch()
    np = _require_numpy()
    from torch.utils.data import DataLoader, TensorDataset

    dataset_label_names: dict[str, str] = {}
    if dataset_path is not None:
        from core.preprocessor import load_processed_dataset

        loaded = load_processed_dataset(dataset_path)
        x_tr = np.asarray(loaded["X_train"], dtype=np.float32)
        y_tr = np.asarray(loaded["y_train"], dtype=np.int64)
        x_va = np.asarray(loaded["X_val"], dtype=np.float32)
        y_va = np.asarray(loaded["y_val"], dtype=np.int64)
        raw_cls = classes or loaded.get("classes") or loaded.get("class_names") or _resolve_default_classes(raw_videos_dir)
        resolved_classes = _normalize_classes_tuple(raw_cls)
        raw_ds_labels = loaded.get("label_names")
        if isinstance(raw_ds_labels, Mapping):
            dataset_label_names = {str(k): str(v) for k, v in raw_ds_labels.items()}
    elif X_train is not None and y_train is not None:
        x_tr = np.asarray(X_train, dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=np.int64)
        if X_val is not None and y_val is not None:
            x_va = np.asarray(X_val, dtype=np.float32)
            y_va = np.asarray(y_val, dtype=np.int64)
        else:
            x_va = np.empty((0,) + x_tr.shape[1:], dtype=np.float32)
            y_va = np.empty((0,), dtype=np.int64)
        default_cls = _resolve_default_classes(raw_videos_dir)
        resolved_classes = _normalize_classes_tuple(classes or default_cls)
    elif X is not None and y is not None:
        x_tr, y_tr, x_va, y_va = _stratified_train_val_split(X, y, val_split=val_split, random_seed=random_seed)
        default_cls = _resolve_default_classes(raw_videos_dir)
        resolved_classes = _normalize_classes_tuple(classes or default_cls)
    else:
        raise ValueError("Provide either `dataset_path`, `(X_train, y_train)`, or `(X, y)` to train_model.")

    if x_tr.ndim != 3 or x_tr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 3D training array (N, T, F), got shape {x_tr.shape}.")

    if x_va.shape[0] == 0 and x_tr.shape[0] >= 2 and val_split > 0.0:
        x_tr, y_tr, x_va, y_va = _stratified_train_val_split(
            x_tr, y_tr, val_split=val_split, random_seed=random_seed
        )

    max_y = int(max(int(np.max(y_tr)), int(np.max(y_va)) if y_va.size > 0 else 0))
    if not resolved_classes:
        resolved_classes = tuple(f"class_{idx}" for idx in range(max_y + 1))
    elif classes is None and dataset_path is None and max_y >= len(resolved_classes):
        resolved_classes = resolved_classes + tuple(
            f"class_{idx}" for idx in range(len(resolved_classes), max_y + 1)
        )

    num_classes = len(resolved_classes)
    if num_classes < 1:
        raise ValueError("At least one dance class is required to train DanceLSTM.")

    merged_overrides: dict[str, str] = {**dataset_label_names}
    if label_names:
        merged_overrides.update({str(k): str(v) for k, v in label_names.items()})
    resolved_label_names = build_label_names_map(
        resolved_classes,
        raw_videos_dir=raw_videos_dir,
        overrides=merged_overrides,
    )

    seq_len = int(x_tr.shape[1])
    inferred_input_size = int(x_tr.shape[2])
    resolved_input_size = int(input_size) if input_size is not None else inferred_input_size
    if resolved_input_size != inferred_input_size:
        raise ValueError(
            f"Configured input_size={resolved_input_size} does not match dataset feature dim {inferred_input_size}."
        )
    torch_mod.manual_seed(int(random_seed))
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(int(random_seed))

    torch_device = resolve_device(device)
    model = DanceLSTM(
        input_size=resolved_input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        num_classes=num_classes,
        bidirectional=bidirectional,
    ).to(torch_device)

    train_dataset = TensorDataset(
        torch_mod.from_numpy(x_tr).float(),
        torch_mod.from_numpy(y_tr).long(),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=max(1, min(int(batch_size), len(train_dataset))),
        shuffle=True,
    )

    has_val = x_va.shape[0] > 0
    if has_val:
        val_dataset = TensorDataset(
            torch_mod.from_numpy(x_va).float(),
            torch_mod.from_numpy(y_va).long(),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=max(1, min(int(batch_size), len(val_dataset))),
            shuffle=False,
        )
    else:
        val_loader = train_loader

    criterion = nn_mod.CrossEntropyLoss()
    optimizer = torch_mod.optim.AdamW(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    history: list[EpochMetrics] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state_dict: dict[str, Any] | None = None
    cancelled = False

    for epoch in range(1, int(epochs) + 1):
        if _is_cancelled(cancel_event, cancel_check):
            cancelled = True
            break

        model.train()
        running_loss = 0.0
        running_correct = 0
        seen_samples = 0

        for batch_x, batch_y in train_loader:
            if _is_cancelled(cancel_event, cancel_check):
                cancelled = True
                break

            batch_x = batch_x.to(torch_device)
            batch_y = batch_y.to(torch_device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            if grad_clip > 0.0:
                nn_mod.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()

            b_size = int(batch_y.size(0))
            preds = torch_mod.argmax(logits, dim=-1)
            running_loss += float(loss.item()) * b_size
            running_correct += int((preds == batch_y).sum().item())
            seen_samples += b_size

        if cancelled:
            break

        train_loss = running_loss / seen_samples if seen_samples > 0 else 0.0
        train_acc = running_correct / seen_samples if seen_samples > 0 else 0.0

        val_loss, val_acc, _ = _evaluate_loader(
            model,
            val_loader,
            criterion,
            torch_device,
            num_classes,
        )

        metrics = EpochMetrics(
            epoch=epoch,
            total_epochs=int(epochs),
            train_loss=train_loss,
            train_accuracy=train_acc,
            val_loss=val_loss,
            val_accuracy=val_acc,
        )
        history.append(metrics)

        if epoch_callback is not None:
            epoch_callback(epoch, int(epochs), train_loss, val_loss, train_acc, val_acc)

        improved = (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) <= 1e-9 and val_loss < best_val_loss
        )
        if improved or best_state_dict is None:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_state_dict = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

            checkpoint_payload = {
                "model_state_dict": best_state_dict,
                "input_size": resolved_input_size,
                "hidden_size": int(hidden_size),
                "num_layers": int(num_layers),
                "dropout": float(dropout),
                "bidirectional": bool(bidirectional),
                "num_classes": num_classes,
                "seq_len": seq_len,
                "classes": resolved_classes,
                "label_names": resolved_label_names,
                "best_val_accuracy": float(best_val_acc),
                "best_val_loss": float(best_val_loss),
            }
            torch_mod.save(checkpoint_payload, ckpt_path)

    if best_state_dict is not None:
        model.load_state_dict({k: v.to(torch_device) for k, v in best_state_dict.items()})
        final_loss, final_acc, conf_matrix = _evaluate_loader(
            model,
            val_loader,
            criterion,
            torch_device,
            num_classes,
        )
        saved_ckpt: Path | None = ckpt_path
    else:
        final_loss = 0.0
        final_acc = 0.0
        conf_matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
        saved_ckpt = None

    return EvaluationReport(
        accuracy=final_acc,
        loss=final_loss,
        class_names=resolved_classes,
        label_names=resolved_label_names,
        confusion_matrix=conf_matrix,
        checkpoint_path=saved_ckpt,
        history=history,
        cancelled=cancelled,
    )


def predict_sequence(
    sequence: Any,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    device: str = "auto",
    model: DanceLSTM | None = None,
    metadata: dict[str, Any] | None = None,
) -> PredictionResult:
    """Load `models/dance_lstm.pt` (unless provided) and classify normalized windows."""
    torch_mod, _ = _require_torch()
    np = _require_numpy()

    torch_device = resolve_device(device)
    if model is None or metadata is None:
        ckpt = _load_checkpoint(checkpoint_path, map_location=torch_device)
        classes = _normalize_classes_tuple(ckpt.get("classes") or _resolve_default_classes())
        label_names = _checkpoint_label_names(classes, ckpt.get("label_names"))
        loaded_model = DanceLSTM(
            input_size=int(ckpt.get("input_size", 99)),
            hidden_size=int(ckpt.get("hidden_size", 128)),
            num_layers=int(ckpt.get("num_layers", 2)),
            dropout=float(ckpt.get("dropout", 0.3)),
            num_classes=int(ckpt.get("num_classes", len(classes))),
            bidirectional=bool(ckpt.get("bidirectional", False)),
        ).to(torch_device)
        loaded_model.load_state_dict(ckpt["model_state_dict"])
        loaded_model.eval()
        meta = ckpt
    else:
        loaded_model = model.to(torch_device)
        loaded_model.eval()
        meta = metadata
        classes = _normalize_classes_tuple(meta.get("classes") or _resolve_default_classes())
        label_names = _checkpoint_label_names(classes, meta.get("label_names"))

    if hasattr(sequence, "detach"):
        arr = sequence.detach().cpu().numpy().astype(np.float32)
    else:
        arr = np.asarray(sequence, dtype=np.float32)

    if arr.ndim == 2:
        arr = arr[None, :, :]
    elif arr.ndim == 3 and arr.shape[1:] == (33, 3):
        arr = arr.reshape(1, arr.shape[0], 99)
    elif arr.ndim == 4 and arr.shape[2:] == (33, 3):
        arr = arr.reshape(arr.shape[0], arr.shape[1], 99)
    elif arr.ndim != 3:
        raise ValueError(
            f"Expected sequence shape (T, 99), (T, 33, 3), or (N, T, 99), got {arr.shape}."
        )

    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Cannot run prediction on an empty pose sequence.")

    tensor = torch_mod.from_numpy(arr).to(device=torch_device, dtype=torch_mod.float32)
    with torch_mod.no_grad():
        logits = loaded_model(tensor)
        probs_per_window = torch_mod.softmax(logits, dim=-1)
        mean_probs = probs_per_window.mean(dim=0).detach().cpu().tolist()

    class_probabilities = {
        cls_name: float(prob) for cls_name, prob in zip(classes, mean_probs)
    }
    best_idx = max(range(len(mean_probs)), key=lambda i: mean_probs[i])
    best_key = classes[best_idx]
    return PredictionResult(
        predicted_label=best_key,
        confidence=float(mean_probs[best_idx]),
        class_probabilities=class_probabilities,
        label_names=label_names,
        predicted_display_label=label_names.get(best_key, default_display_label(best_key)),
    )


class DanceModelTrainer:
    """Coordinates LSTM training, validation evaluation, and checkpoint persistence."""

    def __init__(
        self,
        model_config: LSTMConfig | None = None,
        train_config: TrainingConfig | None = None,
    ) -> None:
        """Initialize model and training configurations."""
        self.model_config = model_config or LSTMConfig()
        self.train_config = train_config or TrainingConfig()

    def train(
        self,
        dataset_path: str | Path,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
        epoch_callback: Callable[[EpochMetrics], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> EvaluationReport:
        """Train the LSTM on processed sequence tensors and save the best checkpoint."""

        def _forward_metrics(
            epoch: int,
            total_epochs: int,
            train_loss: float,
            val_loss: float,
            train_acc: float,
            val_acc: float,
        ) -> None:
            if epoch_callback is not None:
                epoch_callback(
                    EpochMetrics(
                        epoch=epoch,
                        total_epochs=total_epochs,
                        train_loss=train_loss,
                        train_accuracy=train_acc,
                        val_loss=val_loss,
                        val_accuracy=val_acc,
                    )
                )

        return train_model(
            dataset_path=dataset_path,
            checkpoint_path=checkpoint_path,
            input_size=self.model_config.input_size,
            hidden_size=self.model_config.hidden_size,
            num_layers=self.model_config.num_layers,
            dropout=self.model_config.dropout,
            bidirectional=self.model_config.bidirectional,
            epochs=self.train_config.epochs,
            batch_size=self.train_config.batch_size,
            learning_rate=self.train_config.learning_rate,
            weight_decay=self.train_config.weight_decay,
            device=self.train_config.device,
            val_split=self.train_config.val_split,
            random_seed=self.train_config.random_seed,
            grad_clip=self.train_config.grad_clip,
            cancel_event=cancel_event,
            cancel_check=cancel_check,
            epoch_callback=_forward_metrics if epoch_callback is not None else None,
        )

    def evaluate(
        self,
        dataset_path: str | Path,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    ) -> EvaluationReport:
        """Evaluate a saved checkpoint against the validation split."""
        torch_mod, nn_mod = _require_torch()
        np = _require_numpy()
        from torch.utils.data import DataLoader, TensorDataset
        from core.preprocessor import load_processed_dataset

        loaded = load_processed_dataset(dataset_path)
        x_val = np.asarray(loaded["X_val"], dtype=np.float32)
        y_val = np.asarray(loaded["y_val"], dtype=np.int64)
        if x_val.shape[0] == 0:
            x_val = np.asarray(loaded["X_train"], dtype=np.float32)
            y_val = np.asarray(loaded["y_train"], dtype=np.int64)

        torch_device = resolve_device(self.train_config.device)
        ckpt = _load_checkpoint(checkpoint_path, map_location=torch_device)
        classes = _normalize_classes_tuple(
            ckpt.get("classes")
            or loaded.get("classes")
            or loaded.get("class_names")
            or _resolve_default_classes()
        )
        label_names = _checkpoint_label_names(
            classes,
            ckpt.get("label_names") or loaded.get("label_names"),
        )

        model = DanceLSTM(
            input_size=int(ckpt.get("input_size", self.model_config.input_size)),
            hidden_size=int(ckpt.get("hidden_size", self.model_config.hidden_size)),
            num_layers=int(ckpt.get("num_layers", self.model_config.num_layers)),
            dropout=float(ckpt.get("dropout", self.model_config.dropout)),
            num_classes=int(ckpt.get("num_classes", len(classes))),
            bidirectional=bool(ckpt.get("bidirectional", self.model_config.bidirectional)),
        ).to(torch_device)
        model.load_state_dict(ckpt["model_state_dict"])

        val_dataset = TensorDataset(
            torch_mod.from_numpy(x_val).float(),
            torch_mod.from_numpy(y_val).long(),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=max(1, min(int(self.train_config.batch_size), len(val_dataset))),
            shuffle=False,
        )
        criterion = nn_mod.CrossEntropyLoss()
        val_loss, val_acc, conf_matrix = _evaluate_loader(
            model, val_loader, criterion, torch_device, len(classes)
        )
        return EvaluationReport(
            accuracy=val_acc,
            loss=val_loss,
            class_names=classes,
            label_names=label_names,
            confusion_matrix=conf_matrix,
            checkpoint_path=Path(checkpoint_path),
        )


class DancePredictor:
    """Loads a trained LSTM checkpoint and classifies normalized landmark sequences."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
        device: str = "auto",
    ) -> None:
        """Configure checkpoint location and target inference device."""
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device
        self._model: DanceLSTM | None = None
        self._metadata: dict[str, Any] | None = None
        self._classes: tuple[str, ...] = ()
        self._label_names: dict[str, str] = {}

    def load(self) -> None:
        """Load trained weights and label metadata from checkpoint_path."""
        torch_device = resolve_device(self.device)
        ckpt = _load_checkpoint(self.checkpoint_path, map_location=torch_device)
        classes = _normalize_classes_tuple(ckpt.get("classes") or _resolve_default_classes())
        label_names = _checkpoint_label_names(classes, ckpt.get("label_names"))
        model = DanceLSTM(
            input_size=int(ckpt.get("input_size", 99)),
            hidden_size=int(ckpt.get("hidden_size", 128)),
            num_layers=int(ckpt.get("num_layers", 2)),
            dropout=float(ckpt.get("dropout", 0.3)),
            num_classes=int(ckpt.get("num_classes", len(classes))),
            bidirectional=bool(ckpt.get("bidirectional", False)),
        ).to(torch_device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        self._model = model
        self._metadata = ckpt
        self._classes = classes
        self._label_names = label_names

    def predict_sequence(self, normalized_windows: Any) -> PredictionResult:
        """Run inference over normalized sequence windows and aggregate probabilities."""
        if self._model is None or self._metadata is None:
            self.load()
        return predict_sequence(
            normalized_windows,
            checkpoint_path=self.checkpoint_path,
            device=self.device,
            model=self._model,
            metadata=self._metadata,
        )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Moroccan Dance AI 2-layer LSTM classifier on discovered dance classes."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/processed_tensors/dance_dataset.npz"),
        help="Path to processed .npz or .pt dataset archive.",
    )
    parser.add_argument(
        "--csv-dir",
        type=Path,
        default=None,
        help="Optional directory of extracted CSVs to preprocess before training.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Output path for trained LSTM checkpoint (.pt).",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seq-len", type=int, default=60)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--bidirectional", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for terminal and Google Colab training."""
    args = _build_cli_parser().parse_args(argv)
    dataset_path = args.dataset

    if args.csv_dir is not None:
        from core.preprocessor import PosePreprocessor, PreprocessConfig

        prep_cfg = PreprocessConfig(
            sequence_length=args.seq_len,
            stride=args.stride,
            output_format="pt" if dataset_path.suffix.lower() == ".pt" else "npz",
        )
        preprocessor = PosePreprocessor(prep_cfg)
        prepared = preprocessor.prepare_dataset(
            csv_root=args.csv_dir,
            output_dir=dataset_path.parent,
            output_filename=dataset_path.name,
        )
        dataset_path = prepared.output_path
        print(
            f"[Preprocess] Saved {dataset_path} | "
            f"train={prepared.num_train_windows}, val={prepared.num_val_windows}, "
            f"shape=({prepared.sequence_length}, {prepared.feature_dim})"
        )

    def _on_epoch(
        epoch: int,
        total_epochs: int,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
    ) -> None:
        print(
            f"Epoch {epoch:03d}/{total_epochs:03d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    report = train_model(
        dataset_path=dataset_path,
        checkpoint_path=args.checkpoint,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        device=args.device,
        epoch_callback=_on_epoch,
    )

    print(
        f"\n[Done] Best Val Acc={report.accuracy:.4f} | Val Loss={report.loss:.4f} | "
        f"Checkpoint={report.checkpoint_path}"
    )
    print(f"Classes: {list(report.class_names)}")
    if report.label_names:
        print(f"Display Labels: {report.label_names}")
    print("Confusion Matrix:")
    for cls_name, row in zip(report.class_names, report.confusion_matrix):
        display = report.label_names.get(cls_name, cls_name)
        print(f"  {display} ({cls_name}): {row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
