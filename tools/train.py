"""Train and evaluate the CNN-LSTM from an explicit split manifest.

The training command never generates a split. It validates the manifest, builds
windows in memory once, trains with a seeded deterministic loop, selects the
checkpoint by validation macro F1, and evaluates the test split once.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import tempfile
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from tools.action_data import (
    CAPTURE_CONTRACT,
    DEFAULT_RAW_ROOT,
    FEATURE_ORDER,
    REPO_ROOT,
    SAMPLE_RATE_HZ,
    SPLIT_NAMES,
    WINDOW_SAMPLES,
    WINDOW_STRIDE,
    DataError,
    PreparedData,
    load_manifest,
    prepare_data,
)
from tools.model import FallCNNLSTM

DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "artifacts" / "checkpoints"
DEFAULT_REPORT_DIR = REPO_ROOT / "artifacts" / "reports"
DEFAULT_SEED = 3943
MAX_SEED = 2**32 - 1
MAX_EPOCHS = 25
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 1e-3
_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def set_deterministic_seed(seed: int) -> None:
    if not 0 <= seed <= MAX_SEED:
        raise DataError(f"seed must be between 0 and {MAX_SEED}, got {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, class_map: tuple[str, ...]
) -> dict[str, Any]:
    """Accuracy, macro F1, per-class metrics, and confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    num_classes = len(class_map)
    matrix = np.bincount(
        y_true * num_classes + y_pred,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)

    per_class: list[dict[str, Any]] = []
    f1_scores: list[float] = []
    unsupported: list[str] = []
    for index, label in enumerate(class_map):
        true_positive = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())
        if support == 0:
            precision = recall = f1 = None
            unsupported.append(label)
        else:
            precision = true_positive / predicted if predicted else 0.0
            recall = true_positive / support
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            f1_scores.append(f1)
        per_class.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
                "predicted": predicted,
                "supported": support > 0,
            }
        )

    samples = int(len(y_true))
    accuracy = float(np.trace(matrix) / samples) if samples else None
    macro_f1 = float(np.mean(f1_scores)) if f1_scores else None
    return {
        "samples": samples,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "classes": per_class,
        "confusion_matrix": matrix.tolist(),
        "unsupported_classes": unsupported,
    }


def _split_tensors(prepared: PreparedData, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    data = prepared.splits[split]
    return torch.from_numpy(data.x), torch.from_numpy(data.y)


def predict(
    model: nn.Module, x: torch.Tensor, batch_size: int
) -> np.ndarray:
    model.eval()
    predictions: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            logits = model(x[start : start + batch_size])
            predictions.append(logits.argmax(dim=1))
    return torch.cat(predictions).numpy()


def evaluate(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    class_map: tuple[str, ...],
    batch_size: int,
) -> dict[str, Any]:
    return compute_metrics(y.numpy(), predict(model, x, batch_size), class_map)


def select_best_epoch(history: list[dict[str, Any]]) -> int:
    """Return the earliest epoch with the highest validation macro F1."""
    if not history:
        raise ValueError("training history is empty")
    best = history[0]
    for entry in history[1:]:
        if entry["validation_macro_f1"] > best["validation_macro_f1"]:
            best = entry
    return int(best["epoch"])


def train_model(
    prepared: PreparedData,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> dict[str, Any]:
    """Train from scratch, select by validation macro F1, then evaluate test once."""
    set_deterministic_seed(seed)
    class_map = prepared.class_map
    model = FallCNNLSTM(num_classes=len(class_map))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    train_x, train_y = _split_tensors(prepared, "train")
    validation_x, validation_y = _split_tensors(prepared, "validation")

    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_score = -math.inf
    for epoch in range(1, epochs + 1):
        model.train()
        generator = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(len(train_x), generator=generator)
        epoch_loss = 0.0
        for start in range(0, len(train_x), batch_size):
            indices = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x[indices])
            loss = criterion(logits, train_y[indices])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(indices)

        validation_metrics = evaluate(
            model, validation_x, validation_y, class_map, batch_size
        )
        score = validation_metrics["macro_f1"]
        if score is None:
            score = -1.0
        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss / len(train_x),
                "validation_accuracy": validation_metrics["accuracy"],
                "validation_macro_f1": score,
            }
        )
        if score > best_score:
            best_score = score
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    selected_epoch = select_best_epoch(history)
    model.load_state_dict(best_state)

    metrics = {
        "train": evaluate(model, train_x, train_y, class_map, batch_size),
        "validation": evaluate(
            model, validation_x, validation_y, class_map, batch_size
        ),
        "test": evaluate(
            model,
            *_split_tensors(prepared, "test"),
            class_map,
            batch_size,
        ),
    }
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    return {
        "state_dict": best_state,
        "parameter_count": parameter_count,
        "selected_epoch": selected_epoch,
        "history": history,
        "metrics": metrics,
    }


def _split_summary(prepared: PreparedData) -> dict[str, dict[str, Any]]:
    diagnostics = prepared.diagnostics
    total_recordings = len(diagnostics)
    summary: dict[str, dict[str, Any]] = {}
    for split in SPLIT_NAMES:
        members = [entry for entry in diagnostics if entry.split == split]
        label_counts = Counter(entry.label for entry in members)
        summary[split] = {
            "recordings": len(members),
            "groups": len({entry.group_id for entry in members}),
            "labels": dict(sorted(label_counts.items())),
            "windows": int(len(prepared.splits[split].y)),
            "actual_proportion": len(members) / total_recordings,
            "requested_proportion": prepared.manifest.requested_proportions[split],
        }
    return summary


def _group_isolation(prepared: PreparedData) -> dict[str, Any]:
    group_splits: dict[str, set[str]] = {}
    group_sizes: Counter[str] = Counter()
    for entry in prepared.diagnostics:
        group_splits.setdefault(entry.group_id, set()).add(entry.split)
        group_sizes[entry.group_id] += 1
    crossing = sorted(group for group, splits in group_splits.items() if len(splits) > 1)
    recording_level = all(size == 1 for size in group_sizes.values())
    return {
        "group_isolated": not crossing,
        "crossing_groups": crossing,
        "scope": "recording" if recording_level else "group-map",
        "note": (
            "Every group contains one recording; this is recording-level isolation "
            "only, not participant/session-level evaluation."
            if recording_level
            else "Group map supplied; every declared group stayed within one split."
        ),
    }


def _build_report(
    run_id: str,
    prepared: PreparedData,
    training: dict[str, Any],
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> dict[str, Any]:
    manifest = prepared.manifest
    return {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": {
            "split_id": manifest.split_id,
            "manifest_path": str(manifest.path) if manifest.path is not None else None,
            "manifest_created_utc": manifest.created_utc,
            "manifest_seed": manifest.seed,
            "requested_proportions": dict(manifest.requested_proportions),
            "actual": _split_summary(prepared),
            "group_isolation": _group_isolation(prepared),
        },
        "class_map": list(prepared.class_map),
        "feature_order": list(FEATURE_ORDER),
        "capture_contract": dict(CAPTURE_CONTRACT),
        "window": {
            "samples": WINDOW_SAMPLES,
            "stride": WINDOW_STRIDE,
            "seconds": WINDOW_SAMPLES / SAMPLE_RATE_HZ,
        },
        "model": {
            "name": "FallCNNLSTM",
            "num_classes": len(prepared.class_map),
            "parameter_count": training["parameter_count"],
        },
        "training": {
            "seed": seed,
            "optimizer": "Adam",
            "learning_rate": learning_rate,
            "loss": "cross_entropy",
            "max_epochs": epochs,
            "batch_size": batch_size,
            "selected_epoch": training["selected_epoch"],
            "history": training["history"],
        },
        "normalization": {
            "mean": prepared.mean.tolist(),
            "std": prepared.std.tolist(),
        },
        "metrics": training["metrics"],
        "recordings": [asdict(entry) for entry in prepared.diagnostics],
    }


def _build_checkpoint(
    run_id: str,
    prepared: PreparedData,
    training: dict[str, Any],
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "split_id": prepared.manifest.split_id,
        "class_map": list(prepared.class_map),
        "feature_order": list(FEATURE_ORDER),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "window_samples": WINDOW_SAMPLES,
        "window_stride": WINDOW_STRIDE,
        "normalization": {
            "mean": prepared.mean.tolist(),
            "std": prepared.std.tolist(),
        },
        "parameter_count": training["parameter_count"],
        "seed": seed,
        "selected_epoch": training["selected_epoch"],
        "training_config": {
            "optimizer": "Adam",
            "learning_rate": learning_rate,
            "loss": "cross_entropy",
            "max_epochs": epochs,
            "batch_size": batch_size,
        },
        "model_state": training["state_dict"],
    }


def _check_run_id(run_id: str) -> str:
    if not _RUN_ID_RE.fullmatch(run_id):
        raise DataError(
            "run ID must be a plain name using letters, digits, dots, dashes, "
            f"or underscores: {run_id!r}"
        )
    return run_id


def resolve_run_id(
    run_id: str | None,
    checkpoint_dir: Path,
    report_dir: Path,
    force: bool,
) -> str:
    """Pick a run ID whose checkpoint and report cannot be overwritten by default."""
    if run_id is not None:
        _check_run_id(run_id)
        checkpoint = checkpoint_dir / f"{run_id}.pt"
        report = report_dir / f"{run_id}.json"
        if not force and (checkpoint.exists() or report.exists()):
            raise DataError(
                f"run {run_id!r} already has a checkpoint or report; "
                "choose another --run-id or pass --force"
            )
        return run_id

    stamp = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ")
    for suffix in range(1000):
        candidate = stamp if suffix == 0 else f"{stamp}-{suffix}"
        if not (checkpoint_dir / f"{candidate}.pt").exists() and not (
            report_dir / f"{candidate}.json"
        ).exists():
            return candidate
    raise DataError("could not allocate a unique run ID")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        dir=path.parent,
        prefix=f".{path.name}-",
        suffix=".tmp",
        delete=False,
        encoding="utf-8",
        newline="\n",
    ) as stream:
        temp_path = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    os.replace(temp_path, path)


def run_training(
    split_path: Path,
    raw_root: Path = DEFAULT_RAW_ROOT,
    seed: int = DEFAULT_SEED,
    epochs: int = MAX_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    report_dir: Path = DEFAULT_REPORT_DIR,
    run_id: str | None = None,
    force: bool = False,
) -> tuple[Path, Path]:
    if not 1 <= epochs <= MAX_EPOCHS:
        raise DataError(f"epochs must be between 1 and {MAX_EPOCHS}")
    if not 0 <= seed <= MAX_SEED:
        raise DataError(f"seed must be between 0 and {MAX_SEED}, got {seed}")
    if batch_size < 1:
        raise DataError("batch size must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise DataError("learning rate must be positive and finite")

    run_id = resolve_run_id(run_id, checkpoint_dir, report_dir, force)
    manifest = load_manifest(split_path, raw_root=raw_root)
    prepared = prepare_data(manifest)
    training = train_model(prepared, seed, epochs, batch_size, learning_rate)

    checkpoint_path = checkpoint_dir / f"{run_id}.pt"
    report_path = report_dir / f"{run_id}.json"
    checkpoint = _build_checkpoint(
        run_id, prepared, training, seed, epochs, batch_size, learning_rate
    )
    report = _build_report(
        run_id, prepared, training, seed, epochs, batch_size, learning_rate
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)
    _write_json(report_path, report)
    return checkpoint_path, report_path


def _epochs(value: str) -> int:
    number = int(value)
    if not 1 <= number <= MAX_EPOCHS:
        raise argparse.ArgumentTypeError(f"epochs must be between 1 and {MAX_EPOCHS}")
    return number


def _seed(value: str) -> int:
    number = int(value)
    if not 0 <= number <= MAX_SEED:
        raise argparse.ArgumentTypeError(f"seed must be between 0 and {MAX_SEED}")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive and finite")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--split",
        required=True,
        type=Path,
        help="validated split manifest JSON (never generated implicitly)",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW_ROOT,
        help=f"raw dataset root used by the manifest (default: {DEFAULT_RAW_ROOT})",
    )
    parser.add_argument(
        "--seed",
        type=_seed,
        default=DEFAULT_SEED,
        help=f"training seed, 0-{MAX_SEED} (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--epochs",
        type=_epochs,
        default=MAX_EPOCHS,
        help=f"maximum training epochs, 1-{MAX_EPOCHS} (default: {MAX_EPOCHS})",
    )
    parser.add_argument(
        "--batch-size", type=_positive_int, default=DEFAULT_BATCH_SIZE
    )
    parser.add_argument(
        "--learning-rate", type=_positive_float, default=DEFAULT_LEARNING_RATE
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help=f"checkpoint directory (default: {DEFAULT_CHECKPOINT_DIR})",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help=f"report directory (default: {DEFAULT_REPORT_DIR})",
    )
    parser.add_argument("--run-id", help="explicit output name; refuses to overwrite")
    parser.add_argument("--force", action="store_true", help="overwrite an explicit run ID")
    args = parser.parse_args()

    try:
        checkpoint_path, report_path = run_training(
            args.split,
            raw_root=args.raw_root,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            checkpoint_dir=args.checkpoint_dir,
            report_dir=args.report_dir,
            run_id=args.run_id,
            force=args.force,
        )
    except (DataError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    with report_path.open("r", encoding="utf-8") as stream:
        report = json.load(stream)
    print(f"selected epoch: {report['training']['selected_epoch']}")
    for split in SPLIT_NAMES:
        metrics = report["metrics"][split]
        print(
            f"{split}: accuracy {metrics['accuracy']:.4f}, "
            f"macro F1 {metrics['macro_f1']:.4f}"
        )
    print(f"wrote {checkpoint_path}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
