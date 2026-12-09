import argparse
import hashlib
import json
from pathlib import Path

import pytest
import torch

from tools.action_data import (
    CAPTURE_CONTRACT,
    CSV_FIELDS,
    DataError,
    PreparedData,
    load_manifest,
    prepare_data,
)
from tools.model import PARAMETER_COUNT, WINDOW_SAMPLES, FallCNNLSTM
from tools.train import (
    MAX_SEED,
    _seed,
    compute_metrics,
    predict,
    run_training,
    select_best_epoch,
    set_deterministic_seed,
)

SPLITS = ("train", "validation", "test")


def write_recording(path: Path, ax: int, ay: int, az: int, count: int = 200) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(CSV_FIELDS)]
    timestamp = 1_000_000
    for index in range(count):
        if index:
            timestamp += 20_000
        lines.append(f"{timestamp},{index},{ax},{ay},{az},0,0,0,0")
    path.write_text("\n".join(lines) + "\n")
    return path


def write_dataset(tmp_path: Path) -> tuple[Path, Path]:
    raw_root = tmp_path / "raw"
    recordings = []
    for label_index, label in enumerate(("fall", "sitting", "walking")):
        for split in SPLITS:
            relative = f"{label}/{label}-{split}.csv"
            path = write_recording(
                raw_root / relative,
                ax=label_index * 10 + 1,
                ay=label_index * 10 + 2,
                az=label_index * 10 + 10,
            )
            recordings.append(
                {
                    "recording_id": path.stem,
                    "path": relative,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "label": label,
                    "group_id": relative,
                    "split": split,
                }
            )
    manifest = {
        "schema_version": 1,
        "split_id": "split-test",
        "created_utc": "2026-12-09T08:00:00Z",
        "seed": 11,
        "requested_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "capture_contract": dict(CAPTURE_CONTRACT),
        "recordings": recordings,
    }
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(manifest))
    return raw_root, manifest_path


@pytest.mark.parametrize("num_classes", [1, 3, 5])
def test_model_output_and_parameter_count_follow_class_count(num_classes: int) -> None:
    model = FallCNNLSTM(num_classes=num_classes)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    assert parameter_count == PARAMETER_COUNT + 9 * (num_classes - 2)
    with torch.no_grad():
        logits = model(torch.zeros(1, WINDOW_SAMPLES, 4))
    assert logits.shape == (1, num_classes)


def test_select_best_epoch_keeps_earlier_epoch_on_ties() -> None:
    history = [
        {"epoch": 1, "validation_macro_f1": 0.5},
        {"epoch": 2, "validation_macro_f1": 0.7},
        {"epoch": 3, "validation_macro_f1": 0.7},
        {"epoch": 4, "validation_macro_f1": 0.6},
    ]
    assert select_best_epoch(history) == 2


def test_training_writes_selected_checkpoint_and_test_metrics(tmp_path: Path) -> None:
    raw_root, manifest_path = write_dataset(tmp_path)
    checkpoint_dir = tmp_path / "checkpoints"
    report_dir = tmp_path / "reports"

    checkpoint_path, report_path = run_training(
        manifest_path,
        raw_root=raw_root,
        seed=3943,
        epochs=2,
        batch_size=2,
        checkpoint_dir=checkpoint_dir,
        report_dir=report_dir,
        run_id="run-test",
    )

    checkpoint = torch.load(checkpoint_path, weights_only=False)
    report = json.loads(report_path.read_text())
    history = report["training"]["history"]
    best_score = max(entry["validation_macro_f1"] for entry in history)
    earliest_best = next(
        entry["epoch"] for entry in history if entry["validation_macro_f1"] == best_score
    )

    assert checkpoint["selected_epoch"] == earliest_best
    assert report["training"]["selected_epoch"] == earliest_best
    assert checkpoint["split_id"] == "split-test"
    assert checkpoint["seed"] == 3943
    assert checkpoint["class_map"] == ["fall", "sitting", "walking"]
    assert checkpoint["feature_order"] == ["ax", "ay", "az", "rms"]
    assert checkpoint["parameter_count"] == PARAMETER_COUNT + 9
    assert checkpoint["normalization"]["mean"] == report["normalization"]["mean"]
    assert checkpoint["normalization"]["std"] == report["normalization"]["std"]
    assert report["split"]["group_isolation"]["group_isolated"] is True
    assert report["split"]["actual"]["train"]["recordings"] == 3
    assert report["metrics"]["test"]["samples"] == 3
    assert len(report["metrics"]["test"]["confusion_matrix"]) == 3

    model = FallCNNLSTM(num_classes=len(checkpoint["class_map"]))
    model.load_state_dict(checkpoint["model_state"])
    predefined = prepare_data(load_manifest(manifest_path, raw_root=raw_root))
    predictions = predict(model, torch.from_numpy(predefined.splits["test"].x), batch_size=2)
    metrics = compute_metrics(
        predefined.splits["test"].y, predictions, predefined.class_map
    )
    assert metrics["accuracy"] == report["metrics"]["test"]["accuracy"]
    assert metrics["macro_f1"] == report["metrics"]["test"]["macro_f1"]


def test_in_memory_preparation_is_reused_for_all_splits(tmp_path: Path) -> None:
    raw_root, manifest_path = write_dataset(tmp_path)
    prepared: PreparedData = prepare_data(load_manifest(manifest_path, raw_root=raw_root))

    assert set(prepared.splits) == set(SPLITS)
    assert prepared.splits["train"].x.shape == (3, WINDOW_SAMPLES, 4)
    assert prepared.splits["train"].x.dtype.name == "float32"
    assert [diagnostic.split for diagnostic in prepared.diagnostics] == [
        "train",
        "validation",
        "test",
    ] * 3


def test_explicit_run_id_refuses_overwrite_by_default(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "run-test.pt").write_bytes(b"existing")

    with pytest.raises(DataError, match="already has a checkpoint or report"):
        run_training(
            tmp_path / "missing-split.json",
            checkpoint_dir=checkpoint_dir,
            report_dir=tmp_path / "reports",
            run_id="run-test",
        )


@pytest.mark.parametrize("value", ["-1", str(MAX_SEED + 1)])
def test_cli_seed_rejects_out_of_range(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="seed must be between"):
        _seed(value)


def test_invalid_seed_fails_before_manifest_loading(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="seed must be between"):
        run_training(tmp_path / "missing-split.json", seed=-1)
    with pytest.raises(DataError, match="seed must be between"):
        set_deterministic_seed(MAX_SEED + 1)


def test_metrics_flag_unsupported_classes() -> None:
    class_map = ("fall", "sitting", "walking")
    metrics = compute_metrics(
        y_true=[0, 1],
        y_pred=[0, 0],
        class_map=class_map,
    )

    assert metrics["unsupported_classes"] == ["walking"]
    assert metrics["classes"][2]["supported"] is False
    assert metrics["classes"][2]["f1"] is None
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.0) / 2)
