"""Check the ESP-PPQ compatibility risk in the repository's CNN-LSTM model.

Risk: the model uses a custom LSTM implemented as a Python loop, so PyTorch
tracing or ESP-PPQ graph quantization could fail on its recurrent operations.
This probe loads a training checkpoint, calibrates only on training windows
from its matching split, exports an ESP32-S3-targeted w8a8 graph, and compares
the original PyTorch logits with ESP-PPQ's TorchExecutor logits.

Result with ESP-PPQ 1.3.18: conversion and TorchExecutor execution succeeded.
On 433 training windows, logit MAE was 0.0474, maximum absolute error was
0.4024, and predicted classes agreed on 420/433 windows (97.0%). The custom
LSTM is therefore compatible with this tested ESP-PPQ path. These training
window results resolve the conversion risk, but do not establish held-out
quantized accuracy or ESP32-S3 firmware parity.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from tools.action_data import DEFAULT_RAW_ROOT, FEATURE_ORDER, WINDOW_SAMPLES, load_manifest, prepare_data
from tools.model import FallCNNLSTM, NUM_FEATURES


def _input_batch(batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return batch[0]


def run_probe(checkpoint_path: Path, split_path: Path, raw_root: Path, output: Path) -> None:
    from esp_ppq.api import espdl_quantize_torch
    from esp_ppq.executor.torch import TorchExecutor

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("feature_order") != list(FEATURE_ORDER):
        raise ValueError("checkpoint feature order does not match the model contract")
    manifest = load_manifest(split_path, raw_root=raw_root)
    prepared = prepare_data(manifest)
    if checkpoint.get("split_id") != manifest.split_id:
        raise ValueError("checkpoint and calibration manifest split IDs differ")
    if checkpoint.get("class_map") != list(prepared.class_map):
        raise ValueError("checkpoint and calibration manifest class maps differ")
    if not np.allclose(checkpoint["normalization"]["mean"], prepared.mean):
        raise ValueError("checkpoint and manifest normalization means differ")
    if not np.allclose(checkpoint["normalization"]["std"], prepared.std):
        raise ValueError("checkpoint and manifest normalization stds differ")

    model = FallCNNLSTM(num_classes=len(prepared.class_map)).cpu().eval()
    model.load_state_dict(checkpoint["model_state"])
    train_x = torch.from_numpy(prepared.splits["train"].x)
    loader = DataLoader(TensorDataset(train_x), batch_size=1, shuffle=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    graph = espdl_quantize_torch(
        model=model,
        espdl_export_file=str(output),
        calib_dataloader=loader,
        calib_steps=len(loader),
        input_shape=[1, WINDOW_SAMPLES, NUM_FEATURES],
        target="esp32s3",
        num_of_bits=8,
        collate_fn=_input_batch,
        device="cpu",
        error_report=False,
        skip_export=False,
        export_test_values=True,
        verbose=1,
    )

    executor = TorchExecutor(graph=graph, device="cpu")
    max_abs_error = 0.0
    sum_abs_error = 0.0
    element_count = 0
    matching_classes = 0
    sample_count = 0
    with torch.no_grad():
        for (x,) in loader:
            reference = model(x)
            quantized = executor(x)[0]
            if reference.shape != quantized.shape or not torch.isfinite(quantized).all():
                raise RuntimeError("ESP-PPQ executor returned invalid logits")
            error = (reference - quantized).abs()
            max_abs_error = max(max_abs_error, float(error.max()))
            sum_abs_error += float(error.sum())
            element_count += error.numel()
            matching_classes += int((reference.argmax(1) == quantized.argmax(1)).sum())
            sample_count += len(x)
    print(f"checkpoint: {checkpoint_path}")
    print(f"export: {output}")
    print(f"train windows compared: {sample_count}")
    print(f"logit MAE: {sum_abs_error / element_count:.8g}")
    print(f"logit max absolute error: {max_abs_error:.8g}")
    print(f"class agreement: {matching_classes}/{sample_count} ({matching_classes / sample_count:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output", type=Path, default=Path("artifacts/exports/quantize-probe.espdl"))
    args = parser.parse_args()
    run_probe(args.checkpoint, args.split, args.raw_root, args.output)


if __name__ == "__main__":
    main()
