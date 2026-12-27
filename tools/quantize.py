"""Post-training quantize a training checkpoint for ESP32-S3 with ESP-PPQ."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from tools.action_data import DEFAULT_RAW_ROOT, FEATURE_ORDER, REPO_ROOT, WINDOW_SAMPLES, load_manifest, prepare_data
from tools.model import FallCNNLSTM, NUM_FEATURES

DEFAULT_EXPORT_DIR = REPO_ROOT / "artifacts" / "exports"


def _input_batch(batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return batch[0]


def quantize(checkpoint_path: Path, split_path: Path, raw_root: Path, output: Path) -> Path:
    from esp_ppq.api import espdl_quantize_torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("feature_order") != list(FEATURE_ORDER):
        raise ValueError("checkpoint feature order does not match the model contract")
    prepared = prepare_data(load_manifest(split_path, raw_root=raw_root))
    if checkpoint.get("split_id") != prepared.manifest.split_id:
        raise ValueError("checkpoint and calibration split IDs differ")
    if checkpoint.get("class_map") != list(prepared.class_map):
        raise ValueError("checkpoint and calibration split class maps differ")
    if not torch.equal(
        torch.tensor(checkpoint["normalization"]["mean"], dtype=torch.float64),
        torch.from_numpy(prepared.mean),
    ) or not torch.equal(
        torch.tensor(checkpoint["normalization"]["std"], dtype=torch.float64),
        torch.from_numpy(prepared.std),
    ):
        raise ValueError("checkpoint and split normalization values differ")

    model = FallCNNLSTM(num_classes=len(prepared.class_map)).cpu().eval()
    model.load_state_dict(checkpoint["model_state"])
    train_x = torch.from_numpy(prepared.splits["train"].x)
    loader = DataLoader(TensorDataset(train_x), batch_size=1, shuffle=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    espdl_quantize_torch(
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
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path, help="matching split manifest JSON")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output", type=Path, help="ESP-DL .espdl output path")
    args = parser.parse_args()
    output = args.output or DEFAULT_EXPORT_DIR / f"{args.checkpoint.stem}.espdl"
    try:
        written = quantize(args.checkpoint, args.split, args.raw_root, output)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    print(f"wrote {written}")


if __name__ == "__main__":
    main()
