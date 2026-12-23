"""Predict action labels from live MPU6050 UDP samples.

Loads a training checkpoint, binds the same UDP port as the recorder
(default 0.0.0.0:5005), and prints one class label every time a new 200-sample
window (100-sample stride) is ready::

    python -m tools.predict_udp --checkpoint artifacts/checkpoints/run.pt
"""

from __future__ import annotations

import argparse
import socket
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tools.log_udp import DEFAULT_HOST, DEFAULT_PORT
from tools.model import FallCNNLSTM
from tools.preprocessing import (
    EXPECTED_DELTA_US,
    MEDIAN_DELTA_TOLERANCE_US,
    SAMPLE_RATE_HZ,
    WINDOW_SAMPLES,
    WINDOW_STRIDE,
    StreamingWindowBuffer,
    features_from_sample,
    normalize_window,
    validate_feature_order,
)
from tools.protocol import PacketError, RawSample, parse_packet


class CheckpointError(ValueError):
    """The checkpoint is missing, malformed, or incompatible with inference."""


@dataclass(frozen=True)
class LoadedCheckpoint:
    model: FallCNNLSTM
    class_map: tuple[str, ...]
    feature_order: tuple[str, ...]
    sample_rate_hz: int
    window_samples: int
    window_stride: int
    mean: np.ndarray
    std: np.ndarray


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckpointError(message)


def _checkpoint_numbers(
    values, expected_length: int, name: str
) -> np.ndarray:
    _require(
        isinstance(values, (list, tuple)) and len(values) == expected_length,
        f"checkpoint {name} must be a list of {expected_length} numbers",
    )
    for value in values:
        _require(
            isinstance(value, (int, float)) and not isinstance(value, bool),
            f"checkpoint {name} must contain only numbers",
        )
    array = np.asarray(values, dtype=np.float64)
    _require(np.isfinite(array).all(), f"checkpoint {name} must be finite")
    return array


def load_checkpoint(path: Path) -> LoadedCheckpoint:
    """Load a training checkpoint and validate its inference contract."""
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint not found: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(f"cannot load checkpoint {path}: {exc}") from exc
    _require(isinstance(checkpoint, dict), "checkpoint must be a mapping")

    raw_class_map = checkpoint.get("class_map")
    _require(
        isinstance(raw_class_map, (list, tuple)) and len(raw_class_map) > 0,
        "checkpoint class_map must be a non-empty list",
    )
    assert isinstance(raw_class_map, (list, tuple))
    class_map = tuple(raw_class_map)
    _require(
        all(isinstance(label, str) and label.strip() for label in class_map),
        "checkpoint class_map must contain non-empty strings",
    )
    _require(
        len(set(class_map)) == len(class_map),
        "checkpoint class_map must not contain duplicates",
    )

    raw_feature_order = checkpoint.get("feature_order")
    _require(
        isinstance(raw_feature_order, (list, tuple)),
        "checkpoint feature_order must be a list",
    )
    try:
        feature_order = validate_feature_order(raw_feature_order)
    except ValueError as exc:
        raise CheckpointError(f"checkpoint {exc}") from exc

    sample_rate = checkpoint.get("sample_rate_hz")
    _require(
        isinstance(sample_rate, (int, float))
        and not isinstance(sample_rate, bool)
        and float(sample_rate) == float(SAMPLE_RATE_HZ),
        f"checkpoint sample_rate_hz must be {SAMPLE_RATE_HZ}, got {sample_rate!r}",
    )

    window_samples = checkpoint.get("window_samples")
    _require(
        type(window_samples) is int and window_samples == WINDOW_SAMPLES,
        f"checkpoint window_samples must be {WINDOW_SAMPLES}, got {window_samples!r}",
    )

    window_stride = checkpoint.get("window_stride", WINDOW_STRIDE)
    _require(
        type(window_stride) is int and window_stride == WINDOW_STRIDE,
        f"checkpoint window_stride must be {WINDOW_STRIDE}, got {window_stride!r}",
    )

    normalization = checkpoint.get("normalization")
    _require(
        isinstance(normalization, dict),
        "checkpoint normalization must contain mean and std",
    )
    assert isinstance(normalization, dict)
    mean = _checkpoint_numbers(
        normalization.get("mean"), len(feature_order), "normalization.mean"
    )
    std = _checkpoint_numbers(
        normalization.get("std"), len(feature_order), "normalization.std"
    )
    _require(np.all(std > 0.0), "checkpoint normalization.std must be positive")

    state_dict = checkpoint.get("model_state")
    _require(isinstance(state_dict, dict), "checkpoint model_state must be a state dict")
    model = FallCNNLSTM(num_classes=len(class_map))
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise CheckpointError(
            f"checkpoint model_state does not match {len(class_map)} classes: {exc}"
        ) from exc
    model.eval()

    if "parameter_count" in checkpoint:
        parameter_count = checkpoint["parameter_count"]
        actual_count = sum(parameter.numel() for parameter in model.parameters())
        _require(
            type(parameter_count) is int and parameter_count == actual_count,
            f"checkpoint parameter_count {parameter_count!r} does not match "
            f"instantiated model ({actual_count})",
        )

    return LoadedCheckpoint(
        model=model,
        class_map=class_map,
        feature_order=feature_order,
        sample_rate_hz=int(SAMPLE_RATE_HZ),
        window_samples=WINDOW_SAMPLES,
        window_stride=WINDOW_STRIDE,
        mean=mean,
        std=std,
    )


class LivePredictor:
    """Validate live sample cadence, buffer windows, and run the model."""

    def __init__(self, checkpoint: LoadedCheckpoint) -> None:
        self.checkpoint = checkpoint
        self.buffer = StreamingWindowBuffer(
            checkpoint.window_samples, checkpoint.window_stride
        )
        self._last: tuple[int, int] | None = None
        self.resets = 0

    def _is_contiguous(self, sample: RawSample) -> bool:
        if self._last is None:
            return True
        last_t_us, last_seq = self._last
        delta = sample.t_us - last_t_us
        seq_step = sample.seq - last_seq
        return (
            seq_step == 1
            and abs(delta - EXPECTED_DELTA_US) <= MEDIAN_DELTA_TOLERANCE_US
        )

    def process_sample(self, sample: RawSample) -> str | None:
        if not self._is_contiguous(sample):
            self.buffer.reset()
            self.resets += 1
        self._last = (sample.t_us, sample.seq)

        features = features_from_sample(sample, self.checkpoint.feature_order)
        window = self.buffer.add(features)
        if window is None:
            return None

        normalized = normalize_window(
            window, self.checkpoint.mean, self.checkpoint.std
        )
        tensor = torch.from_numpy(normalized).unsqueeze(0)
        with torch.no_grad():
            logits = self.checkpoint.model(tensor)
        index = int(logits.argmax(dim=1).item())
        return self.checkpoint.class_map[index]


def serve_forever(host: str, port: int, predictor: LivePredictor) -> int:
    """Receive UDP packets until interrupted; return skipped malformed count."""
    skipped = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        print(f"listening on {host}:{port}", file=sys.stderr, flush=True)
        try:
            while True:
                payload, _ = sock.recvfrom(256)
                try:
                    sample = parse_packet(payload)
                except PacketError:
                    skipped += 1
                    continue
                label = predictor.process_sample(sample)
                if label is not None:
                    print(label, flush=True)
        except KeyboardInterrupt:
            pass
    return skipped


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="trained checkpoint .pt file",
    )
    parser.add_argument(
        "--host", default=DEFAULT_HOST, help=f"UDP bind address (default: {DEFAULT_HOST})"
    )
    parser.add_argument(
        "--port",
        type=_port,
        default=DEFAULT_PORT,
        help=f"UDP listen port (default: {DEFAULT_PORT})",
    )
    args = parser.parse_args()

    try:
        checkpoint = load_checkpoint(args.checkpoint)
    except CheckpointError as exc:
        raise SystemExit(f"error: {exc}") from exc

    predictor = LivePredictor(checkpoint)
    try:
        skipped = serve_forever(args.host, args.port, predictor)
    except OSError as exc:
        raise SystemExit(f"error: {exc}") from exc
    print(f"skipped {skipped} malformed packets", file=sys.stderr)


if __name__ == "__main__":
    main()
