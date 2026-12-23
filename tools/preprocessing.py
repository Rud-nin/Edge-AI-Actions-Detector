"""Shared feature, window, and normalization operations for offline and live paths."""

from __future__ import annotations

from collections import deque
from typing import Sequence

import numpy as np

from tools.protocol import RawSample

FEATURE_ORDER = ("ax", "ay", "az", "rms")
WINDOW_SAMPLES = 200
WINDOW_STRIDE = 100
SAMPLE_RATE_HZ = 50

EXPECTED_DELTA_US = 20_000
MEDIAN_DELTA_TOLERANCE_US = 2_000
MAX_JITTER_US = 30_000
MAX_GAP_MISSING_SAMPLES = 10


def validate_feature_order(feature_order: Sequence[str]) -> tuple[str, ...]:
    order = tuple(feature_order)
    if (
        len(order) != len(FEATURE_ORDER)
        or not all(isinstance(name, str) for name in order)
        or len(set(order)) != len(order)
        or set(order) != set(FEATURE_ORDER)
    ):
        raise ValueError(
            f"feature_order must be a permutation of {FEATURE_ORDER}, got {order!r}"
        )
    return order


def _feature_map(ax, ay, az) -> dict[str, np.ndarray]:
    ax_values = np.asarray(ax, dtype=np.float64)
    ay_values = np.asarray(ay, dtype=np.float64)
    az_values = np.asarray(az, dtype=np.float64)
    rms = np.sqrt(ax_values * ax_values + ay_values * ay_values + az_values * az_values)
    return {"ax": ax_values, "ay": ay_values, "az": az_values, "rms": rms}


def features_from_axes(
    ax, ay, az, feature_order: Sequence[str] = FEATURE_ORDER
) -> np.ndarray:
    """Return features in ``feature_order`` from raw accelerometer counts."""
    order = validate_feature_order(feature_order)
    values = _feature_map(ax, ay, az)
    return np.stack([values[name] for name in order], axis=-1)


def features_from_sample(
    sample: RawSample, feature_order: Sequence[str] = FEATURE_ORDER
) -> np.ndarray:
    """Convert one parsed packet to the four features in checkpoint order."""
    return features_from_axes(sample.ax, sample.ay, sample.az, feature_order)


def normalize_window(window: np.ndarray, mean, std) -> np.ndarray:
    """Z-score normalize window(s) whose last axis is the feature axis."""
    values = np.asarray(window, dtype=np.float64)
    mean_values = np.asarray(mean, dtype=np.float64)
    std_values = np.asarray(std, dtype=np.float64)
    if (
        mean_values.ndim != 1
        or std_values.ndim != 1
        or mean_values.shape != std_values.shape
        or mean_values.size == 0
    ):
        raise ValueError("normalization mean/std must be 1-D arrays of equal non-zero length")
    if values.ndim < 2 or values.shape[-1] != mean_values.size:
        raise ValueError(
            f"window last axis must match {mean_values.size} features, got {values.shape}"
        )
    if (
        not np.isfinite(mean_values).all()
        or not np.isfinite(std_values).all()
        or np.any(std_values <= 0.0)
    ):
        raise ValueError("normalization mean/std must be finite with positive std")
    return ((values - mean_values) / std_values).astype(np.float32)


def segment_bounds(
    length: int, gap_starts: Sequence[int] = ()
) -> list[tuple[int, int]]:
    """Split ``[0, length)`` at each gap start into contiguous segments."""
    bounds: list[tuple[int, int]] = []
    start = 0
    for stop in (*gap_starts, length):
        bounds.append((start, stop))
        start = stop
    return bounds


def count_windows(
    length: int,
    gap_starts: Sequence[int] = (),
    window_samples: int = WINDOW_SAMPLES,
    stride: int = WINDOW_STRIDE,
) -> int:
    return sum(
        (stop - start - window_samples) // stride + 1
        for start, stop in segment_bounds(length, gap_starts)
        if stop - start >= window_samples
    )


class StreamingWindowBuffer:
    """Keep the latest window and emit a window every ``stride`` new samples."""

    def __init__(
        self, window_samples: int = WINDOW_SAMPLES, stride: int = WINDOW_STRIDE
    ) -> None:
        if window_samples < 1 or stride < 1:
            raise ValueError("window_samples and stride must be positive")
        self.window_samples = window_samples
        self.stride = stride
        self._samples: deque[np.ndarray] = deque(maxlen=window_samples)
        self._added = 0
        self._feature_size: int | None = None

    def reset(self) -> None:
        self._samples.clear()
        self._added = 0
        self._feature_size = None

    @property
    def count(self) -> int:
        return len(self._samples)

    def add(self, features) -> np.ndarray | None:
        row = np.array(features, dtype=np.float64)
        if row.ndim != 1:
            raise ValueError(f"features must be a 1-D row, got shape {row.shape}")
        if self._feature_size is None:
            self._feature_size = row.size
        elif row.size != self._feature_size:
            raise ValueError(
                f"feature size changed from {self._feature_size} to {row.size}"
            )
        self._samples.append(row)
        self._added += 1
        if len(self._samples) < self.window_samples:
            return None
        if (self._added - self.window_samples) % self.stride != 0:
            return None
        return np.stack(self._samples, axis=0)
