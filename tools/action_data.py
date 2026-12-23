"""Validate split manifests and prepare normalized action windows in memory.

Raw recordings remain the source of truth: this module reads the recordings
named by a manifest, validates capture quality, and builds float32 arrays once
per run. It never chooses splits and never writes dataset files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import numpy as np

from tools.preprocessing import (
    EXPECTED_DELTA_US,
    FEATURE_ORDER,
    MAX_GAP_MISSING_SAMPLES,
    MAX_JITTER_US,
    MEDIAN_DELTA_TOLERANCE_US,
    SAMPLE_RATE_HZ,
    WINDOW_SAMPLES,
    WINDOW_STRIDE,
    StreamingWindowBuffer,
    count_windows,
    features_from_axes,
    normalize_window,
    segment_bounds,
)
from tools.protocol import INT16_MAX, INT16_MIN, INT64_MAX, UINT32_MAX

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_ROOT = REPO_ROOT / "artifacts" / "datasets" / "raw"

SCHEMA_VERSION = 1
SPLIT_NAMES = ("train", "validation", "test")
CSV_FIELDS = ("t_us", "seq", "ax", "ay", "az", "gx", "gy", "gz", "temp_raw")

PROPORTION_SUM_TOLERANCE = 1e-6
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_INTEGER_RE = re.compile(r"[+-]?\d+\Z")
_FIELD_BOUNDS = {
    "t_us": (0, INT64_MAX),
    "seq": (0, UINT32_MAX),
    "ax": (INT16_MIN, INT16_MAX),
    "ay": (INT16_MIN, INT16_MAX),
    "az": (INT16_MIN, INT16_MAX),
    "gx": (INT16_MIN, INT16_MAX),
    "gy": (INT16_MIN, INT16_MAX),
    "gz": (INT16_MIN, INT16_MAX),
    "temp_raw": (INT16_MIN, INT16_MAX),
}

CAPTURE_CONTRACT: dict[str, object] = {
    "sensor": "MPU6050",
    "sample_rate_hz": SAMPLE_RATE_HZ,
    "dlpf_accel_bandwidth_hz": 21,
    "accelerometer_range_g": 2,
    "timestamp_unit": "microseconds",
    "timestamp_clock": "device_elapsed",
    "sequence_field": "seq",
}


class DataError(ValueError):
    """Prepared data or a split manifest does not satisfy the contract."""


class ManifestError(DataError):
    """The split manifest is malformed, unsafe, or inconsistent."""


class RecordingError(DataError):
    """A raw recording is missing, malformed, or captures a bad cadence."""


@dataclass(frozen=True)
class ManifestRecording:
    recording_id: str
    path: str
    sha256: str
    label: str
    group_id: str
    split: str


@dataclass(frozen=True)
class Manifest:
    split_id: str
    created_utc: str
    seed: int
    requested_proportions: Mapping[str, float]
    recordings: tuple[ManifestRecording, ...]
    raw_root: Path
    path: Path | None = None

    @property
    def class_map(self) -> tuple[str, ...]:
        return tuple(sorted({recording.label for recording in self.recordings}))


@dataclass(frozen=True)
class RecordingStats:
    sample_count: int
    window_count: int
    median_delta_us: float
    min_delta_us: int
    max_delta_us: int
    packet_gaps: int


@dataclass(frozen=True)
class RecordingData:
    path: Path
    features: np.ndarray  # (samples, 4) raw ax, ay, az, RMS
    stats: RecordingStats
    gap_starts: tuple[int, ...] = ()  # row index that begins a new contiguous segment


@dataclass(frozen=True)
class RecordingDiagnostics:
    recording_id: str
    path: str
    label: str
    group_id: str
    split: str
    sample_count: int
    window_count: int
    median_delta_us: float
    min_delta_us: int
    max_delta_us: int
    packet_gaps: int


@dataclass(frozen=True)
class PreparedSplit:
    x: np.ndarray  # (windows, 200, 4) float32, normalized
    y: np.ndarray  # (windows,) int64 class indices


@dataclass(frozen=True)
class PreparedData:
    manifest: Manifest
    class_map: tuple[str, ...]
    mean: np.ndarray  # four features in FEATURE_ORDER
    std: np.ndarray
    splits: Mapping[str, PreparedSplit]
    diagnostics: tuple[RecordingDiagnostics, ...]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ManifestError(message)


def _safe_relative_path(value: Any, raw_root: Path) -> tuple[str, Path]:
    _require(isinstance(value, str) and value, f"invalid recording path: {value!r}")
    assert isinstance(value, str)
    _require("\0" not in value, f"unsafe recording path (NUL): {value!r}")
    _require("\\" not in value, f"unsafe recording path (backslash): {value!r}")
    relative = PurePosixPath(value)
    parts = relative.parts
    _require(not relative.is_absolute(), f"recording path must be relative: {value!r}")
    _require(
        len(parts) == 2 and all(part not in {"", ".", ".."} for part in parts),
        f"recording path must be <label>/<recording>.csv: {value!r}",
    )
    _require(relative.suffix == ".csv", f"recording must be a .csv file: {value!r}")
    root = raw_root.resolve()
    candidate = (raw_root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ManifestError(f"recording path escapes the raw dataset root: {value!r}") from exc
    return relative.as_posix(), candidate


def _validate_proportions(value: Any) -> dict[str, float]:
    _require(isinstance(value, dict), "requested_proportions must be an object")
    assert isinstance(value, dict)
    _require(
        set(value) == set(SPLIT_NAMES),
        "requested_proportions must contain exactly train, validation, test",
    )
    proportions: dict[str, float] = {}
    for split in SPLIT_NAMES:
        number = value[split]
        _require(
            isinstance(number, (int, float)) and not isinstance(number, bool),
            f"requested_proportions.{split} must be a number",
        )
        assert isinstance(number, (int, float))
        proportion = float(number)
        _require(
            math.isfinite(proportion) and proportion > 0.0,
            f"requested_proportions.{split} must be positive and finite",
        )
        proportions[split] = proportion
    total = sum(proportions.values())
    _require(
        abs(total - 1.0) <= PROPORTION_SUM_TOLERANCE,
        f"requested_proportions must sum to 1, got {total:.6f}",
    )
    return proportions


def validate_manifest(
    data: Any, raw_root: Path = DEFAULT_RAW_ROOT, manifest_path: Path | None = None
) -> Manifest:
    """Validate a parsed manifest and every file/hash it references."""
    _require(isinstance(data, dict), "split manifest must be a JSON object")
    assert isinstance(data, dict)

    version = data.get("schema_version")
    _require(
        type(version) is int and version == SCHEMA_VERSION,
        f"unsupported schema_version: {version!r} (expected {SCHEMA_VERSION})",
    )
    split_id = data.get("split_id")
    _require(isinstance(split_id, str) and split_id.strip() != "", "split_id must be non-empty")
    created_utc = data.get("created_utc")
    _require(
        isinstance(created_utc, str) and created_utc.strip() != "",
        "created_utc must be a non-empty string",
    )
    seed = data.get("seed")
    _require(type(seed) is int, "seed must be an integer")
    proportions = _validate_proportions(data.get("requested_proportions"))

    capture = data.get("capture_contract")
    _require(isinstance(capture, dict), "capture_contract must be an object")
    assert isinstance(capture, dict)
    for key, expected in CAPTURE_CONTRACT.items():
        _require(
            capture.get(key) == expected,
            f"capture_contract.{key} must be {expected!r}, got {capture.get(key)!r}",
        )

    raw_recordings = data.get("recordings")
    _require(isinstance(raw_recordings, list) and raw_recordings, "recordings must be non-empty")
    assert isinstance(raw_recordings, list)

    recordings: list[ManifestRecording] = []
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for index, item in enumerate(raw_recordings):
        where = f"recordings[{index}]"
        _require(isinstance(item, dict), f"{where} must be an object")
        assert isinstance(item, dict)

        recording_id = item.get("recording_id")
        _require(
            isinstance(recording_id, str) and recording_id.strip() != "",
            f"{where}.recording_id must be non-empty",
        )
        assert isinstance(recording_id, str)
        _require(recording_id not in seen_ids, f"duplicate recording_id: {recording_id!r}")
        seen_ids.add(recording_id)

        path, absolute_path = _safe_relative_path(item.get("path"), raw_root)
        _require(path not in seen_paths, f"duplicate recording path: {path!r}")
        seen_paths.add(path)

        digest = item.get("sha256")
        _require(
            isinstance(digest, str) and _SHA256_RE.fullmatch(digest) is not None,
            f"{where}.sha256 must be 64 lowercase hexadecimal characters",
        )
        assert isinstance(digest, str)
        _require(absolute_path.is_file(), f"recording file not found: {absolute_path}")
        actual_digest = file_sha256(absolute_path)
        _require(
            actual_digest == digest,
            f"sha256 mismatch for {path}: manifest {digest}, file {actual_digest}",
        )

        label = item.get("label")
        expected_label = PurePosixPath(path).parts[0]
        _require(
            isinstance(label, str) and label == expected_label,
            f"{where}.label must equal the parent directory {expected_label!r}",
        )
        assert isinstance(label, str)

        group_id = item.get("group_id")
        _require(
            isinstance(group_id, str) and group_id.strip() != "",
            f"{where}.group_id must be non-empty",
        )
        assert isinstance(group_id, str)

        split = item.get("split")
        _require(split in SPLIT_NAMES, f"{where}.split must be one of {SPLIT_NAMES}")
        assert isinstance(split, str)

        recordings.append(
            ManifestRecording(
                recording_id=recording_id,
                path=path,
                sha256=digest,
                label=label,
                group_id=group_id,
                split=split,
            )
        )

    group_splits: dict[str, str] = {}
    for recording in recordings:
        previous = group_splits.setdefault(recording.group_id, recording.split)
        _require(
            previous == recording.split,
            f"group {recording.group_id!r} crosses splits: {previous} and {recording.split}",
        )

    labels = sorted({recording.label for recording in recordings})
    for split in SPLIT_NAMES:
        assigned = [recording for recording in recordings if recording.split == split]
        _require(assigned, f"split {split!r} has no recordings")
        present = {recording.label for recording in assigned}
        missing = sorted(set(labels) - present)
        _require(
            not missing,
            f"split {split!r} is missing labels {missing}; regenerate the split manifest",
        )

    return Manifest(
        split_id=split_id,
        created_utc=created_utc,
        seed=seed,
        requested_proportions=proportions,
        recordings=tuple(recordings),
        raw_root=raw_root,
        path=manifest_path,
    )


def load_manifest(path: Path, raw_root: Path = DEFAULT_RAW_ROOT) -> Manifest:
    manifest_path = Path(path).expanduser()
    if not manifest_path.is_file():
        raise ManifestError(f"split manifest not found: {manifest_path}")
    if not Path(raw_root).is_dir():
        raise ManifestError(f"raw dataset root not found: {raw_root}")
    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read split manifest {manifest_path}: {exc}") from exc
    return validate_manifest(data, raw_root=Path(raw_root), manifest_path=manifest_path)


def _parse_integer(value: str, path: Path, line: int, field: str) -> int:
    text = value.strip()
    if not _INTEGER_RE.fullmatch(text):
        raise RecordingError(f"{path}:{line}: {field} is not an integer: {value!r}")
    number = int(text)
    minimum, maximum = _FIELD_BOUNDS[field]
    if not minimum <= number <= maximum:
        raise RecordingError(
            f"{path}:{line}: {field} outside wire range {minimum}..{maximum}: {number}"
        )
    return number


def read_recording_csv(path: Path) -> RecordingData:
    """Read one raw recording and validate header, integers, cadence, and gaps."""
    path = Path(path)
    if not path.is_file():
        raise RecordingError(f"recording not found: {path}")
    rows: list[tuple[int, ...]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, None)
            if tuple(header or ()) != CSV_FIELDS:
                raise RecordingError(
                    f"{path}: expected header {','.join(CSV_FIELDS)}, got {header!r}"
                )
            for line, row in enumerate(reader, start=2):
                if len(row) != len(CSV_FIELDS):
                    raise RecordingError(
                        f"{path}:{line}: expected {len(CSV_FIELDS)} fields, got {len(row)}"
                    )
                rows.append(
                    tuple(
                        _parse_integer(value, path, line, field)
                        for value, field in zip(row, CSV_FIELDS)
                    )
                )
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise RecordingError(f"cannot read recording {path}: {exc}") from exc

    if len(rows) < WINDOW_SAMPLES:
        raise RecordingError(
            f"{path}: {len(rows)} samples cannot form one {WINDOW_SAMPLES}-sample window"
        )

    timestamps = [row[0] for row in rows]
    sequences = [row[1] for row in rows]
    gap_starts: list[int] = []
    for index in range(1, len(rows)):
        delta = timestamps[index] - timestamps[index - 1]
        if delta <= 0:
            raise RecordingError(
                f"{path}: t_us is not strictly increasing at line {index + 2}"
            )
        seq_step = sequences[index] - sequences[index - 1]
        if seq_step < 1:
            raise RecordingError(
                f"{path}: seq is not strictly increasing at line {index + 2}"
            )
        missing = seq_step - 1
        if missing > MAX_GAP_MISSING_SAMPLES:
            raise RecordingError(
                f"{path}: packet gap of {missing} missing samples before line "
                f"{index + 2} exceeds limit {MAX_GAP_MISSING_SAMPLES}"
            )
        if missing == 0:
            if delta > MAX_JITTER_US:
                raise RecordingError(
                    f"{path}: timestamp gap of {delta} us before line {index + 2} "
                    "without missing sequence samples"
                )
        else:
            expected = seq_step * EXPECTED_DELTA_US
            tolerance = seq_step * MEDIAN_DELTA_TOLERANCE_US
            if abs(delta - expected) > tolerance:
                raise RecordingError(
                    f"{path}: timestamp delta {delta} us before line {index + 2} "
                    f"does not match seq gap of {missing} missing samples"
                )
            gap_starts.append(index)

    deltas = np.diff(np.asarray(timestamps, dtype=np.int64))
    median_delta = float(np.median(deltas))
    if abs(median_delta - EXPECTED_DELTA_US) > MEDIAN_DELTA_TOLERANCE_US:
        raise RecordingError(
            f"{path}: median sample spacing {median_delta:.0f} us is inconsistent with "
            f"{EXPECTED_DELTA_US} us ({SAMPLE_RATE_HZ} Hz)"
        )

    values = np.asarray(rows, dtype=np.float64)
    features = features_from_axes(values[:, 2], values[:, 3], values[:, 4])
    if not np.isfinite(features).all():
        raise RecordingError(f"{path}: recording contains non-finite feature values")

    gap_tuple = tuple(gap_starts)
    window_count = count_windows(len(rows), gap_tuple)
    if window_count == 0:
        raise RecordingError(
            f"{path}: no contiguous segment can form one {WINDOW_SAMPLES}-sample window"
        )

    stats = RecordingStats(
        sample_count=len(rows),
        window_count=window_count,
        median_delta_us=median_delta,
        min_delta_us=int(deltas.min()),
        max_delta_us=int(deltas.max()),
        packet_gaps=len(gap_tuple),
    )
    return RecordingData(path=path, features=features, stats=stats, gap_starts=gap_tuple)


def _windows(features: np.ndarray, gap_starts: tuple[int, ...] = ()) -> np.ndarray:
    windows: list[np.ndarray] = []
    for start, stop in segment_bounds(len(features), gap_starts):
        buffer = StreamingWindowBuffer()
        for row in features[start:stop]:
            window = buffer.add(row)
            if window is not None:
                windows.append(window)
    if not windows:
        raise RecordingError(
            f"no contiguous segment can form one {WINDOW_SAMPLES}-sample window"
        )
    return np.stack(windows)


def prepare_data(manifest: Manifest) -> PreparedData:
    """Read every recording, fit train-only z-score, and build split arrays once."""
    raw_root = manifest.raw_root.resolve()
    readings: list[tuple[ManifestRecording, RecordingData]] = []
    for recording in manifest.recordings:
        path = (raw_root / PurePosixPath(recording.path)).resolve()
        readings.append((recording, read_recording_csv(path)))

    train_features = [
        data.features for rec, data in readings if rec.split == "train"
    ]
    if not train_features:
        raise DataError("manifest has no training recordings")
    raw_train = np.concatenate(train_features, axis=0)
    mean = raw_train.mean(axis=0, dtype=np.float64)
    std = raw_train.std(axis=0, dtype=np.float64)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise DataError("normalization statistics are not finite")
    if np.any(std <= 0.0):
        zero_features = [FEATURE_ORDER[i] for i in np.flatnonzero(std <= 0.0)]
        raise DataError(
            "zero standard deviation in training data for features: "
            + ", ".join(zero_features)
        )

    class_map = manifest.class_map
    label_index = {label: index for index, label in enumerate(class_map)}
    split_x: dict[str, list[np.ndarray]] = {split: [] for split in SPLIT_NAMES}
    split_y: dict[str, list[np.ndarray]] = {split: [] for split in SPLIT_NAMES}
    diagnostics: list[RecordingDiagnostics] = []

    for recording, data in readings:
        windows = _windows(data.features, data.gap_starts)
        normalized = normalize_window(windows, mean, std)
        split_x[recording.split].append(normalized)
        split_y[recording.split].append(
            np.full(len(normalized), label_index[recording.label], dtype=np.int64)
        )
        diagnostics.append(
            RecordingDiagnostics(
                recording_id=recording.recording_id,
                path=recording.path,
                label=recording.label,
                group_id=recording.group_id,
                split=recording.split,
                sample_count=data.stats.sample_count,
                window_count=data.stats.window_count,
                median_delta_us=data.stats.median_delta_us,
                min_delta_us=data.stats.min_delta_us,
                max_delta_us=data.stats.max_delta_us,
                packet_gaps=data.stats.packet_gaps,
            )
        )

    splits: dict[str, PreparedSplit] = {}
    for split in SPLIT_NAMES:
        if not split_x[split]:
            raise DataError(f"split {split!r} produced no windows")
        splits[split] = PreparedSplit(
            x=np.concatenate(split_x[split], axis=0),
            y=np.concatenate(split_y[split], axis=0),
        )

    return PreparedData(
        manifest=manifest,
        class_map=class_map,
        mean=mean,
        std=std,
        splits=splits,
        diagnostics=tuple(diagnostics),
    )
