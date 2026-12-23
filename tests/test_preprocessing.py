import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tools.action_data import CAPTURE_CONTRACT, load_manifest, prepare_data, read_recording_csv
from tools.preprocessing import (
    FEATURE_ORDER,
    StreamingWindowBuffer,
    features_from_sample,
    normalize_window,
)
from tools.protocol import RawSample, parse_packet


def write_recording(path: Path, count: int, offset: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["t_us,seq,ax,ay,az,gx,gy,gz,temp_raw"]
    for index in range(count):
        lines.append(
            f"{1_000_000 + index * 20_000},{index + offset},"
            f"{index % 5},{index % 7},{100 + index % 11},1,2,3,4"
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def write_manifest(tmp_path: Path) -> tuple[Path, Path]:
    raw_root = tmp_path / "raw"
    recordings = []
    for split, count, offset in (("train", 300, 0), ("validation", 200, 0), ("test", 200, 0)):
        relative = f"0/{split}.csv"
        path = write_recording(raw_root / relative, count, offset)
        recordings.append(
            {
                "recording_id": split,
                "path": relative,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "label": "0",
                "group_id": relative,
                "split": split,
            }
        )
    manifest = {
        "schema_version": 1,
        "split_id": "split-test",
        "created_utc": "2026-12-09T08:00:00Z",
        "seed": 3943,
        "requested_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "capture_contract": dict(CAPTURE_CONTRACT),
        "recordings": recordings,
    }
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(manifest))
    return raw_root, manifest_path


def test_features_from_sample_uses_requested_order() -> None:
    sample = RawSample(1_000_000, 7, 3, 4, 12, 0, 0, 0, 0)
    assert features_from_sample(sample).tolist() == [3.0, 4.0, 12.0, 13.0]
    assert features_from_sample(sample, ("rms", "ax", "ay", "az")).tolist() == [
        13.0,
        3.0,
        4.0,
        12.0,
    ]
    with pytest.raises(ValueError, match="feature_order"):
        features_from_sample(sample, ("ax", "ay", "ax", "rms"))


def test_normalize_window_uses_saved_mean_and_std() -> None:
    window = np.ones((200, 4), dtype=np.float64)
    mean = [1.0, 2.0, 3.0, 4.0]
    std = [2.0, 2.0, 2.0, 2.0]

    normalized = normalize_window(window, mean, std)

    assert normalized.shape == (200, 4)
    assert normalized.dtype == np.float32
    np.testing.assert_allclose(normalized[0], [0.0, -0.5, -1.0, -1.5])
    with pytest.raises(ValueError, match="positive std"):
        normalize_window(window, mean, [1.0, 0.0, 1.0, 1.0])


def test_streaming_buffer_emits_200_then_every_100_samples() -> None:
    rows = np.arange(500 * 4, dtype=np.float64).reshape(500, 4)
    buffer = StreamingWindowBuffer()
    emitted = []
    for index, row in enumerate(rows):
        window = buffer.add(row)
        if index < 199:
            assert window is None
        elif index == 199:
            assert window is not None
            emitted.append((index, window))
        elif index == 299 or index == 399 or index == 499:
            assert window is not None
            emitted.append((index, window))
        else:
            assert window is None

    assert [index for index, _ in emitted] == [199, 299, 399, 499]
    np.testing.assert_array_equal(emitted[0][1], rows[0:200])
    np.testing.assert_array_equal(emitted[1][1], rows[100:300])
    np.testing.assert_array_equal(emitted[2][1], rows[200:400])
    np.testing.assert_array_equal(emitted[3][1], rows[300:500])


def test_streaming_buffer_reset_discards_partial_window() -> None:
    rows = np.arange(400 * 4, dtype=np.float64).reshape(400, 4)
    buffer = StreamingWindowBuffer()
    for row in rows[:150]:
        assert buffer.add(row) is None
    buffer.reset()
    assert buffer.count == 0

    outputs = [buffer.add(row) for row in rows[:199]]
    assert all(window is None for window in outputs)
    window = buffer.add(rows[199])
    assert window is not None
    np.testing.assert_array_equal(window, rows[:200])


def test_live_and_offline_features_and_normalization_agree(tmp_path: Path) -> None:
    raw_root, manifest_path = write_manifest(tmp_path)
    prepared = prepare_data(load_manifest(manifest_path, raw_root=raw_root))
    train_csv = raw_root / "0" / "train.csv"

    data = read_recording_csv(train_csv)
    with train_csv.open("r", encoding="utf-8") as stream:
        lines = stream.read().splitlines()[1:]
    live_features = np.stack(
        [
            features_from_sample(parse_packet(line.encode("ascii")), FEATURE_ORDER)
            for line in lines
        ]
    )
    np.testing.assert_array_equal(data.features, live_features)

    buffer = StreamingWindowBuffer()
    windows = []
    for row in live_features:
        window = buffer.add(row)
        if window is not None:
            windows.append(window)
    live_normalized = np.stack(
        [normalize_window(window, prepared.mean, prepared.std) for window in windows]
    )
    offline = prepared.splits["train"].x
    assert offline.shape == (2, 200, 4)
    np.testing.assert_array_equal(offline, live_normalized)
