import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tools.action_data import (
    CAPTURE_CONTRACT,
    CSV_FIELDS,
    FEATURE_ORDER,
    WINDOW_SAMPLES,
    DataError,
    ManifestError,
    RecordingError,
    load_manifest,
    prepare_data,
    read_recording_csv,
)
from tools.model import NUM_FEATURES, WINDOW_SAMPLES as MODEL_WINDOW_SAMPLES
from tools.protocol import INT16_MAX, INT16_MIN, INT64_MAX, UINT32_MAX


def recording_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_recording(
    path: Path,
    count: int = 200,
    start_us: int = 1_000_000,
    deltas: list[int] | None = None,
    seq_start: int = 0,
    gaps: dict[int, int] | None = None,
    ax: int = 1,
    ay: int = 2,
    az: int = 10,
    header: tuple[str, ...] = CSV_FIELDS,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(header)]
    timestamp = start_us
    sequence = seq_start
    gaps = gaps or {}
    for index in range(count):
        if index:
            if index in gaps:
                missing = gaps[index]
                timestamp += (missing + 1) * 20_000
                sequence += missing + 1
            else:
                step = deltas[(index - 1) % len(deltas)] if deltas else 20_000
                timestamp += step
                sequence += 1
        lines.append(f"{timestamp},{sequence},{ax},{ay},{az},0,0,0,0")
    path.write_text("\n".join(lines) + "\n")
    return path


def entry(raw_root: Path, relative: str, label: str, split: str, group_id: str | None = None) -> dict:
    path = raw_root / relative
    return {
        "recording_id": Path(relative).stem,
        "path": relative,
        "sha256": recording_sha(path),
        "label": label,
        "group_id": group_id or relative,
        "split": split,
    }


def manifest_payload(recordings: list[dict]) -> dict:
    return {
        "schema_version": 1,
        "split_id": "split-test",
        "created_utc": "2026-12-09T08:00:00Z",
        "seed": 3943,
        "requested_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "capture_contract": dict(CAPTURE_CONTRACT),
        "recordings": recordings,
    }


def write_manifest(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


def write_three_class_dataset(tmp_path: Path) -> tuple[Path, Path, dict]:
    raw_root = tmp_path / "raw"
    recordings = []
    for label_index, label in enumerate(("fall", "sitting", "walking")):
        for split in ("train", "validation", "test"):
            relative = f"{label}/{label}-{split}.csv"
            write_recording(
                raw_root / relative,
                ax=label_index * 10 + 1,
                ay=label_index * 10 + 2,
                az=label_index * 10 + 10,
            )
            recordings.append(entry(raw_root, relative, label, split))
    payload = manifest_payload(recordings)
    manifest_path = write_manifest(tmp_path / "split.json", payload)
    return raw_root, manifest_path, payload


def test_preprocessing_constants_match_model_contract() -> None:
    assert WINDOW_SAMPLES == MODEL_WINDOW_SAMPLES == 200
    assert len(FEATURE_ORDER) == NUM_FEATURES == 4


def test_read_recording_computes_rms_in_feature_order(tmp_path: Path) -> None:
    path = write_recording(tmp_path / "fall" / "one.csv", count=200, ax=3, ay=4, az=12)

    data = read_recording_csv(path)

    assert data.stats.sample_count == 200
    assert data.stats.window_count == 1
    assert data.stats.median_delta_us == 20_000
    assert data.features.shape == (200, 4)
    np.testing.assert_allclose(data.features[0], [3.0, 4.0, 12.0, 13.0])


@pytest.mark.parametrize("count, windows", [(200, 1), (299, 1), (300, 2), (450, 3)])
def test_window_count_uses_200_samples_and_100_stride(
    tmp_path: Path, count: int, windows: int
) -> None:
    path = write_recording(tmp_path / "fall" / "one.csv", count=count)
    assert read_recording_csv(path).stats.window_count == windows


def test_windows_never_cross_file_boundaries(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    write_recording(raw_root / "fall" / "train-a.csv", count=450, ax=1, ay=1, az=10)
    write_recording(raw_root / "fall" / "train-b.csv", count=250, ax=2, ay=2, az=20)
    write_recording(raw_root / "fall" / "val.csv", count=200, ax=3, ay=3, az=30)
    write_recording(raw_root / "fall" / "test.csv", count=200, ax=4, ay=4, az=40)
    recordings = [
        entry(raw_root, "fall/train-a.csv", "fall", "train"),
        entry(raw_root, "fall/train-b.csv", "fall", "train"),
        entry(raw_root, "fall/val.csv", "fall", "validation"),
        entry(raw_root, "fall/test.csv", "fall", "test"),
    ]
    manifest = load_manifest(
        write_manifest(tmp_path / "split.json", manifest_payload(recordings)),
        raw_root=raw_root,
    )

    prepared = prepare_data(manifest)

    train = prepared.splits["train"]
    assert train.x.shape == (4, 200, 4)
    assert train.y.tolist() == [0, 0, 0, 0]
    for window in train.x:
        assert np.allclose(window[:, 0], window[0, 0])
    # 450 samples produce three windows, 250 produce one; no concatenation.
    assert prepared.diagnostics[0].window_count == 3
    assert prepared.diagnostics[1].window_count == 1


def test_normalization_uses_training_recordings_only(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    train_a = write_recording(raw_root / "fall" / "train-a.csv", count=300, ax=1, ay=2, az=10)
    train_b = write_recording(raw_root / "fall" / "train-b.csv", count=200, ax=3, ay=4, az=20)
    write_recording(raw_root / "fall" / "val.csv", count=200, ax=10_000, ay=-9_000, az=5_000)
    write_recording(raw_root / "fall" / "test.csv", count=200, ax=-20_000, ay=7_000, az=-4_000)
    recordings = [
        entry(raw_root, "fall/train-a.csv", "fall", "train"),
        entry(raw_root, "fall/train-b.csv", "fall", "train"),
        entry(raw_root, "fall/val.csv", "fall", "validation"),
        entry(raw_root, "fall/test.csv", "fall", "test"),
    ]
    manifest_path = write_manifest(tmp_path / "split.json", manifest_payload(recordings))
    prepared = prepare_data(load_manifest(manifest_path, raw_root=raw_root))

    expected = np.concatenate(
        [read_recording_csv(train_a).features, read_recording_csv(train_b).features], axis=0
    )
    np.testing.assert_allclose(prepared.mean, expected.mean(axis=0))
    np.testing.assert_allclose(prepared.std, expected.std(axis=0))
    assert prepared.class_map == ("fall",)

    # Changing held-out values must not move train-only normalization.
    write_recording(raw_root / "fall" / "val.csv", count=200, ax=1, ay=2, az=10)
    write_recording(raw_root / "fall" / "test.csv", count=200, ax=3, ay=4, az=20)
    for recording in recordings:
        if recording["split"] in {"validation", "test"}:
            recording["sha256"] = recording_sha(raw_root / recording["path"])
    write_manifest(manifest_path, manifest_payload(recordings))
    changed = prepare_data(load_manifest(manifest_path, raw_root=raw_root))
    np.testing.assert_allclose(changed.mean, prepared.mean)
    np.testing.assert_allclose(changed.std, prepared.std)


def test_zero_variance_training_feature_is_rejected(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    for split in ("train", "validation", "test"):
        write_recording(raw_root / "fall" / f"{split}.csv", ax=1, ay=2, az=10)
    recordings = [
        entry(raw_root, f"fall/{split}.csv", "fall", split)
        for split in ("train", "validation", "test")
    ]
    manifest = load_manifest(
        write_manifest(tmp_path / "split.json", manifest_payload(recordings)),
        raw_root=raw_root,
    )

    with pytest.raises(DataError, match="zero standard deviation"):
        prepare_data(manifest)


def test_accepts_small_timestamp_jitter(tmp_path: Path) -> None:
    path = write_recording(
        tmp_path / "fall" / "one.csv", count=200, deltas=[19_000, 20_000, 21_000]
    )
    data = read_recording_csv(path)
    assert data.stats.median_delta_us == 20_000


@pytest.mark.parametrize(
    "deltas, match",
    [
        ([10_000], "median sample spacing"),
        ([20_000] * 10 + [60_000] + [20_000] * 20, "without missing sequence samples"),
    ],
)
def test_rejects_rate_mismatch_and_timestamp_gaps_without_sequence_loss(
    tmp_path: Path, deltas: list[int], match: str
) -> None:
    path = write_recording(tmp_path / "fall" / "one.csv", count=200, deltas=deltas)
    with pytest.raises(RecordingError, match=match):
        read_recording_csv(path)


def test_accepts_gap_up_to_ten_missing_samples(tmp_path: Path) -> None:
    path = write_recording(
        tmp_path / "fall" / "one.csv", count=450, gaps={200: 10}
    )
    data = read_recording_csv(path)
    assert data.stats.packet_gaps == 1
    assert data.gap_starts == (200,)
    # Segments are 200 and 250 samples; a window never spans the gap.
    assert data.stats.window_count == 2


def test_rejects_gap_over_ten_missing_samples(tmp_path: Path) -> None:
    path = write_recording(
        tmp_path / "fall" / "one.csv", count=450, gaps={200: 11}
    )
    with pytest.raises(RecordingError, match="exceeds limit 10"):
        read_recording_csv(path)


def test_rejects_timestamp_gap_inconsistent_with_sequence_gap(tmp_path: Path) -> None:
    path = write_recording(tmp_path / "fall" / "one.csv", count=200)
    lines = path.read_text().splitlines()
    # seq jumps by 2 (one missing sample) but timestamps still advance 20 ms.
    for line_index in range(100, len(lines)):
        fields = lines[line_index].split(",")
        fields[1] = str(int(fields[1]) + 1)
        lines[line_index] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(RecordingError, match="does not match seq gap"):
        read_recording_csv(path)


def test_rejects_wrong_header(tmp_path: Path) -> None:
    path = write_recording(tmp_path / "fall" / "one.csv")
    lines = path.read_text().splitlines()
    lines[0] = "t_us,seq,ax,ay,az,gx,gy,gz"
    path.write_text("\n".join(lines) + "\n")

    with pytest.raises(RecordingError, match="expected header"):
        read_recording_csv(path)


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"start_us": -1}, "t_us"),
        ({"start_us": INT64_MAX}, "t_us"),
        ({"seq_start": -1}, "seq"),
        ({"seq_start": UINT32_MAX}, "seq"),
        ({"ax": INT16_MAX + 1}, "ax"),
        ({"ay": INT16_MIN - 1}, "ay"),
        ({"az": INT16_MAX + 1}, "az"),
    ],
)
def test_rejects_values_outside_wire_ranges(
    tmp_path: Path, kwargs: dict[str, int], field: str
) -> None:
    path = write_recording(tmp_path / "fall" / "one.csv", **kwargs)
    with pytest.raises(RecordingError, match=rf"{field} outside wire range"):
        read_recording_csv(path)


def test_rejects_non_integer_field(tmp_path: Path) -> None:
    path = write_recording(tmp_path / "fall" / "one.csv")
    lines = path.read_text().splitlines()
    lines[5] = lines[5].replace(",1,2,10,", ",1,two,10,")
    path.write_text("\n".join(lines) + "\n")

    with pytest.raises(RecordingError, match="not an integer"):
        read_recording_csv(path)


def test_rejects_non_increasing_timestamp(tmp_path: Path) -> None:
    deltas = [20_000] * 199
    deltas[10] = 0
    path = write_recording(tmp_path / "fall" / "one.csv", deltas=deltas)

    with pytest.raises(RecordingError, match="strictly increasing"):
        read_recording_csv(path)


def test_rejects_non_increasing_sequence(tmp_path: Path) -> None:
    path = write_recording(tmp_path / "fall" / "one.csv", count=200)
    lines = path.read_text().splitlines()
    fields = lines[100].split(",")
    fields[1] = lines[99].split(",")[1]
    lines[100] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(RecordingError, match="seq is not strictly increasing"):
        read_recording_csv(path)


def test_rejects_recording_shorter_than_one_window(tmp_path: Path) -> None:
    path = write_recording(tmp_path / "fall" / "one.csv", count=199)
    with pytest.raises(RecordingError, match="cannot form"):
        read_recording_csv(path)


def test_load_manifest_ignores_recordings_added_later(tmp_path: Path) -> None:
    raw_root, manifest_path, _ = write_three_class_dataset(tmp_path)
    write_recording(raw_root / "walking" / "new.csv", ax=99)

    manifest = load_manifest(manifest_path, raw_root=raw_root)

    assert "walking/new.csv" not in {recording.path for recording in manifest.recordings}
    assert manifest.class_map == ("fall", "sitting", "walking")


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda data: data.update(schema_version=2), "unsupported schema_version"),
        (
            lambda data: data["requested_proportions"].update(train=0.8),
            "must sum to 1",
        ),
        (lambda data: data.update(recordings=[]), "recordings must be non-empty"),
        (
            lambda data: data["capture_contract"].update(sample_rate_hz=100),
            "capture_contract.sample_rate_hz",
        ),
        (
            lambda data: data["recordings"][1].update(recording_id=data["recordings"][0]["recording_id"]),
            "duplicate recording_id",
        ),
        (
            lambda data: data["recordings"][1].update(path=data["recordings"][0]["path"]),
            "duplicate recording path",
        ),
        (
            lambda data: data["recordings"][0].update(path="../escape.csv"),
            "must be <label>/<recording>.csv",
        ),
        (
            lambda data: data["recordings"][0].update(label="other"),
            "must equal the parent directory",
        ),
        (
            lambda data: data["recordings"][0].update(sha256="A" * 64),
            "64 lowercase hexadecimal",
        ),
        (
            lambda data: data["recordings"][0].update(sha256="0" * 64),
            "sha256 mismatch",
        ),
        (
            lambda data: data["recordings"][1].update(group_id=data["recordings"][0]["group_id"]),
            "crosses splits",
        ),
        (
            lambda data: data["recordings"][0].update(group_id=" "),
            "group_id must be non-empty",
        ),
    ],
)
def test_manifest_validation_errors(tmp_path: Path, mutate, match: str) -> None:
    raw_root, manifest_path, payload = write_three_class_dataset(tmp_path)
    mutate(payload)
    write_manifest(manifest_path, payload)

    with pytest.raises(ManifestError, match=match):
        load_manifest(manifest_path, raw_root=raw_root)


def test_manifest_rejects_missing_recording_file(tmp_path: Path) -> None:
    raw_root, manifest_path, _ = write_three_class_dataset(tmp_path)
    (raw_root / "fall" / "fall-test.csv").unlink()

    with pytest.raises(ManifestError, match="recording file not found"):
        load_manifest(manifest_path, raw_root=raw_root)


def test_manifest_rejects_missing_class_in_split(tmp_path: Path) -> None:
    raw_root, manifest_path, payload = write_three_class_dataset(tmp_path)
    payload["recordings"] = [
        recording
        for recording in payload["recordings"]
        if not (recording["label"] == "fall" and recording["split"] == "test")
    ]
    write_manifest(manifest_path, payload)

    with pytest.raises(ManifestError, match="missing labels"):
        load_manifest(manifest_path, raw_root=raw_root)
