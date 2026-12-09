import csv
import json
from pathlib import Path

import pytest

from tools.split_dataset import (
    SplitError,
    build_manifest,
    discover_recordings,
    load_group_map,
    split_counts,
    validate_proportions,
    write_manifest,
)

DEFAULT_PROPORTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}
SPLITS = ("train", "validation", "test")


def write_raw(
    root: Path,
    labels: tuple[str, ...] = ("fall", "sitting", "walking"),
    recordings_per_label: int = 3,
) -> None:
    for label in labels:
        for index in range(recordings_per_label):
            path = root / label / f"{label}-{index}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("placeholder")


def write_group_map(path: Path, rows: list[tuple[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "group_id"))
        writer.writerows(rows)
    return path


def complete_group_map(
    recordings, overrides: dict[str, str]
) -> dict[str, str]:
    return {
        recording.path: overrides.get(recording.path, recording.path)
        for recording in recordings
    }


def test_assignment_is_deterministic_and_keeps_groups_whole(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    write_raw(raw_root)
    recordings = discover_recordings(raw_root)
    group_map = complete_group_map(
        recordings,
        {
            "fall/fall-0.csv": "session-a",
            "sitting/sitting-0.csv": "session-a",
            "walking/walking-0.csv": "session-b",
        },
    )

    first = build_manifest(
        recordings,
        group_map,
        DEFAULT_PROPORTIONS,
        3943,
        "split-v1",
        created_utc="2026-12-09T08:00:00Z",
    )
    second = build_manifest(
        recordings,
        group_map,
        DEFAULT_PROPORTIONS,
        3943,
        "split-v1",
        created_utc="2026-12-09T08:00:00Z",
    )

    assert first == second
    assigned = {recording["path"]: recording["split"] for recording in first["recordings"]}
    assert set(assigned) == {recording.path for recording in recordings}
    assert assigned["fall/fall-0.csv"] == assigned["sitting/sitting-0.csv"]
    assert assigned["fall/fall-0.csv"] != assigned["walking/walking-0.csv"]
    group_splits: dict[str, set[str]] = {}
    for recording in first["recordings"]:
        group_splits.setdefault(recording["group_id"], set()).add(recording["split"])
    assert all(len(splits) == 1 for splits in group_splits.values())
    for split in SPLITS:
        labels = {
            recording["label"]
            for recording in first["recordings"]
            if recording["split"] == split
        }
        assert labels == {"fall", "sitting", "walking"}


def test_group_map_keeps_a_multi_label_group_together(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    write_raw(raw_root)
    recordings = discover_recordings(raw_root)
    group_map = complete_group_map(
        recordings,
        {
            "fall/fall-0.csv": "participant-01/session-01",
            "sitting/sitting-0.csv": "participant-01/session-01",
            "walking/walking-0.csv": "participant-01/session-01",
        },
    )

    manifest = build_manifest(
        recordings, group_map, DEFAULT_PROPORTIONS, 7, "split-v1"
    )

    grouped = [
        recording
        for recording in manifest["recordings"]
        if recording["group_id"] == "participant-01/session-01"
    ]
    assert len(grouped) == 3
    assert len({recording["split"] for recording in grouped}) == 1
    for split in SPLITS:
        labels = {
            recording["label"]
            for recording in manifest["recordings"]
            if recording["split"] == split
        }
        assert labels == {"fall", "sitting", "walking"}


def test_counts_report_recordings_groups_and_labels(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    write_raw(raw_root)
    recordings = discover_recordings(raw_root)
    group_map = complete_group_map(
        recordings,
        {
            "fall/fall-0.csv": "session-a",
            "sitting/sitting-0.csv": "session-a",
        },
    )
    manifest = build_manifest(recordings, group_map, DEFAULT_PROPORTIONS, 3943, "split-v1")
    assignment = {recording["path"]: recording["split"] for recording in manifest["recordings"]}

    counts = split_counts(recordings, assignment, group_map)

    assert sum(entry["recordings"] for entry in counts.values()) == 9
    assert sum(entry["groups"] for entry in counts.values()) == 8
    assert all(sum(entry["labels"].values()) == entry["recordings"] for entry in counts.values())


def test_rejects_label_with_too_few_independent_groups(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    write_raw(raw_root, labels=("dummy-a", "dummy-b"), recordings_per_label=1)
    recordings = discover_recordings(raw_root)

    with pytest.raises(SplitError, match="each label needs at least 3"):
        build_manifest(recordings, {}, DEFAULT_PROPORTIONS, 3943, "split-v1")


def test_missing_raw_root_fails(tmp_path: Path) -> None:
    with pytest.raises(SplitError, match="raw dataset root not found"):
        discover_recordings(tmp_path / "missing")


def test_ignores_partial_hidden_and_unrelated_files(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    write_raw(raw_root, labels=("fall",), recordings_per_label=1)
    (raw_root / "fall" / "capture.csv.part").write_text("partial")
    (raw_root / "fall" / ".hidden.csv").write_text("hidden")
    (raw_root / "fall" / "notes.txt").write_text("notes")
    (raw_root / ".staging").mkdir()
    (raw_root / ".staging" / "other.csv").write_text("hidden")

    recordings = discover_recordings(raw_root)

    assert [recording.path for recording in recordings] == ["fall/fall-0.csv"]


def test_rejects_duplicate_recording_ids_across_labels(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    for label in ("fall", "sitting"):
        path = raw_root / label / "same.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder")

    with pytest.raises(SplitError, match="duplicate recording_id"):
        discover_recordings(raw_root)


@pytest.mark.parametrize(
    "rows, header, match",
    [
        ([], ("path", "group"), "expected header"),
        ([("fall/fall-0.csv", "")], None, "group_id must be non-empty"),
        (
            [("fall/fall-0.csv", "a"), ("fall/fall-0.csv", "b")],
            None,
            "duplicate path",
        ),
        ([("fall/missing.csv", "a")], None, "not a discovered recording"),
        ([("../escape.csv", "a")], None, "unsafe group-map path"),
        ([("fall/../fall-0.csv", "a")], None, "unsafe group-map path"),
    ],
)
def test_group_map_errors(
    tmp_path: Path, rows: list[tuple[str, str]], header, match: str
) -> None:
    raw_root = tmp_path / "raw"
    write_raw(raw_root, labels=("fall",), recordings_per_label=1)
    recordings = discover_recordings(raw_root)
    path = tmp_path / "groups.csv"
    if header is not None:
        path.write_text(",".join(header) + "\n")
    else:
        write_group_map(path, rows)

    with pytest.raises(SplitError, match=match):
        load_group_map(path, recordings)


def test_missing_group_map_file_fails(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    write_raw(raw_root, labels=("fall",), recordings_per_label=1)
    recordings = discover_recordings(raw_root)

    with pytest.raises(SplitError, match="group map not found"):
        load_group_map(tmp_path / "missing.csv", recordings)


def test_partial_group_map_is_rejected(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    write_raw(raw_root, labels=("fall",), recordings_per_label=2)
    recordings = discover_recordings(raw_root)
    path = write_group_map(
        tmp_path / "groups.csv", [("fall/fall-0.csv", "session-a")]
    )

    with pytest.raises(SplitError, match="must list every discovered recording"):
        load_group_map(path, recordings)
    with pytest.raises(SplitError, match="must list every discovered recording"):
        build_manifest(
            recordings,
            {"fall/fall-0.csv": "session-a"},
            DEFAULT_PROPORTIONS,
            3943,
            "split-v1",
        )


@pytest.mark.parametrize(
    "proportions, match",
    [
        ({"train": 0.7, "validation": 0.2, "test": 0.2}, "must sum to 1"),
        ({"train": 0.0, "validation": 0.5, "test": 0.5}, "positive"),
        ({"train": -0.1, "validation": 0.6, "test": 0.5}, "positive"),
        (
            {"train": float("nan"), "validation": 0.5, "test": 0.5},
            "positive and finite",
        ),
    ],
)
def test_proportions_validation(proportions: dict[str, float], match: str) -> None:
    with pytest.raises(SplitError, match=match):
        validate_proportions(proportions)


def test_write_manifest_refuses_overwrite_unless_forced(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    write_raw(raw_root)
    manifest = build_manifest(
        discover_recordings(raw_root), {}, DEFAULT_PROPORTIONS, 3943, "split-v1"
    )
    output = tmp_path / "splits" / "split-v1.json"

    write_manifest(manifest, output)
    original = output.read_text()
    with pytest.raises(SplitError, match="already exists"):
        write_manifest(manifest, output)
    assert output.read_text() == original

    manifest["seed"] = 1
    write_manifest(manifest, output, force=True)
    assert json.loads(output.read_text())["seed"] == 1
