"""Build a deterministic, recording-group-isolated split manifest.

Discovery only identifies files and labels from::

    artifacts/datasets/raw/<label>/<recording-id>.csv

Signal contents are hashed, never parsed. Without a group map every recording
is its own group, which guarantees recording-level isolation only. A supplied
group map must list every discovered recording so no partial fallback is
mistaken for participant/session isolation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from tools.action_data import (
    CAPTURE_CONTRACT,
    DEFAULT_RAW_ROOT,
    PROPORTION_SUM_TOLERANCE,
    REPO_ROOT,
    SPLIT_NAMES,
    file_sha256,
)

DEFAULT_SPLIT_DIR = REPO_ROOT / "artifacts" / "datasets" / "splits"
DEFAULT_PROPORTIONS = {"train": 0.70, "validation": 0.15, "test": 0.15}
GROUP_MAP_FIELDS = ("path", "group_id")
ASSIGNMENT_ATTEMPTS = 200
_SPLIT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


class SplitError(ValueError):
    """A split cannot be generated from the requested inputs."""


@dataclass(frozen=True)
class DiscoveredRecording:
    path: str  # relative to the raw root, POSIX separators
    label: str
    recording_id: str
    sha256: str


def validate_split_id(split_id: str) -> str:
    if not _SPLIT_ID_RE.fullmatch(split_id):
        raise SplitError(
            "split ID must be a plain name using letters, digits, dots, dashes, "
            f"or underscores: {split_id!r}"
        )
    return split_id


def validate_proportions(value: dict[str, float]) -> dict[str, float]:
    if set(value) != set(SPLIT_NAMES):
        raise SplitError("proportions must contain exactly train, validation, test")
    proportions: dict[str, float] = {}
    for split in SPLIT_NAMES:
        number = value[split]
        if not isinstance(number, (int, float)) or isinstance(number, bool):
            raise SplitError(f"{split} proportion must be a number")
        number = float(number)
        if not math.isfinite(number) or number <= 0.0:
            raise SplitError(f"{split} proportion must be positive and finite")
        proportions[split] = number
    total = sum(proportions.values())
    if abs(total - 1.0) > PROPORTION_SUM_TOLERANCE:
        raise SplitError(f"proportions must sum to 1, got {total:.6f}")
    return proportions


def discover_recordings(raw_root: Path) -> list[DiscoveredRecording]:
    """Return completed label/recording CSVs, sorted by relative path."""
    if not raw_root.is_dir():
        raise SplitError(f"raw dataset root not found: {raw_root}")

    recordings: list[DiscoveredRecording] = []
    seen_ids: set[str] = set()
    for label_dir in sorted(raw_root.iterdir()):
        if not label_dir.is_dir() or label_dir.name.startswith("."):
            continue
        for file in sorted(label_dir.iterdir()):
            if not file.is_file() or file.suffix != ".csv" or file.name.startswith("."):
                continue
            if "\\" in label_dir.name or "\\" in file.name:
                raise SplitError(f"recording path contains a backslash: {file}")
            recording_id = file.stem
            if recording_id in seen_ids:
                raise SplitError(
                    f"duplicate recording_id {recording_id!r}; CSV stems must be unique"
                )
            seen_ids.add(recording_id)
            recordings.append(
                DiscoveredRecording(
                    path=f"{label_dir.name}/{file.name}",
                    label=label_dir.name,
                    recording_id=recording_id,
                    sha256=file_sha256(file),
                )
            )

    if not recordings:
        raise SplitError(f"no completed .csv recordings found under {raw_root}")
    return recordings


def _normalise_group_map_path(value: str) -> str:
    if not value or "\\" in value or "\0" in value:
        raise SplitError(f"unsafe group-map path: {value!r}")
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or len(relative.parts) != 2
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise SplitError(f"unsafe group-map path: {value!r}")
    return relative.as_posix()


def load_group_map(path: Path, recordings: list[DiscoveredRecording]) -> dict[str, str]:
    """Read ``path,group_id`` rows; the map must cover every discovered recording."""
    if not path.is_file():
        raise SplitError(f"group map not found: {path}")
    known_paths = {recording.path for recording in recordings}
    mapping: dict[str, str] = {}
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, None)
            if tuple(header or ()) != GROUP_MAP_FIELDS:
                raise SplitError(
                    f"{path}: expected header {','.join(GROUP_MAP_FIELDS)}, got {header!r}"
                )
            for line, row in enumerate(reader, start=2):
                if len(row) != len(GROUP_MAP_FIELDS):
                    raise SplitError(
                        f"{path}:{line}: expected {len(GROUP_MAP_FIELDS)} fields, got {len(row)}"
                    )
                group_path = _normalise_group_map_path(row[0].strip())
                group_id = row[1].strip()
                if not group_id or "\0" in group_id:
                    raise SplitError(f"{path}:{line}: group_id must be non-empty")
                if group_path in mapping:
                    raise SplitError(f"{path}:{line}: duplicate path {group_path!r}")
                if group_path not in known_paths:
                    raise SplitError(
                        f"{path}:{line}: path is not a discovered recording: {group_path!r}"
                    )
                mapping[group_path] = group_id
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise SplitError(f"cannot read group map {path}: {exc}") from exc

    missing = sorted(known_paths - set(mapping))
    if missing:
        raise SplitError(
            f"{path}: group map must list every discovered recording; missing "
            + ", ".join(repr(group_path) for group_path in missing)
            + ". Use a group map that covers all recordings or omit --group-map."
        )
    return mapping


def assign_splits(
    recordings: list[DiscoveredRecording],
    group_map: dict[str, str],
    proportions: dict[str, float],
    seed: int,
) -> dict[str, str]:
    """Assign whole recording groups to splits; return recording path -> split."""
    known_paths = {recording.path for recording in recordings}
    unknown = sorted(set(group_map) - known_paths)
    if unknown:
        raise SplitError(
            "group map contains paths that are not discovered recordings: "
            + ", ".join(repr(group_path) for group_path in unknown)
        )
    missing = sorted(known_paths - set(group_map))
    if group_map and missing:
        raise SplitError(
            "group map must list every discovered recording; missing "
            + ", ".join(repr(group_path) for group_path in missing)
        )

    group_recordings: dict[str, list[DiscoveredRecording]] = {}
    for recording in recordings:
        group_id = group_map.get(recording.path, recording.path)
        if not group_id.strip() or "\0" in group_id:
            raise SplitError(f"group_id must be non-empty: {group_id!r}")
        group_recordings.setdefault(group_id, []).append(recording)

    group_labels = {
        group_id: {recording.label for recording in members}
        for group_id, members in group_recordings.items()
    }
    groups_by_label: dict[str, list[str]] = {}
    for group_id, labels in group_labels.items():
        for label in labels:
            groups_by_label.setdefault(label, []).append(group_id)
    too_few = {
        label: sorted(groups)
        for label, groups in sorted(groups_by_label.items())
        if len(groups) < len(SPLIT_NAMES)
    }
    if too_few:
        details = "; ".join(
            f"{label!r} appears in {len(groups)} group(s) "
            f"({', '.join(repr(group) for group in groups)})"
            for label, groups in too_few.items()
        )
        raise SplitError(
            "cannot preserve every label in train, validation, and test: "
            f"{details}; each label needs at least {len(SPLIT_NAMES)} independent "
            "recording groups. Add more independent recordings (or group-map "
            "assignments); window-level fallback is not allowed."
        )

    total = len(recordings)
    targets = {split: proportions[split] * total for split in SPLIT_NAMES}
    best_missing: list[tuple[str, str]] = []

    # shortcut: bounded greedy restarts may miss a feasible assignment for
    # contrived overlapping multi-label groups; upgrade to an exact solver if
    # real participant/session maps start failing.
    for attempt in range(ASSIGNMENT_ATTEMPTS):
        rng = random.Random(seed + attempt)
        order = list(group_recordings)
        rng.shuffle(order)
        if attempt % 2 == 0:
            # Large groups first keeps the recording-count proportions closer.
            order.sort(key=lambda group_id: len(group_recordings[group_id]), reverse=True)

        assigned: dict[str, str] = {}
        counts = {split: 0 for split in SPLIT_NAMES}
        covered = {split: set() for split in SPLIT_NAMES}

        for group_id in order:
            labels = group_labels[group_id]
            needs = {
                split: len(labels - covered[split]) for split in SPLIT_NAMES
            }
            highest_need = max(needs.values())
            candidates = (
                [split for split in SPLIT_NAMES if needs[split] == highest_need]
                if highest_need > 0
                else list(SPLIT_NAMES)
            )
            split = max(candidates, key=lambda name: targets[name] - counts[name])
            assigned[group_id] = split
            counts[split] += len(group_recordings[group_id])
            covered[split] |= labels

        missing = [
            (label, split)
            for split in SPLIT_NAMES
            for label in sorted({recording.label for recording in recordings})
            if label not in covered[split]
        ]
        if not missing:
            return {
                recording.path: assigned[group_map.get(recording.path, recording.path)]
                for recording in recordings
            }
        best_missing = missing

    details = ", ".join(f"{label!r} missing from {split}" for label, split in best_missing)
    raise SplitError(
        "could not assign whole recording groups so every label appears in train, "
        f"validation, and test; no valid assignment found for: {details}. "
        "Add more independent recordings or group-map entries."
    )


def split_counts(
    recordings: list[DiscoveredRecording],
    assignment: dict[str, str],
    group_map: dict[str, str],
) -> dict[str, dict[str, Any]]:
    counts: dict[str, dict[str, Any]] = {}
    for split in SPLIT_NAMES:
        members = [recording for recording in recordings if assignment[recording.path] == split]
        counts[split] = {
            "recordings": len(members),
            "groups": len({group_map.get(recording.path, recording.path) for recording in members}),
            "labels": dict(sorted(Counter(recording.label for recording in members).items())),
        }
    return counts


def build_manifest(
    recordings: list[DiscoveredRecording],
    group_map: dict[str, str],
    proportions: dict[str, float],
    seed: int,
    split_id: str,
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Build the manifest object; assignment is deterministic for a fixed seed."""
    validate_split_id(split_id)
    proportions = validate_proportions(proportions)
    assignment = assign_splits(recordings, group_map, proportions, seed)
    created = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema_version": 1,
        "split_id": split_id,
        "created_utc": created,
        "seed": seed,
        "requested_proportions": {
            "train": proportions["train"],
            "validation": proportions["validation"],
            "test": proportions["test"],
        },
        "capture_contract": dict(CAPTURE_CONTRACT),
        "recordings": [
            {
                "recording_id": recording.recording_id,
                "path": recording.path,
                "sha256": recording.sha256,
                "label": recording.label,
                "group_id": group_map.get(recording.path, recording.path),
                "split": assignment[recording.path],
            }
            for recording in sorted(recordings, key=lambda recording: recording.path)
        ],
    }


def write_manifest(manifest: dict[str, Any], path: Path, force: bool = False) -> None:
    if path.exists() and not force:
        raise SplitError(f"split manifest already exists: {path} (pass --force to overwrite)")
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
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    os.replace(temp_path, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--split-id", required=True, help="stable manifest name")
    parser.add_argument(
        "--seed", type=int, default=3943, help="seeded group assignment (default: 3943)"
    )
    parser.add_argument(
        "--group-map",
        type=Path,
        help=(
            "optional UTF-8 CSV with exactly path,group_id; paths are relative "
            "to the raw root and the map must list every discovered recording"
        ),
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW_ROOT,
        help=f"raw dataset root (default: {DEFAULT_RAW_ROOT})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SPLIT_DIR,
        help=f"split manifest directory (default: {DEFAULT_SPLIT_DIR})",
    )
    parser.add_argument(
        "--train-proportion", type=float, default=DEFAULT_PROPORTIONS["train"]
    )
    parser.add_argument(
        "--validation-proportion", type=float, default=DEFAULT_PROPORTIONS["validation"]
    )
    parser.add_argument(
        "--test-proportion", type=float, default=DEFAULT_PROPORTIONS["test"]
    )
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing split manifest"
    )
    args = parser.parse_args()

    try:
        proportions = validate_proportions(
            {
                "train": args.train_proportion,
                "validation": args.validation_proportion,
                "test": args.test_proportion,
            }
        )
        raw_root = args.raw_root.expanduser()
        recordings = discover_recordings(raw_root)
        group_map = (
            load_group_map(args.group_map.expanduser(), recordings)
            if args.group_map is not None
            else {}
        )
        group_counts = Counter(
            group_map.get(recording.path, recording.path) for recording in recordings
        )
        if max(group_counts.values()) == 1:
            print(
                "warning: every recording is its own group. This guarantees "
                "recording-level isolation only, not participant/session-level "
                "evaluation.",
                flush=True,
            )
        manifest = build_manifest(
            recordings, group_map, proportions, args.seed, args.split_id
        )
        output_path = args.output_dir.expanduser() / f"{args.split_id}.json"
        write_manifest(manifest, output_path, force=args.force)
    except (SplitError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    counts = split_counts(
        recordings,
        {recording["path"]: recording["split"] for recording in manifest["recordings"]},
        group_map,
    )
    print(
        f"discovered {len(recordings)} recordings, "
        f"{len({r.label for r in recordings})} labels, "
        f"{len({group_map.get(r.path, r.path) for r in recordings})} groups"
    )
    for split in SPLIT_NAMES:
        entry = counts[split]
        print(
            f"{split}: {entry['recordings']} recordings, {entry['groups']} groups, "
            f"labels {entry['labels']}"
        )
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
