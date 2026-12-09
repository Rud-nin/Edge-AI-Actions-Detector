"""Record labelled raw MPU6050 samples over UDP into dataset CSV files.

Firmware packet (ASCII, one datagram per sample), timestamp first::

    t_us,seq,ax,ay,az,gx,gy,gz,temp_raw

Samples are staged under the output root while recording. The CSV is moved to
``artifacts/datasets/raw/<label>/<recording-id>.csv`` (the default, per
AGENTS.md) only after the recording stops cleanly, either when the duration
expires or on Ctrl+C. Captures with no samples are discarded::

    python -m tools.log_udp fall
    python -m tools.log_udp fall --duration 30 --session-id trial02
    python -m tools.log_udp adl --output-root /data/imu
"""

from __future__ import annotations

import argparse
import socket
import sys
import tempfile
import time
from pathlib import Path

from tools.protocol import FIELDS, PacketError, parse_packet

DEFAULT_OUTPUT_ROOT = Path("artifacts/datasets/raw")  # AGENTS.md dataset layout.
DEFAULT_DURATION_S = 60.0
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5005


def recording_paths(output_root: Path, label: str, session_id: str) -> tuple[Path, Path]:
    """Return the label directory and final CSV path, rejecting unsafe names."""
    for kind, value in (("label", label), ("session ID", session_id)):
        if not value or value in {".", ".."} or "/" in value or "\\" in value or "\0" in value:
            raise ValueError(f"{kind} must be a plain name: {value!r}")
    label_dir = output_root / label
    return label_dir, label_dir / f"{session_id}.csv"


def record(
    host: str,
    port: int,
    output_root: Path,
    label: str,
    session_id: str,
    duration: float,
) -> tuple[Path | None, int]:
    """Capture for ``duration`` seconds; return the final path and sample count."""
    label_dir, target = recording_paths(output_root, label, session_id)
    if target.exists():
        raise FileExistsError(f"recording already exists: {target}")

    output_root.mkdir(parents=True, exist_ok=True)
    samples = 0
    malformed = 0
    deadline = time.monotonic() + duration

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.settimeout(0.2)
        print(f"recording {label!r} for {duration:g}s to {target}")
        with tempfile.NamedTemporaryFile(
            "w",
            dir=output_root,
            prefix=f".{label}-",
            suffix=".csv.part",
            delete=False,
            newline="",
        ) as stream:
            temp_path = Path(stream.name)
            try:
                print(",".join(FIELDS), file=stream)
                while time.monotonic() < deadline:
                    try:
                        payload, _ = sock.recvfrom(256)
                    except TimeoutError:
                        continue
                    try:
                        sample = parse_packet(payload)
                    except PacketError:
                        malformed += 1
                        continue
                    print(",".join(map(str, sample)), file=stream, flush=True)
                    samples += 1
            except KeyboardInterrupt:
                pass

    if malformed:
        print(f"skipped {malformed} malformed packets", file=sys.stderr)
    if samples == 0:
        temp_path.unlink(missing_ok=True)
        print("no samples received; recording discarded", file=sys.stderr)
        return None, 0

    # The file is closed before this move, so a crash cannot leave a partial
    # CSV in the label directory.
    label_dir.mkdir(parents=True, exist_ok=True)
    temp_path.replace(target)
    print(f"saved {samples} samples to {target}")
    return target, samples


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", help="action label; also the output subdirectory")
    parser.add_argument(
        "--duration",
        type=_positive_float,
        default=DEFAULT_DURATION_S,
        metavar="SECONDS",
        help="recording duration (default: 60)",
    )
    parser.add_argument(
        "--session-id",
        help="recording ID / CSV filename stem (default: local system time at recording start)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="root directory for label folders (default: artifacts/datasets/raw)",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="UDP bind address")
    parser.add_argument("--port", type=_port, default=DEFAULT_PORT, help="UDP listen port")
    args = parser.parse_args()

    session_id = args.session_id or time.strftime("%Y%m%d-%H%M%S")
    try:
        target, _ = record(
            args.host, args.port, args.output_root, args.label, session_id, args.duration
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    if target is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
