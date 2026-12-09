"""Wire protocol for raw MPU6050 samples sent by the firmware.

One ASCII datagram per sample, timestamp first::

    t_us,seq,ax,ay,az,gx,gy,gz,temp_raw

``t_us`` is the signed 64-bit ``esp_timer_get_time()`` value in microseconds,
``seq`` is uint32, and the six sensor fields plus ``temp_raw`` are signed 16-bit
registers.
"""

from __future__ import annotations

from typing import NamedTuple

MAX_PACKET_BYTES = 160
INT16_MIN = -(2**15)
INT16_MAX = 2**15 - 1
UINT32_MAX = 2**32 - 1
INT64_MAX = 2**63 - 1


class PacketError(ValueError):
    """A datagram that does not satisfy the firmware protocol."""


class RawSample(NamedTuple):
    t_us: int
    seq: int
    ax: int
    ay: int
    az: int
    gx: int
    gy: int
    gz: int
    temp_raw: int


FIELDS = RawSample._fields


def parse_packet(payload: bytes) -> RawSample:
    """Return the raw fields of a datagram, in ``FIELDS`` order."""
    if not payload or len(payload) > MAX_PACKET_BYTES:
        raise PacketError(f"invalid packet size: {len(payload)}")
    try:
        text = payload.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise PacketError("packet is not ASCII") from exc
    fields = text.split(",")
    if len(fields) != len(FIELDS):
        raise PacketError(f"expected {len(FIELDS)} fields, got {len(fields)}")
    try:
        sample = RawSample(*map(int, fields))
    except ValueError as exc:
        raise PacketError("packet contains a non-integer field") from exc

    if not 0 <= sample.t_us <= INT64_MAX:
        raise PacketError(f"timestamp out of range: {sample.t_us}")
    if not 0 <= sample.seq <= UINT32_MAX:
        raise PacketError(f"sequence out of range: {sample.seq}")
    if any(value < INT16_MIN or value > INT16_MAX for value in sample[2:]):
        raise PacketError("sensor field outside signed 16-bit range")
    return sample
