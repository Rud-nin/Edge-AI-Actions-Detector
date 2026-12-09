import pytest

from tools.protocol import FIELDS, INT16_MAX, PacketError, RawSample, parse_packet


def test_parse_packet_returns_raw_fields_in_order() -> None:
    payload = b"1500000,7,1,2,3,4,5,6,7"
    assert parse_packet(payload) == RawSample(1_500_000, 7, 1, 2, 3, 4, 5, 6, 7)
    assert FIELDS == ("t_us", "seq", "ax", "ay", "az", "gx", "gy", "gz", "temp_raw")


@pytest.mark.parametrize(
    "payload",
    [
        b"1,2,3",
        b"a,b,c,d,e,f,g,h,i",
        b"",
        b"\xff,0,0,0,0,0,0,0,0",
        f"0,0,0,0,{INT16_MAX + 1},0,0,0,0".encode(),
        b"-1,0,0,0,16384,0,0,0,0",
        b"0,-1,0,0,16384,0,0,0,0",
        b"0,0,0,0,16384,0,0,0,32768",
    ],
)
def test_parse_packet_rejects_malformed_or_out_of_range(payload: bytes) -> None:
    with pytest.raises(PacketError):
        parse_packet(payload)
