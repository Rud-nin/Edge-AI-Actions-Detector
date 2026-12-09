from pathlib import Path

import pytest

import tools.log_udp as log_udp
from tools.log_udp import record, recording_paths


class FakeSocket:
    def __init__(self, payload: bytes = b"") -> None:
        self.payload = payload
        self.calls = 0

    def __enter__(self) -> "FakeSocket":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def setsockopt(self, *args: object) -> None:
        pass

    def bind(self, *args: object) -> None:
        pass

    def settimeout(self, *args: object) -> None:
        pass

    def recvfrom(self, size: int) -> tuple[bytes, tuple[str, int]]:
        self.calls += 1
        if self.calls == 1:
            return self.payload, ("127.0.0.1", 5005)
        raise KeyboardInterrupt


class TimeoutSocket(FakeSocket):
    def recvfrom(self, size: int) -> tuple[bytes, tuple[str, int]]:
        raise TimeoutError


def test_recording_paths_uses_label_directory(tmp_path: Path) -> None:
    label_dir, target = recording_paths(tmp_path, "fall", "trial-01")
    assert label_dir == tmp_path / "fall"
    assert target == tmp_path / "fall" / "trial-01.csv"


def test_default_output_root_matches_agents_dataset_layout() -> None:
    label_dir, target = recording_paths(log_udp.DEFAULT_OUTPUT_ROOT, "fall", "trial-01")
    assert label_dir == Path("artifacts/datasets/raw/fall")
    assert target == Path("artifacts/datasets/raw/fall/trial-01.csv")


@pytest.mark.parametrize(
    ("label", "session_id"),
    [("", "trial"), ("fall", ""), ("../fall", "trial"), ("fall", "../trial"), (".", "trial")],
)
def test_recording_paths_rejects_unsafe_names(
    tmp_path: Path, label: str, session_id: str
) -> None:
    with pytest.raises(ValueError):
        recording_paths(tmp_path, label, session_id)


def test_record_moves_staged_csv_after_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"1500000,7,1,2,3,4,5,6,7"
    monkeypatch.setattr(log_udp.socket, "socket", lambda *args: FakeSocket(payload))

    target, samples = record("127.0.0.1", 5005, tmp_path, "fall", "trial-01", 60.0)

    assert samples == 1
    assert target == tmp_path / "fall" / "trial-01.csv"
    assert target.read_text() == (
        "t_us,seq,ax,ay,az,gx,gy,gz,temp_raw\n"
        "1500000,7,1,2,3,4,5,6,7\n"
    )
    assert not list(tmp_path.glob("*.csv.part"))
    assert list((tmp_path / "fall").glob("*.csv")) == [target]


def test_record_discards_capture_with_no_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(log_udp.socket, "socket", lambda *args: TimeoutSocket())

    target, samples = record("127.0.0.1", 5005, tmp_path, "walk", "trial-02", 0.01)

    assert target is None
    assert samples == 0
    assert not (tmp_path / "walk").exists()
    assert not list(tmp_path.glob("*.csv.part"))


def test_record_refuses_to_overwrite_existing_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "fall" / "trial-01.csv"
    target.parent.mkdir(parents=True)
    target.write_text("keep me")
    monkeypatch.setattr(log_udp.socket, "socket", lambda *args: FakeSocket())

    with pytest.raises(FileExistsError):
        record("127.0.0.1", 5005, tmp_path, "fall", "trial-01", 60.0)

    assert target.read_text() == "keep me"
