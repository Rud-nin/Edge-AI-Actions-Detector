import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import tools.predict_udp as predict_udp
from tools.model import FallCNNLSTM
from tools.predict_udp import (
    CheckpointError,
    LivePredictor,
    load_checkpoint,
    main,
    serve_forever,
)
from tools.protocol import RawSample


def checkpoint_payload(num_classes: int = 3) -> dict:
    model = FallCNNLSTM(num_classes=num_classes)
    return {
        "run_id": "run-test",
        "split_id": "split-test",
        "class_map": [f"class-{index}" for index in range(num_classes)],
        "feature_order": ["ax", "ay", "az", "rms"],
        "sample_rate_hz": 50,
        "window_samples": 200,
        "window_stride": 100,
        "normalization": {"mean": [0.0, 0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0, 1.0]},
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "model_state": model.state_dict(),
    }


def save_checkpoint(path: Path, payload: dict) -> Path:
    torch.save(payload, path)
    return path


def sample(index: int, *, sequence: int | None = None, timestamp: int | None = None) -> RawSample:
    return RawSample(
        timestamp if timestamp is not None else 1_000_000 + index * 20_000,
        sequence if sequence is not None else index,
        index % 5,
        index % 7,
        100 + index % 11,
        0,
        0,
        0,
        0,
    )


def test_load_checkpoint_validates_and_loads_model(tmp_path: Path) -> None:
    path = save_checkpoint(tmp_path / "run.pt", checkpoint_payload())

    loaded = load_checkpoint(path)

    assert loaded.class_map == ("class-0", "class-1", "class-2")
    assert loaded.feature_order == ("ax", "ay", "az", "rms")
    assert loaded.sample_rate_hz == 50
    assert loaded.window_samples == 200
    assert loaded.window_stride == 100
    np.testing.assert_array_equal(loaded.mean, np.zeros(4))
    np.testing.assert_array_equal(loaded.std, np.ones(4))
    with torch.no_grad():
        logits = loaded.model(torch.zeros(1, 200, 4))
    assert logits.shape == (1, 3)


def test_load_checkpoint_accepts_feature_order_permutation(tmp_path: Path) -> None:
    payload = checkpoint_payload()
    payload["feature_order"] = ["rms", "ax", "ay", "az"]
    payload["normalization"] = {
        "mean": [10.0, 1.0, 2.0, 3.0],
        "std": [2.0, 1.0, 1.0, 1.0],
    }
    loaded = load_checkpoint(save_checkpoint(tmp_path / "run.pt", payload))
    assert loaded.feature_order == ("rms", "ax", "ay", "az")


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda payload: payload.update(class_map=[]), "class_map"),
        (lambda payload: payload.update(class_map=["a", "a"]), "duplicates"),
        (lambda payload: payload.update(feature_order=["ax", "ay", "az"]), "feature_order"),
        (
            lambda payload: payload.update(feature_order=["ax", "ay", "az", "ax"]),
            "feature_order",
        ),
        (lambda payload: payload.update(sample_rate_hz=25), "sample_rate_hz"),
        (lambda payload: payload.update(window_samples=100), "window_samples"),
        (lambda payload: payload.update(window_stride=50), "window_stride"),
        (
            lambda payload: payload["normalization"].update(mean=[0.0, 0.0, 0.0]),
            "normalization.mean",
        ),
        (
            lambda payload: payload["normalization"].update(std=[1.0, 0.0, 1.0, 1.0]),
            "positive",
        ),
        (
            lambda payload: payload["normalization"].update(
                std=[1.0, float("nan"), 1.0, 1.0]
            ),
            "finite",
        ),
        (lambda payload: payload.update(parameter_count=1), "parameter_count"),
        (
            lambda payload: payload.update(
                model_state=FallCNNLSTM(num_classes=2).state_dict()
            ),
            "model_state",
        ),
        (lambda payload: payload.pop("model_state"), "model_state"),
    ],
)
def test_load_checkpoint_rejects_bad_metadata(tmp_path: Path, mutate, match: str) -> None:
    payload = checkpoint_payload()
    mutate(payload)
    path = save_checkpoint(tmp_path / "bad.pt", payload)
    with pytest.raises(CheckpointError, match=match):
        load_checkpoint(path)


def test_load_checkpoint_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="checkpoint not found"):
        load_checkpoint(tmp_path / "missing.pt")


def test_live_predictor_emits_after_200_then_every_100_samples(tmp_path: Path) -> None:
    loaded = load_checkpoint(save_checkpoint(tmp_path / "run.pt", checkpoint_payload()))
    predictor = LivePredictor(loaded)
    outputs = [predictor.process_sample(sample(index)) for index in range(300)]

    assert all(output is None for output in outputs[:199])
    assert outputs[199] in loaded.class_map
    assert all(output is None for output in outputs[200:299])
    assert outputs[299] in loaded.class_map


def test_live_predictor_resets_buffer_after_packet_loss(tmp_path: Path) -> None:
    loaded = load_checkpoint(save_checkpoint(tmp_path / "run.pt", checkpoint_payload()))
    predictor = LivePredictor(loaded)
    for index in range(150):
        assert predictor.process_sample(sample(index)) is None

    # Sequence jump (one missing packet) with a matching timestamp gap.
    gap_sample = RawSample(
        1_000_000 + 151 * 20_000,
        151,
        1,
        2,
        100,
        0,
        0,
        0,
        0,
    )
    assert predictor.process_sample(gap_sample) is None
    assert predictor.resets == 1
    assert predictor.buffer.count == 1

    # The old 150 samples were discarded; 50 new samples cannot emit a window.
    for index in range(152, 201):
        assert predictor.process_sample(sample(index)) is None
    for index in range(201, 350):
        assert predictor.process_sample(sample(index)) is None
    assert predictor.process_sample(sample(350)) in loaded.class_map


def test_live_predictor_resets_on_invalid_cadence(tmp_path: Path) -> None:
    loaded = load_checkpoint(save_checkpoint(tmp_path / "run.pt", checkpoint_payload()))
    predictor = LivePredictor(loaded)
    for index in range(150):
        assert predictor.process_sample(sample(index)) is None

    invalid = RawSample(1_000_000 + 150 * 20_000 + 100_000, 150, 1, 2, 100, 0, 0, 0, 0)
    assert predictor.process_sample(invalid) is None
    assert predictor.resets == 1
    assert predictor.buffer.count == 1


class FakeSocket:
    def __init__(self, payloads: list[bytes]) -> None:
        self.payloads = list(payloads)
        self.bound: tuple[str, int] | None = None

    def __enter__(self) -> "FakeSocket":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def setsockopt(self, *args: object) -> None:
        pass

    def bind(self, address: tuple[str, int]) -> None:
        self.bound = address

    def recvfrom(self, size: int) -> tuple[bytes, tuple[str, int]]:
        if self.payloads:
            return self.payloads.pop(0), ("127.0.0.1", 5005)
        raise KeyboardInterrupt


def test_serve_forever_skips_malformed_packets_and_returns_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded = load_checkpoint(save_checkpoint(tmp_path / "run.pt", checkpoint_payload()))
    predictor = LivePredictor(loaded)
    valid = b"1000000,0,1,2,3,0,0,0,0"
    fake_socket = FakeSocket([b"garbage", valid, b"1,2,3"])
    monkeypatch.setattr(predict_udp.socket, "socket", lambda *args: fake_socket)

    skipped = serve_forever("0.0.0.0", 5005, predictor)

    assert skipped == 2
    assert fake_socket.bound == ("0.0.0.0", 5005)
    assert predictor.buffer.count == 1


def test_main_reports_skipped_packets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    checkpoint = save_checkpoint(tmp_path / "run.pt", checkpoint_payload())
    fake_socket = FakeSocket([b"garbage"])
    monkeypatch.setattr(predict_udp.socket, "socket", lambda *args: fake_socket)
    monkeypatch.setattr(sys, "argv", ["predict_udp", "--checkpoint", str(checkpoint)])

    main()

    assert "skipped 1 malformed packets" in capsys.readouterr().err


def test_main_loads_checkpoint_before_binding_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_if_bound(*args: object) -> None:
        raise AssertionError("socket should not be created")

    monkeypatch.setattr(predict_udp.socket, "socket", fail_if_bound)
    monkeypatch.setattr(
        sys, "argv", ["predict_udp", "--checkpoint", str(tmp_path / "missing.pt")]
    )
    with pytest.raises(SystemExit, match="checkpoint not found"):
        main()
