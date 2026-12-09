import math
import socket

import numpy as np
import pytest

from tools.protocol import parse_packet
from tools.space_visual import (
    GYRO_LSB_PER_DPS,
    STANDARD_GRAVITY,
    CalibrationState,
    DemoMotion,
    ImuSample,
    OrientationEstimator,
    PoseEstimator,
    UdpReceiver,
    WORLD_UP,
    _integrate_quaternion,
    _quaternion_from_axis_angle,
    _quaternion_from_up,
    _quaternion_multiply,
    _quaternion_to_matrix,
    quaternion_angle_error,
    to_imu_sample,
)

G = STANDARD_GRAVITY


def packet(seq=0, t_us=0, ax=0, ay=0, az=16384, gx=0, gy=0, gz=0, temp=0) -> bytes:
    return f"{t_us},{seq},{ax},{ay},{az},{gx},{gy},{gz},{temp}".encode()


def imu(
    sequence: int,
    t: float,
    accel=(0.0, 0.0, G),
    gyro=(0.0, 0.0, 0.0),
    temperature: float = 25.0,
) -> ImuSample:
    return ImuSample(
        sequence,
        t,
        np.array(accel, dtype=np.float64),
        np.array(gyro, dtype=np.float64),
        temperature,
    )


def calibrated_estimator(**kwargs) -> PoseEstimator:
    estimator = PoseEstimator(calibration_seconds=1.0, **kwargs)
    for index in range(101):
        estimator.update(imu(index, index * 0.01))
    assert estimator.is_ready
    return estimator


def test_to_imu_sample_converts_raw_units() -> None:
    sample = to_imu_sample(parse_packet(packet(seq=7, t_us=1_500_000, az=16384, gx=131, temp=0)))
    assert sample.sequence == 7
    assert sample.time_s == pytest.approx(1.5)
    assert np.allclose(sample.accel, [0.0, 0.0, G])
    assert sample.gyro[0] == pytest.approx(math.pi / 180.0)
    assert sample.gyro[1] == 0.0
    assert sample.temperature_c == pytest.approx(36.53)


def test_identity_quaternion_rotation() -> None:
    assert np.allclose(_quaternion_to_matrix(np.array([1.0, 0.0, 0.0, 0.0])), np.eye(3))


@pytest.mark.parametrize(
    ("axis", "vector", "expected"),
    [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ],
)
def test_ninety_degree_rotations(axis, vector, expected) -> None:
    q = _quaternion_from_axis_angle(np.array(axis), math.pi / 2.0)
    assert np.allclose(_quaternion_to_matrix(q) @ np.array(vector), expected, atol=1e-12)


def test_one_hundred_eighty_degree_rotation() -> None:
    q = _quaternion_from_axis_angle(np.array([1.0, 0.0, 0.0]), math.pi)
    rotation = _quaternion_to_matrix(q)
    assert np.allclose(rotation @ np.array([0.0, 0.0, 1.0]), [0.0, 0.0, -1.0], atol=1e-12)
    assert np.allclose(rotation, np.diag([1.0, -1.0, -1.0]), atol=1e-12)


def test_quaternion_from_up_aligns_gravity() -> None:
    accel = np.array([0.3, -0.4, 0.8]) * G
    q = _quaternion_from_up(accel)
    assert np.allclose(_quaternion_to_matrix(q) @ (accel / np.linalg.norm(accel)), WORLD_UP)
    assert np.linalg.norm(q) == pytest.approx(1.0)


def test_quaternion_integration_normalizes_and_tracks_sign() -> None:
    q = _integrate_quaternion(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, math.pi]), 0.5)
    assert np.linalg.norm(q) == pytest.approx(1.0)

    positive = OrientationEstimator()
    positive.update(np.array([0.0, 0.0, G]), np.array([0.0, 0.0, math.pi / 2.0]), 1.0)
    negative = OrientationEstimator()
    negative.update(np.array([0.0, 0.0, G]), np.array([0.0, 0.0, -math.pi / 2.0]), 1.0)
    assert np.allclose(
        _quaternion_to_matrix(positive.quaternion) @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]
    )
    assert np.allclose(
        _quaternion_to_matrix(negative.quaternion) @ np.array([1.0, 0.0, 0.0]), [0.0, -1.0, 0.0]
    )


def test_accelerometer_correction_reduces_tilt_error() -> None:
    tilt = 0.4
    truth = _quaternion_from_axis_angle(np.array([1.0, 0.0, 0.0]), tilt)
    accel = _quaternion_to_matrix(truth).T @ WORLD_UP * G
    estimator = OrientationEstimator(correction_gain=0.5)
    for _ in range(1000):
        estimator.update(accel, np.zeros(3), 0.01)
    rotation = _quaternion_to_matrix(estimator.quaternion)
    roll = math.atan2(rotation[2, 1], rotation[2, 2])
    assert abs(roll - tilt) < 0.02


def test_gravity_gate_rejects_linear_acceleration() -> None:
    estimator = OrientationEstimator(gravity_gate=0.15)
    estimator.update(np.array([2.0 * G, 0.0, 0.0]), np.zeros(3), 0.1)
    assert np.allclose(estimator.quaternion, [1.0, 0.0, 0.0, 0.0])


def test_stationary_calibration_succeeds() -> None:
    estimator = calibrated_estimator()
    assert estimator.calibration_state is CalibrationState.READY
    assert np.allclose(estimator.accel_bias, [0.0, 0.0, 0.0], atol=1e-9)


def test_movement_during_calibration_is_rejected_then_recovers() -> None:
    estimator = PoseEstimator(calibration_seconds=1.0)
    for index in range(50):
        estimator.update(imu(index, index * 0.01, gyro=(0.5, 0.0, 0.0)))
    assert not estimator.is_ready
    assert estimator.stats.calibration_rejects > 0
    for index in range(50, 151):
        estimator.update(imu(index, index * 0.01))
    assert estimator.is_ready


def test_calibration_timeout_is_reported_and_recovers() -> None:
    estimator = PoseEstimator(calibration_seconds=1.0, calibration_timeout=1.0)
    for index in range(150):
        estimator.update(imu(index, index * 0.01, gyro=(0.5, 0.0, 0.0)))
    assert estimator.calibration_state is CalibrationState.TIMEOUT
    assert not estimator.is_ready
    for index in range(150, 251):
        estimator.update(imu(index, index * 0.01))
    assert estimator.is_ready


def test_calibration_rejects_accelerometer_variance() -> None:
    estimator = PoseEstimator(calibration_seconds=1.0)
    for index in range(101):
        accel = [1.0 if index % 2 else -1.0, 0.0, G]
        estimator.update(imu(index, index * 0.01, accel=accel))
    assert not estimator.is_ready
    assert estimator.stats.calibration_rejects > 0


def test_static_accelerometer_bias_is_removed_and_zup_holds_position() -> None:
    biased = np.array([0.02, -0.01, G + 0.8])
    estimator = PoseEstimator(calibration_seconds=1.0)
    for index in range(101):
        estimator.update(imu(index, index * 0.01, accel=biased))
    assert estimator.is_ready
    assert estimator.accel_bias[2] == pytest.approx(0.8, abs=0.01)
    for index in range(101, 1101):
        estimator.update(imu(index, index * 0.01, accel=biased))
    assert np.linalg.norm(estimator.position) < 1e-9


def test_stationary_sensor_has_no_significant_60_second_drift() -> None:
    rng = np.random.default_rng(0)
    estimator = PoseEstimator(calibration_seconds=1.0)
    for index in range(101):
        estimator.update(imu(index, index * 0.01))
    for index in range(101, 6101):
        noise = rng.normal(0.0, 0.03, 3)
        estimator.update(imu(index, index * 0.01, accel=[0.0, 0.0, G] + noise))
    assert estimator.stats.zupt_samples > 5000
    assert np.linalg.norm(estimator.position) < 0.01


def test_duplicate_and_out_of_order_samples_are_rejected() -> None:
    estimator = calibrated_estimator()
    last_sequence = 101
    estimator.update(imu(last_sequence, 1.01))
    position = estimator.position.copy()
    estimator.update(imu(last_sequence, 1.01))
    estimator.update(imu(last_sequence - 1, 1.0))
    assert estimator.stats.duplicates == 1
    assert estimator.stats.out_of_order == 1
    assert np.array_equal(estimator.position, position)


def test_sequence_gap_is_counted_without_breaking_integration() -> None:
    estimator = calibrated_estimator()
    estimator.update(imu(105, 1.01))
    assert estimator.stats.sequence_gaps == 1
    assert estimator.stats.missing_packets == 4
    assert estimator.stats.integration_skips == 0


def test_large_timestamp_gap_resets_velocity_without_position_jump() -> None:
    estimator = calibrated_estimator()
    for index in range(101, 121):
        estimator.update(imu(index, (index - 100) * 0.01 + 1.0, accel=[0.0, 0.0, G + 1.0]))
    assert np.linalg.norm(estimator.velocity) > 0.0
    position = estimator.position.copy()
    estimator.update(imu(121, 2.01))
    assert estimator.stats.timestamp_gaps == 1
    assert estimator.stats.integration_skips == 1
    assert np.array_equal(estimator.position, position)
    assert np.array_equal(estimator.velocity, np.zeros(3))
    estimator.update(imu(122, 2.02))
    assert np.linalg.norm(estimator.position) >= 0.0


def test_demo_is_consistent_at_rest() -> None:
    sample = DemoMotion().sample(0.0, 0)
    assert np.allclose(sample.accel, [0.0, 0.0, G], atol=1e-12)
    assert np.allclose(sample.gyro, [0.0, 0.0, 0.0], atol=1e-12)


def test_demo_measurements_match_its_orientation_and_acceleration() -> None:
    demo = DemoMotion()
    t = 3.0
    dt = 0.01
    sample = demo.sample(t, 0)
    rotation = _quaternion_to_matrix(demo.orientation(t))
    assert np.allclose(
        rotation @ sample.accel - WORLD_UP * G, demo.world_accel(t), atol=1e-12
    )
    predicted = _integrate_quaternion(demo.orientation(t), sample.gyro, dt)
    truth = demo.orientation(t + dt)
    assert quaternion_angle_error(predicted, truth) < 1e-3


def test_demo_orientation_tracks_ground_truth() -> None:
    demo = DemoMotion()
    estimator = PoseEstimator(calibration_seconds=1.0)
    final_time = 8.0
    for index in range(int(final_time / 0.01) + 1):
        t = index * 0.01
        estimator.update(demo.sample(t, index))
    assert estimator.is_ready
    error = quaternion_angle_error(estimator.quaternion, demo.orientation(final_time))
    assert error < math.radians(3.0)


def test_udp_receiver_delivers_a_packet_and_counts_malformed() -> None:
    receiver = UdpReceiver(port=0, bind_host="127.0.0.1")
    receiver.start()
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sender.sendto(b"not,a,packet", ("127.0.0.1", receiver.port))
        sender.sendto(packet(seq=42), ("127.0.0.1", receiver.port))
        sample = receiver.queue.get(timeout=2.0)
    finally:
        sender.close()
        receiver.close()
    assert sample.sequence == 42
    assert receiver.malformed == 1
    assert GYRO_LSB_PER_DPS == 131.0


def test_udp_queue_is_bounded_and_drops_oldest() -> None:
    receiver = UdpReceiver(port=0, bind_host="127.0.0.1", max_queue=2)
    try:
        for sequence in range(4):
            receiver._offer(imu(sequence, sequence * 0.01))
        samples = receiver.drain()
    finally:
        receiver.close()
    assert [sample.sequence for sample in samples] == [2, 3]
    assert receiver.queue_dropped == 2


def test_receiver_lifecycle_rejects_invalid_reuse() -> None:
    receiver = UdpReceiver(port=0, bind_host="127.0.0.1")
    receiver.close()
    receiver.close()
    with pytest.raises(RuntimeError):
        receiver.start()

    other = UdpReceiver(port=0, bind_host="127.0.0.1")
    other.start()
    try:
        with pytest.raises(RuntimeError):
            other.start()
    finally:
        other.close()


def test_quaternion_multiply_matches_matrix_product() -> None:
    a = _quaternion_from_axis_angle(np.array([1.0, 2.0, -1.0]), 0.7)
    b = _quaternion_from_axis_angle(np.array([-2.0, 1.0, 0.5]), -1.1)
    left = _quaternion_to_matrix(_quaternion_multiply(a, b))
    right = _quaternion_to_matrix(a) @ _quaternion_to_matrix(b)
    assert np.allclose(left, right)
