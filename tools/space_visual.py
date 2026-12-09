"""Receive raw MPU6050 samples over UDP and draw a short 3D motion trace.

Firmware packet (ASCII, one datagram per sample)::

    t_us,seq,ax,ay,az,gx,gy,gz,temp_raw

``t_us`` is the signed 64-bit ``esp_timer_get_time()`` value in microseconds,
``seq`` is uint32, and the six sensor fields plus ``temp_raw`` are signed 16-bit
registers. The firmware configures +-2 g and +-250 deg/s, so accel is scaled by
9.80665 / 16384 and gyro by pi / (180 * 131). Nominal rate is 50 Hz.

Position comes from double-integrating accelerometer data, so it is an
experimental relative visualization, not a metric trajectory. Keep the sensor
still for the calibration window (1 s by default); calibration rejects motion,
uses the gyro to estimate bias, and estimates only the accelerometer bias
component along gravity (other components are indistinguishable from tilt).

Examples::

    python -m tools.space_visual --port 5005
    python -m tools.space_visual --demo

The firmware broadcasts to 255.255.255.255 by default, so binding all
interfaces is enough; set a unicast host in menuconfig if broadcast is blocked.
"""

from __future__ import annotations

import argparse
import math
import queue
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from tools.protocol import PacketError, RawSample, UINT32_MAX, parse_packet

ACCEL_LSB_PER_G = 16384.0  # +-2 g
GYRO_LSB_PER_DPS = 131.0  # +-250 deg/s
STANDARD_GRAVITY = 9.80665
WORLD_UP = np.array([0.0, 0.0, 1.0])
SEQUENCE_WRAP = 2**31


@dataclass(frozen=True, slots=True)
class ImuSample:
    sequence: int
    time_s: float
    accel: np.ndarray  # m/s^2, body frame
    gyro: np.ndarray  # rad/s, body frame
    temperature_c: float


def to_imu_sample(raw: RawSample) -> ImuSample:
    """Scale raw registers from ``parse_packet`` to physical units."""
    accel = np.array([raw.ax, raw.ay, raw.az], dtype=np.float64) * (
        STANDARD_GRAVITY / ACCEL_LSB_PER_G
    )
    gyro = np.array([raw.gx, raw.gy, raw.gz], dtype=np.float64) * (
        math.pi / (180.0 * GYRO_LSB_PER_DPS)
    )
    return ImuSample(
        sequence=raw.seq,
        time_s=raw.t_us / 1e6,
        accel=accel,
        gyro=gyro,
        temperature_c=raw.temp_raw / 340.0 + 36.53,
    )


def _quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def _quaternion_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    """Active body-to-world rotation matrix for scalar-first [w, x, y, z]."""
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def _quaternion_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate(([math.cos(angle / 2.0)], axis * math.sin(angle / 2.0)))


def _quaternion_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return np.array(
        [
            cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            sy * cp * sr + cy * sp * cr,
            sy * cp * cr - cy * sp * sr,
        ]
    )


def _quaternion_from_up(accel: np.ndarray) -> np.ndarray:
    """Rotation that maps the measured body-frame gravity direction to world +Z."""
    norm = float(np.linalg.norm(accel))
    if norm < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0])

    measured_up = accel / norm
    axis = np.cross(measured_up, WORLD_UP)
    sin_angle = float(np.linalg.norm(axis))
    cos_angle = float(np.clip(np.dot(measured_up, WORLD_UP), -1.0, 1.0))
    if sin_angle < 1e-9:
        if cos_angle > 0.0:
            return np.array([1.0, 0.0, 0.0, 0.0])
        return np.array([0.0, 1.0, 0.0, 0.0])  # 180 degrees about body X

    axis /= sin_angle
    angle = math.atan2(sin_angle, cos_angle)
    return np.concatenate(([math.cos(angle / 2.0)], axis * math.sin(angle / 2.0)))


def _integrate_quaternion(q: np.ndarray, gyro: np.ndarray, dt: float) -> np.ndarray:
    rate = float(np.linalg.norm(gyro))
    if rate * dt < 1e-12:
        return q / np.linalg.norm(q)
    axis = gyro / rate
    delta = _quaternion_from_axis_angle(axis, rate * dt)
    q = _quaternion_multiply(q, delta)
    return q / np.linalg.norm(q)


def quaternion_angle_error(a: np.ndarray, b: np.ndarray) -> float:
    dot = float(np.clip(abs(np.dot(a, b)), 0.0, 1.0))
    return 2.0 * math.acos(dot)


class OrientationEstimator:
    """Gravity-aided gyro orientation filter.

    Quaternion convention is scalar-first ``[w, x, y, z]``, active rotation,
    body-to-world: ``world = R @ body`` and ``body = R.T @ world``. Gyro and
    accel are both body-frame. The accelerometer correction is a Mahony-style
    proportional term in rad/s per rad; its gain is ``correction_gain`` (1/s).
    Magnitude gating reduces, but cannot eliminate, interpreting linear
    acceleration as tilt. Yaw is unobservable from gravity and will drift.
    """

    def __init__(self, correction_gain: float = 0.5, gravity_gate: float = 0.15) -> None:
        if correction_gain < 0.0:
            raise ValueError("correction_gain must be non-negative")
        if gravity_gate <= 0.0:
            raise ValueError("gravity_gate must be positive")
        self.correction_gain = correction_gain
        self.gravity_gate = gravity_gate
        self.quaternion = np.array([1.0, 0.0, 0.0, 0.0])

    def reset(self, accel: np.ndarray) -> None:
        self.quaternion = _quaternion_from_up(accel)

    def update(self, accel: np.ndarray, gyro: np.ndarray, dt: float) -> None:
        if dt <= 0.0:
            return
        rotation = _quaternion_to_matrix(self.quaternion)
        omega = np.asarray(gyro, dtype=np.float64).copy()
        accel_norm = float(np.linalg.norm(accel))
        gate = self.gravity_gate * STANDARD_GRAVITY
        deviation = abs(accel_norm - STANDARD_GRAVITY)
        if accel_norm > 1e-6 and deviation < gate:
            # Scale trust in gravity down as the specific force magnitude
            # departs from 1 g; this rejects most linear acceleration.
            weight = 1.0 - deviation / gate
            measured_up = accel / accel_norm
            estimated_up = rotation.T @ WORLD_UP
            omega += self.correction_gain * weight * np.cross(measured_up, estimated_up)
        self.quaternion = _integrate_quaternion(self.quaternion, omega, dt)


class StationaryDetector:
    """Magnitude-based still detector with a consecutive-sample holdoff.

    A small constant horizontal acceleration is indistinguishable from a tilt
    using a single accelerometer; such motion may be classified as stationary.
    """

    def __init__(
        self,
        accel_threshold: float = 0.2,
        gyro_threshold: float = 0.08,
        consecutive_samples: int = 10,
    ) -> None:
        if consecutive_samples < 1:
            raise ValueError("consecutive_samples must be >= 1")
        self.accel_threshold = accel_threshold
        self.gyro_threshold = gyro_threshold
        self.consecutive_samples = consecutive_samples
        self._count = 0

    def update(self, accel: np.ndarray, gyro: np.ndarray) -> bool:
        still = (
            abs(float(np.linalg.norm(accel)) - STANDARD_GRAVITY) < self.accel_threshold
            and float(np.linalg.norm(gyro)) < self.gyro_threshold
        )
        self._count = self._count + 1 if still else 0
        return self._count >= self.consecutive_samples


class MotionEstimator:
    """Damped double integration with zero-velocity updates.

    The exponential velocity damping is not physics; it is a display stabilizer
    that prevents small residual errors from integrating forever. ZUPT is the
    primary drift control while the sensor is stationary.
    """

    def __init__(self, velocity_damping: float = 0.5) -> None:
        if velocity_damping < 0.0:
            raise ValueError("velocity_damping must be non-negative")
        self.velocity_damping = velocity_damping
        self.position = np.zeros(3)
        self.velocity = np.zeros(3)

    def reset_velocity(self) -> None:
        self.velocity[:] = 0.0

    def update(self, world_accel: np.ndarray, dt: float, stationary: bool) -> None:
        if stationary:
            self.velocity[:] = 0.0
            return
        self.velocity += world_accel * dt
        self.velocity *= math.exp(-self.velocity_damping * dt)
        self.position += self.velocity * dt


class CalibrationState(str, Enum):
    WAITING = "waiting"
    CALIBRATING = "calibrating"
    READY = "ready"
    TIMEOUT = "timeout"


@dataclass
class StreamStats:
    samples: int = 0
    duplicates: int = 0
    out_of_order: int = 0
    sequence_gaps: int = 0
    missing_packets: int = 0
    timestamp_gaps: int = 0
    integration_skips: int = 0
    stream_resets: int = 0
    calibration_rejects: int = 0
    calibration_timeouts: int = 0
    zupt_samples: int = 0


class PoseEstimator:
    """Calibration, stream ordering, orientation, and relative position."""

    def __init__(
        self,
        *,
        calibration_seconds: float = 1.0,
        calibration_timeout: float = 10.0,
        accel_correction: float = 0.5,
        velocity_damping: float = 0.5,
        max_integration_dt: float = 0.05,
        zupt_accel_threshold: float = 0.2,
        zupt_gyro_threshold: float = 0.08,
        zupt_samples: int = 10,
        calibration_accel_gate: float = 0.2,
        calibration_gyro_gate: float = 0.2,
    ) -> None:
        if calibration_seconds <= 0.0 or calibration_timeout <= 0.0:
            raise ValueError("calibration times must be positive")
        if max_integration_dt <= 0.0:
            raise ValueError("max_integration_dt must be positive")

        self.calibration_seconds = calibration_seconds
        self.calibration_timeout = calibration_timeout
        self.calibration_accel_gate = calibration_accel_gate * STANDARD_GRAVITY
        self.calibration_gyro_gate = calibration_gyro_gate
        self.max_integration_dt = max_integration_dt

        self.orientation = OrientationEstimator(accel_correction)
        self.motion = MotionEstimator(velocity_damping)
        self._still_detector = StationaryDetector(
            zupt_accel_threshold, zupt_gyro_threshold, zupt_samples
        )
        self.stats = StreamStats()
        self.calibration_state = CalibrationState.WAITING
        self.calibration_message = "waiting for samples"
        self.gyro_bias = np.zeros(3)
        self.accel_bias = np.zeros(3)
        self.is_stationary = False
        self.last_accel_magnitude = 0.0
        self.last_gyro_magnitude = 0.0

        self._cal_accel: list[np.ndarray] = []
        self._cal_gyro: list[np.ndarray] = []
        self._cal_times: list[float] = []
        self._stream_start: float | None = None
        self._last_time: float | None = None
        self._last_sequence: int | None = None
        self._calibration_timed_out = False

    @property
    def quaternion(self) -> np.ndarray:
        return self.orientation.quaternion

    @property
    def position(self) -> np.ndarray:
        return self.motion.position

    @property
    def velocity(self) -> np.ndarray:
        return self.motion.velocity

    @property
    def is_ready(self) -> bool:
        return self.calibration_state is CalibrationState.READY

    def _reset_calibration_window(self) -> None:
        self._cal_accel.clear()
        self._cal_gyro.clear()
        self._cal_times.clear()
        if not self.is_ready and not self._calibration_timed_out:
            self.calibration_state = CalibrationState.WAITING
            self.calibration_message = "hold still for calibration"

    def _check_calibration_timeout(self, now_s: float) -> None:
        if self.is_ready or self._stream_start is None or self._calibration_timed_out:
            return
        if now_s - self._stream_start >= self.calibration_timeout:
            self._calibration_timed_out = True
            self.stats.calibration_timeouts += 1
            self.calibration_state = CalibrationState.TIMEOUT
            self.calibration_message = "calibration timed out; hold still"

    def _collect_calibration(self, sample: ImuSample) -> None:
        accel_norm = float(np.linalg.norm(sample.accel))
        gyro_norm = float(np.linalg.norm(sample.gyro))
        self.last_accel_magnitude = accel_norm
        self.last_gyro_magnitude = gyro_norm

        if (
            abs(accel_norm - STANDARD_GRAVITY) > self.calibration_accel_gate
            or gyro_norm > self.calibration_gyro_gate
        ):
            self.stats.calibration_rejects += 1
            self._reset_calibration_window()
            if not self._calibration_timed_out:
                self.calibration_state = CalibrationState.CALIBRATING
                self.calibration_message = "movement detected; hold still"
            self._check_calibration_timeout(sample.time_s)
            return

        self._cal_accel.append(sample.accel.copy())
        self._cal_gyro.append(sample.gyro.copy())
        self._cal_times.append(sample.time_s)
        duration = self._cal_times[-1] - self._cal_times[0]

        if not self._calibration_timed_out:
            self.calibration_state = CalibrationState.CALIBRATING
            self.calibration_message = (
                f"hold still {duration:.1f}/{self.calibration_seconds:.1f} s"
            )

        if duration >= self.calibration_seconds:
            self._finish_calibration()
        self._check_calibration_timeout(sample.time_s)

    def _finish_calibration(self) -> None:
        accel = np.array(self._cal_accel)
        gyro = np.array(self._cal_gyro)
        duration = self._cal_times[-1] - self._cal_times[0]

        # A single stationary pose cannot separate a horizontal accelerometer
        # offset from a tilt; only the bias component along gravity is
        # observable here. Full 3-axis accel bias needs multi-position data.
        mean_accel = accel.mean(axis=0)
        mean_gyro = gyro.mean(axis=0)
        accel_std = float(np.max(accel.std(axis=0)))
        gyro_std = float(np.max(gyro.std(axis=0)))
        plausible = (
            len(self._cal_times) >= 20
            and duration >= self.calibration_seconds
            and abs(float(np.linalg.norm(mean_accel)) - STANDARD_GRAVITY) < 0.15 * STANDARD_GRAVITY
            and accel_std < 0.15
            and gyro_std < 0.02
        )
        if not plausible:
            self.stats.calibration_rejects += 1
            self._reset_calibration_window()
            if not self._calibration_timed_out:
                self.calibration_state = CalibrationState.CALIBRATING
                self.calibration_message = "unstable window; hold still"
            return

        self.gyro_bias = mean_gyro
        self.orientation.reset(mean_accel)
        rotation = _quaternion_to_matrix(self.orientation.quaternion)
        self.accel_bias = mean_accel - rotation.T @ (WORLD_UP * STANDARD_GRAVITY)
        self.calibration_state = CalibrationState.READY
        self.calibration_message = "ready"
        self._calibration_timed_out = False
        self._reset_calibration_window()

    def update(self, sample: ImuSample) -> None:
        self.stats.samples += 1
        if self._last_sequence is None:
            self._last_sequence = sample.sequence
            self._last_time = sample.time_s
            self._stream_start = sample.time_s
            self._collect_calibration(sample)
            return

        sequence_delta = (sample.sequence - self._last_sequence) & UINT32_MAX
        if sequence_delta == 0:
            self.stats.duplicates += 1
            return
        if sequence_delta >= SEQUENCE_WRAP:
            self.stats.out_of_order += 1
            return

        dt = sample.time_s - self._last_time
        if dt <= 0.0:
            if dt < -1.0:
                # Device rebooted: timestamps restarted near zero.
                self.stats.stream_resets += 1
                self._last_time = sample.time_s
                self._last_sequence = sample.sequence
                self._stream_start = sample.time_s
                self._calibration_timed_out = False
                self.motion.reset_velocity()
                self._reset_calibration_window()
                return
            self.stats.out_of_order += 1
            return

        missing = sequence_delta - 1
        if missing:
            self.stats.sequence_gaps += 1
            self.stats.missing_packets += missing

        if dt > self.max_integration_dt:
            # Do not integrate across an unknown gap; restart the segment.
            self.stats.timestamp_gaps += 1
            self.stats.integration_skips += 1
            self._last_time = sample.time_s
            self._last_sequence = sample.sequence
            self.motion.reset_velocity()
            self._reset_calibration_window()
            self._check_calibration_timeout(sample.time_s)
            return

        self._last_time = sample.time_s
        self._last_sequence = sample.sequence
        if not self.is_ready:
            self._collect_calibration(sample)
            return

        accel = sample.accel - self.accel_bias
        gyro = sample.gyro - self.gyro_bias
        self.last_accel_magnitude = float(np.linalg.norm(accel))
        self.last_gyro_magnitude = float(np.linalg.norm(gyro))
        self.is_stationary = self._still_detector.update(accel, gyro)
        if self.is_stationary:
            self.stats.zupt_samples += 1

        self.orientation.update(accel, gyro, dt)
        rotation = _quaternion_to_matrix(self.orientation.quaternion)
        world_accel = rotation @ accel - WORLD_UP * STANDARD_GRAVITY
        self.motion.update(world_accel, dt, self.is_stationary)


class UdpReceiver:
    def __init__(self, port: int, bind_host: str = "0.0.0.0", max_queue: int = 500) -> None:
        if max_queue < 1:
            raise ValueError("max_queue must be >= 1")
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._socket.bind((bind_host, port))
            self._socket.settimeout(0.2)
        except OSError:
            self._socket.close()
            raise
        self.port = int(self._socket.getsockname()[1])
        self.queue: queue.Queue[ImuSample] = queue.Queue(maxsize=max_queue)
        self.received = 0
        self.malformed = 0
        self.queue_dropped = 0
        self.last_received_at: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="mpu6050-udp", daemon=True)
        self._started = False
        self._closed = False

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("receiver is closed")
        if self._started:
            raise RuntimeError("receiver already started")
        self._thread.start()
        self._started = True

    def _offer(self, sample: ImuSample) -> None:
        try:
            self.queue.put_nowait(sample)
        except queue.Full:
            try:
                self.queue.get_nowait()  # drop the oldest to keep live data current
            except queue.Empty:
                pass
            self.queue_dropped += 1
            try:
                self.queue.put_nowait(sample)
            except queue.Full:
                self.queue_dropped += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                payload, _ = self._socket.recvfrom(256)
            except TimeoutError:
                continue
            except OSError:
                break
            try:
                sample = to_imu_sample(parse_packet(payload))
            except PacketError:
                self.malformed += 1
                continue
            self.received += 1
            self.last_received_at = time.monotonic()
            self._offer(sample)

    def drain(self) -> list[ImuSample]:
        samples = []
        while True:
            try:
                samples.append(self.queue.get_nowait())
            except queue.Empty:
                return samples

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._socket.close()
        if self._started:
            self._thread.join(timeout=1.0)


class DemoMotion:
    """Deterministic, physically consistent synthetic IMU trajectory."""

    def __init__(self, rest_seconds: float = 1.2) -> None:
        self.rest_seconds = rest_seconds

    def orientation(self, t: float) -> np.ndarray:
        if t < self.rest_seconds:
            return np.array([1.0, 0.0, 0.0, 0.0])
        tau = t - self.rest_seconds
        return _quaternion_from_euler(
            roll=0.35 * math.sin(2.0 * math.pi * 0.20 * tau),
            pitch=0.25 * math.sin(2.0 * math.pi * 0.13 * tau),
            yaw=0.40 * math.sin(2.0 * math.pi * 0.08 * tau),
        )

    def world_accel(self, t: float) -> np.ndarray:
        if t < self.rest_seconds:
            return np.zeros(3)
        tau = t - self.rest_seconds
        return np.array(
            [
                0.8 * math.sin(2.0 * math.pi * 0.12 * tau),
                0.6 * math.sin(2.0 * math.pi * 0.09 * tau),
                0.4 * math.sin(2.0 * math.pi * 0.07 * tau),
            ]
        )

    def angular_velocity(self, t: float) -> np.ndarray:
        h = 1e-4
        q_minus = self.orientation(t - h)
        q_plus = self.orientation(t + h)
        if float(np.dot(q_minus, q_plus)) < 0.0:
            q_plus = -q_plus
        q_dot = (q_plus - q_minus) / (2.0 * h)
        q = self.orientation(t)
        return 2.0 * _quaternion_multiply(_quaternion_conjugate(q), q_dot)[1:]

    def sample(self, t: float, sequence: int) -> ImuSample:
        q = self.orientation(t)
        rotation = _quaternion_to_matrix(q)
        specific_force = self.world_accel(t) + WORLD_UP * STANDARD_GRAVITY
        return ImuSample(
            sequence=sequence,
            time_s=t,
            accel=rotation.T @ specific_force,
            gyro=self.angular_velocity(t),
            temperature_c=25.0,
        )


def run_visualizer(port: int, trace_length: int, demo: bool, axis_limit: float) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    receiver = None
    estimator = PoseEstimator()
    trail: deque[np.ndarray] = deque(maxlen=trace_length)
    last_sequence = 0
    last_sample_time: float | None = None
    demo_source = DemoMotion() if demo else None
    demo_time = 0.0
    demo_wall_start = time.monotonic()

    try:
        if not demo:
            receiver = UdpReceiver(port)
            receiver.start()

        figure = plt.figure("MPU6050 motion")
        axes = figure.add_subplot(111, projection="3d")
        axes.set_xlabel("x (m, relative)")
        axes.set_ylabel("y (m, relative)")
        axes.set_zlabel("z (m, relative)")
        axes.set_box_aspect((1.0, 1.0, 1.0))
        axes.set_xlim(-axis_limit, axis_limit)
        axes.set_ylim(-axis_limit, axis_limit)
        axes.set_zlim(-axis_limit, axis_limit)
        (line,) = axes.plot([], [], [], linewidth=1.5)
        (marker,) = axes.plot([], [], [], "o", color="tab:red")
        axis_lines = []
        for color in ("tab:red", "tab:green", "tab:blue"):
            (axis_line,) = axes.plot([], [], [], color=color, linewidth=2)
            axis_lines.append(axis_line)
        title = axes.set_title("waiting for samples", fontsize=8, loc="left")

        def update(_frame: int) -> tuple:
            nonlocal last_sequence, last_sample_time, demo_time
            if demo_source is not None:
                elapsed = time.monotonic() - demo_wall_start
                while demo_time <= elapsed:
                    sample = demo_source.sample(demo_time, last_sequence)
                    estimator.update(sample)
                    trail.append(estimator.position.copy())
                    last_sample_time = sample.time_s
                    demo_time += 0.01
                    last_sequence += 1
            elif receiver is not None:
                for sample in receiver.drain():
                    estimator.update(sample)
                    trail.append(estimator.position.copy())
                    last_sequence = sample.sequence
                    last_sample_time = sample.time_s

            if trail:
                points = np.array(trail)
                line.set_data(points[:, 0], points[:, 1])
                line.set_3d_properties(points[:, 2])
                marker.set_data([points[-1, 0]], [points[-1, 1]])
                marker.set_3d_properties([points[-1, 2]])

                rotation = _quaternion_to_matrix(estimator.quaternion)
                origin = points[-1]
                axis_length = 0.15 * axis_limit
                for index, axis_line in enumerate(axis_lines):
                    endpoint = origin + rotation[:, index] * axis_length
                    axis_line.set_data([origin[0], endpoint[0]], [origin[1], endpoint[1]])
                    axis_line.set_3d_properties([origin[2], endpoint[2]])

            if receiver is not None:
                age = (
                    time.monotonic() - receiver.last_received_at
                    if receiver.last_received_at is not None
                    else None
                )
                rx_text = (
                    f"udp ok {receiver.received} bad {receiver.malformed} "
                    f"qdrop {receiver.queue_dropped}"
                )
            else:
                age = 0.0
                rx_text = "demo"
            stats = estimator.stats
            age_text = "none" if age is None else f"{age:.2f}s"
            if age is not None and age > 1.0:
                age_text += " STALE"
            calib_extra = (
                ""
                if estimator.is_ready
                else f" | rej {stats.calibration_rejects} to {stats.calibration_timeouts}"
            )
            demo_text = ""
            if demo_source is not None and estimator.is_ready and last_sample_time is not None:
                truth = demo_source.orientation(last_sample_time)
                demo_text = f" | orient err {math.degrees(quaternion_angle_error(estimator.quaternion, truth)):.1f} deg"
            title.set_text(
                f"{estimator.calibration_state.value}: {estimator.calibration_message}\n"
                f"pos_rel ({estimator.position[0]:+.3f}, {estimator.position[1]:+.3f}, "
                f"{estimator.position[2]:+.3f}) m (experimental){demo_text}\n"
                f"seq {last_sequence} age {age_text} | zupt "
                f"{'on' if estimator.is_stationary else 'off'} | "
                f"a {estimator.last_accel_magnitude:.2f} m/s2 g "
                f"{estimator.last_gyro_magnitude:.3f} rad/s\n"
                f"{rx_text} | dup {stats.duplicates} ooo {stats.out_of_order} "
                f"miss {stats.missing_packets} gaps {stats.integration_skips}"
                f"{calib_extra}"
            )
            return line, marker, *axis_lines, title

        animation = FuncAnimation(figure, update, interval=33, blit=False, cache_frame_data=False)
        try:
            plt.show()
        finally:
            del animation
    finally:
        if receiver is not None:
            receiver.close()


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=_port, default=5005, help="UDP listen port")
    parser.add_argument("--trace", type=int, default=300, help="number of points in the trail")
    parser.add_argument("--axis-limit", type=_positive_float, default=1.0, help="fixed axis bound (m)")
    parser.add_argument("--demo", action="store_true", help="use a synthetic trajectory")
    args = parser.parse_args()
    if args.trace < 2:
        parser.error("--trace must be at least 2")
    try:
        run_visualizer(args.port, args.trace, args.demo, args.axis_limit)
    except OSError as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
