"""JAKA Zu 5 door HAL, wrist camera, and pluggable gripper drivers.

The SDK and RealSense bindings are required only when opening their hardware.
The controller's active TCP, payload, and wrist I/O must be configured for
the mounted tooling before homing or servoing.
"""

import argparse
import json
import logging
import struct
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Event, Lock, Thread

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from robot_hal import (
    MirrorDoorAdapter, RealRobotAdapter, SafetyConfig, SafetyGuard, TimestampedSensorBuffer,
)


_LOG = logging.getLogger(__name__)
_T265_ERROR = "RealSense T265 has no RGB color sensor; mount L515 or D455 on the wrist"


def _finite_vector(value, length, name):
    error = f"{name} must contain {length} finite real values"
    try:
        array = np.asarray(value)
        if array.shape != (length,) or array.dtype.kind not in "iuf":
            raise ValueError(error)
        array = array.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(error) from exc
    if not np.isfinite(array).all():
        raise ValueError(error)
    return array


def _finite_scalar(value, name, *, minimum=None, inclusive=False):
    error = f"{name} must be finite and real"
    try:
        if np.ndim(value) != 0 or np.iscomplexobj(value):
            raise ValueError(error)
        scalar = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(error) from exc
    if not np.isfinite(scalar):
        raise ValueError(error)
    if minimum is not None and (scalar < minimum or (scalar == minimum and not inclusive)):
        raise ValueError(f"{name} must be {'at least' if inclusive else 'greater than'} {minimum}")
    return scalar


def _bounded_int(value, name, low, high):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not low <= value <= high):
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return int(value)


@dataclass
class JakaConfig:
    """Six-axis JAKA Zu 5 with a DH-Robotics PGI-140-80 (80 mm stroke).

    The nominal 1.16 kg mass and 0.15 m flange-to-TCP Z offset describe
    the gripper. Use the measured payload downstream of the F/T sensor.
    The controller must already report the active grip TCP, so the offset
    is metadata and is never added to SDK poses a second time.

    wrist_camera_extrinsics describes the RealSense L515/D455 optical
    frame in the TCP frame as (x, y, z) in metres followed by an XYZW
    quaternion. None indicates that hand-eye calibration is unavailable.
    """

    robot_ip: str = "10.5.5.100"
    home_joints_rad: tuple[float, ...] = (0.0, 0.52, 1.35, 0.0, -0.30, 0.0)
    joint_move_speed: float = 0.6
    control_hz: float = 20.0
    servo_substeps: int = 6
    max_width_m: float = 0.08
    base_yaw_rad: float = 0.0
    base_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    servo_step_s: float = 0.008
    interpolate_substeps: bool = True
    max_skew_s: float = 0.08
    power_on_connect: bool = True
    enable_on_connect: bool = True
    tool_mass_kg: float = 1.16
    tcp_offset_z_m: float = 0.15
    wrist_camera_extrinsics: tuple[float, ...] | None = None

    def __post_init__(self):
        if not isinstance(self.robot_ip, str) or not self.robot_ip.strip():
            raise ValueError("robot_ip must be a nonempty string")
        self.home_joints_rad = tuple(_finite_vector(self.home_joints_rad, 6, "home_joints_rad"))
        self.base_offset_xyz = tuple(_finite_vector(self.base_offset_xyz, 3, "base_offset_xyz"))
        self.base_yaw_rad = _finite_scalar(self.base_yaw_rad, "base_yaw_rad")
        self.tool_mass_kg = _finite_scalar(self.tool_mass_kg, "tool_mass_kg", minimum=0, inclusive=True)
        self.tcp_offset_z_m = _finite_scalar(self.tcp_offset_z_m, "tcp_offset_z_m")
        if self.wrist_camera_extrinsics is not None:
            pose = _finite_vector(self.wrist_camera_extrinsics, 7, "wrist_camera_extrinsics")
            if not np.isclose(np.linalg.norm(pose[3:]), 1.0, atol=1e-5):
                raise ValueError("wrist_camera_extrinsics requires a unit XYZW quaternion")
            self.wrist_camera_extrinsics = tuple(pose)
        for name in ("joint_move_speed", "control_hz", "max_width_m", "servo_step_s"):
            setattr(self, name, _finite_scalar(getattr(self, name), name, minimum=0))
        self.max_skew_s = _finite_scalar(self.max_skew_s, "max_skew_s", minimum=0, inclusive=True)
        if (isinstance(self.servo_substeps, (bool, np.bool_))
                or not isinstance(self.servo_substeps, (int, np.integer))
                or self.servo_substeps < 1):
            raise ValueError("servo_substeps must be a positive integer")
        self.servo_substeps = int(self.servo_substeps)
        for name in ("interpolate_substeps", "power_on_connect", "enable_on_connect"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be a boolean")


def jaka_tcp_to_world_pose(tcp_mm_rpy, *, base_yaw_rad: float = 0.0,
                           base_offset_xyz=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Convert JAKA millimetres and fixed-axis XYZ radians to metres and XYZW."""
    tcp = _finite_vector(tcp_mm_rpy, 6, "tcp_mm_rpy")
    offset = _finite_vector(base_offset_xyz, 3, "base_offset_xyz")
    base = Rotation.from_euler("z", _finite_scalar(base_yaw_rad, "base_yaw_rad"))
    return base.apply(tcp[:3] / 1000.0) + offset, (base * Rotation.from_euler("xyz", tcp[3:])).as_quat()


def world_pose_to_jaka_tcp(pos_xyz_m, quat_xyzw, *, base_yaw_rad: float = 0.0,
                           base_offset_xyz=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Convert a world position and XYZW quaternion to JAKA TCP coordinates."""
    position = _finite_vector(pos_xyz_m, 3, "pos_xyz_m")
    rotation = Rotation.from_quat(_finite_vector(quat_xyzw, 4, "quat_xyzw"))
    offset = _finite_vector(base_offset_xyz, 3, "base_offset_xyz")
    inverse_base = Rotation.from_euler("z", -_finite_scalar(base_yaw_rad, "base_yaw_rad"))
    return np.concatenate((1000.0 * inverse_base.apply(position - offset),
                           (inverse_base * rotation).as_euler("xyz")))


def _check_sdk_result(operation, result):
    code = result[0] if isinstance(result, tuple) and result else result
    if not isinstance(code, (int, np.integer)) or code != 0:
        raise RuntimeError(f"JAKA {operation} failed with return code {code!r}")
    return result


def _sdk_call(client, operation, *args):
    return _check_sdk_result(operation, getattr(client, operation)(*args))


def _read_sdk_vector(client, operation):
    result = _sdk_call(client, operation)
    if not isinstance(result, tuple) or len(result) < 2:
        raise RuntimeError(f"JAKA {operation} returned no position")
    return _finite_vector(result[1], 6, operation)


def _new_rc_client(ip):
    try:
        import jkrc
    except ImportError as exc:
        raise RuntimeError("Install the JAKA Python SDK to connect to the robot") from exc
    return jkrc.RC(ip)


def _cleanup(description, callback, *args):
    try:
        callback(*args)
    except Exception:
        _LOG.warning("%s failed during cleanup", description, exc_info=True)


class GripperDriver(ABC):
    """Control an aperture with -1 open and +1 closed, in metres for telemetry."""

    @abstractmethod
    def command(self, action_scalar: float) -> None:
        """Send an aperture command."""

    @abstractmethod
    def read_state(self) -> tuple[float, float]:
        """Return width in metres and signed speed in metres per second."""

    def open(self) -> None:
        self.command(-1.0)

    def close(self) -> None:
        """Release gripper resources."""


def modbus_crc16(data: bytes | Sequence[int]) -> int:
    crc = 0xFFFF
    for byte in bytes(data):
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
    return crc


def append_modbus_crc16(data: bytes | Sequence[int]) -> bytes:
    payload = bytes(data)
    return payload + modbus_crc16(payload).to_bytes(2, "little")


def build_modbus_read_frame(slave_id: int, register: int, count: int = 1) -> bytes:
    """Build a Modbus RTU Read Holding Registers (0x03) request."""
    slave_id = _bounded_int(slave_id, "slave_id", 1, 247)
    count = _bounded_int(count, "count", 1, 125)
    register = _bounded_int(register, "register", 0, 0x10000 - count)
    return append_modbus_crc16(struct.pack(">BBHH", slave_id, 0x03, register, count))


def parse_modbus_read_response(frame: bytes | Sequence[int], slave_id: int,
                               count: int = 1) -> tuple[int, ...]:
    """Validate a 0x03 response and return its register values."""
    slave_id = _bounded_int(slave_id, "slave_id", 1, 247)
    count = _bounded_int(count, "count", 1, 125)
    frame = bytes(frame)
    if len(frame) < 5:
        raise ValueError("Modbus read response is too short")
    if modbus_crc16(frame) != 0:
        raise ValueError("Modbus read response CRC mismatch")
    if frame[0] != slave_id:
        raise ValueError("Modbus read response has an unexpected slave ID")
    if frame[1] == 0x83 and len(frame) == 5:
        raise ValueError(f"Modbus read exception 0x{frame[2]:02X}")
    if frame[1] != 0x03:
        raise ValueError("Modbus read response has an unexpected function code")
    if frame[2] != 2 * count or len(frame) != 5 + 2 * count:
        raise ValueError("Modbus read response has an unexpected byte count or length")
    return struct.unpack_from(f">{count}H", frame, 3)


def _send_tio_frame(client, channel, payload):
    frame = append_modbus_crc16(payload)
    send = getattr(client, "send_tio_rs485_command", None)
    if send is None:
        # The published SDK uses a bytearray with this spelling.
        _sdk_call(client, "send_tio_rs_command", channel, bytearray(frame))
        return
    try:
        result = send(channel, frame)
    except TypeError:
        result = send(channel, list(frame))
    _check_sdk_result("send_tio_rs485_command", result)


def _closure_fraction(action_scalar):
    scalar = _finite_scalar(action_scalar, "action_scalar")
    return (min(1.0, max(-1.0, scalar)) + 1.0) / 2.0


class _EstimatedGripper(GripperDriver):
    """Estimate aperture with a smooth stroke between commanded widths."""

    def __init__(self, max_width_m, stroke_time_s, clock_fn):
        self.max_width_m = _finite_scalar(max_width_m, "max_width_m", minimum=0)
        self.stroke_time_s = _finite_scalar(stroke_time_s, "stroke_time_s", minimum=0)
        self._clock_fn = clock_fn
        self._start_width = self._target_width = self.max_width_m
        self._started_s = 0.0

    def _estimate(self, now):
        distance = self._target_width - self._start_width
        duration = abs(distance) / self.max_width_m * self.stroke_time_s
        if duration == 0.0:
            return self._target_width, 0.0
        progress = min(1.0, max(0.0, (now - self._started_s) / duration))
        width = self._start_width + distance * progress**2 * (3.0 - 2.0 * progress)
        speed = distance / duration * 6.0 * progress * (1.0 - progress)
        return width, speed

    def _set_target_width(self, width):
        if width != self._target_width:
            now = self._clock_fn()
            self._start_width, _ = self._estimate(now)
            self._target_width = width
            self._started_s = now

    def read_state(self) -> tuple[float, float]:
        return self._estimate(self._clock_fn())


class JakaTioModbusGripper(_EstimatedGripper):
    """Control a DH or Jodell gripper through JAKA wrist I/O.

    Power and register setup run on the first command, after the shared RC
    client has logged in. Configure the wrist channel for raw RS485 and
    match the gripper's serial settings (115200 8N1 for PGI and AG).
    Optional startup delays accommodate device boot and initialization.

    For presets with feedback registers, read_callback(channel, request)
    exchanges a complete RTU request for the raw response. It may return
    None when a sample is unavailable, in which case read_state estimates
    the stroke from the last known width.
    """

    DEFAULT_PRESET = "dh_pgi_140_80"
    _DH_FEEDBACK_REGISTERS = dict(slave_id=1, init_reg=0x0100, init_val=1, force_reg=0x0101,
                                  speed_reg=0x0104, speed_val=60, pos_reg=0x0103,
                                  open_pos_val=1000, close_pos_val=0,
                                  read_state_reg=0x0201, read_pos_reg=0x0202)
    PRESETS = {
        "dh_pgi_140_80": dict(_DH_FEEDBACK_REGISTERS, force_val=80),
        "dh_ag_145": dict(_DH_FEEDBACK_REGISTERS, force_val=75),
        "dh_pge": dict(slave_id=1, init_reg=0x0100, init_val=1, force_reg=0x0101,
                       force_val=50, speed_reg=0x0104, speed_val=50, pos_reg=0x0103,
                       open_pos_val=1000, close_pos_val=0),
        "jodell_rg": dict(slave_id=9, init_reg=0x03E8, init_val=1, pos_reg=0x03E9,
                          open_pos_val=0, close_pos_val=255, force_reg=0x03EA,
                          force_val=50, speed_reg=0x03EB, speed_val=50),
    }
    PRESET_MAX_WIDTH_M = {"dh_pgi_140_80": 0.08, "dh_ag_145": 0.145,
                          "dh_pge": 0.08, "jodell_rg": 0.08}

    def __init__(self, rc_client, preset: str = DEFAULT_PRESET, *, chn_id: int = 0,
                 vout_enable: int = 1, vout_vol: int = 0, max_width_m: float | None = None,
                 stroke_time_s: float = 0.5, power_up_s: float = 0.0, init_wait_s: float = 0.0,
                 clock_fn=time.monotonic, sleep_fn=time.sleep, read_callback=None, **register_overrides):
        if preset not in self.PRESETS:
            raise ValueError(f"Unknown Modbus gripper preset {preset!r}")
        if max_width_m is None:
            max_width_m = self.PRESET_MAX_WIDTH_M[preset]
        super().__init__(max_width_m, stroke_time_s, clock_fn)
        self.preset = preset
        registers = self.PRESETS[preset]
        unknown = register_overrides.keys() - registers.keys()
        if unknown:
            raise TypeError(f"Unknown Modbus gripper settings: {', '.join(sorted(unknown))}")
        self._registers = registers | register_overrides
        self._slave_id = _bounded_int(self._registers.pop("slave_id"), "slave_id", 1, 247)
        for name, value in self._registers.items():
            self._registers[name] = _bounded_int(value, name, 0, 65535)
        self.rc_client = rc_client
        self.chn_id = _bounded_int(chn_id, "chn_id", 0, 1)
        self._vout_enable = _bounded_int(vout_enable, "vout_enable", 0, 1)
        self._vout_vol = _bounded_int(vout_vol, "vout_vol", 0, 1)
        self._power_up_s = _finite_scalar(power_up_s, "power_up_s", minimum=0, inclusive=True)
        self._init_wait_s = _finite_scalar(init_wait_s, "init_wait_s", minimum=0, inclusive=True)
        self._sleep_fn = sleep_fn
        self._read_callback = read_callback
        self._last_measurement = None
        self._initialized = False

    def _write(self, register, value):
        payload = struct.pack(">BBHH", self._slave_id, 0x06, register, value)
        _send_tio_frame(self.rc_client, self.chn_id, payload)

    def _initialize(self):
        power_method = ("set_tio_vout" if hasattr(self.rc_client, "set_tio_vout")
                        else "set_tio_vout_param")
        _sdk_call(self.rc_client, power_method, self._vout_enable, self._vout_vol)
        if self._power_up_s:
            self._sleep_fn(self._power_up_s)
        regs = self._registers
        self._write(regs["init_reg"], regs["init_val"])
        if self._init_wait_s:
            self._sleep_fn(self._init_wait_s)
        self._write(regs["force_reg"], regs["force_val"])
        self._write(regs["speed_reg"], regs["speed_val"])
        self._initialized = True

    def command(self, action_scalar: float) -> None:
        closure = _closure_fraction(action_scalar)
        if not self._initialized:
            self._initialize()
        regs = self._registers
        target = round(regs["open_pos_val"] + closure * (regs["close_pos_val"] - regs["open_pos_val"]))
        self._write(regs["pos_reg"], target)
        self._set_target_width(self.max_width_m * (1.0 - closure))

    def _read_register(self, name):
        register = self._registers.get(name)
        if self._read_callback is None or register is None:
            return None
        request = build_modbus_read_frame(self._slave_id, register)
        response = self._read_callback(self.chn_id, request)
        if response is None:
            return None
        return parse_modbus_read_response(response, self._slave_id)[0]

    def read_grasp_state(self) -> int | None:
        """Read the DH grasp status code when feedback is available."""
        return self._read_register("read_state_reg")

    def read_position_ticks(self) -> int | None:
        """Read the measured DH position in ticks (0 closed, 1000 open)."""
        ticks = self._read_register("read_pos_reg")
        if ticks is None:
            return None
        return _bounded_int(ticks, "position feedback", 0, 1000)

    def read_state(self) -> tuple[float, float]:
        ticks = self.read_position_ticks()
        if ticks is None:
            return super().read_state()

        width = self.max_width_m * (ticks / 1000.0)
        now = self._clock_fn()
        speed = 0.0
        if self._last_measurement is not None:
            previous_time, previous_width = self._last_measurement
            if now > previous_time:
                speed = (width - previous_width) / (now - previous_time)
        self._last_measurement = (now, width)
        self._start_width = width
        self._started_s = now
        return width, speed


class JakaTioDigitalGripper(_EstimatedGripper):
    """Switch a single- or dual-output valve and track its estimated stroke."""

    def __init__(self, rc_client, pin_close: int = 0, *, pin_open: int | None = None,
                 io_type: int = 1, max_width_m: float = 0.08, stroke_time_s: float = 0.5,
                 clock_fn=time.monotonic):
        super().__init__(max_width_m, stroke_time_s, clock_fn)
        if pin_open is not None and pin_open == pin_close:
            raise ValueError("pin_open and pin_close must be distinct")
        self.rc_client = rc_client
        self.pin_close = pin_close
        self.pin_open = pin_open
        self.io_type = io_type
        self._closing = None

    def command(self, action_scalar: float) -> None:
        closing = _closure_fraction(action_scalar) >= 0.5
        if closing == self._closing:
            return
        self._closing = None  # Retry both outputs after a partial command failure.
        if self.pin_open is None:
            _sdk_call(self.rc_client, "set_digital_output", self.io_type, self.pin_close, int(closing))
        else:
            active, inactive = ((self.pin_close, self.pin_open) if closing
                                else (self.pin_open, self.pin_close))
            _sdk_call(self.rc_client, "set_digital_output", self.io_type, inactive, 0)
            _sdk_call(self.rc_client, "set_digital_output", self.io_type, active, 1)
        self._closing = closing
        self._set_target_width(0.0 if closing else self.max_width_m)


class BrainCoRevo2Gripper(_EstimatedGripper):
    """Interpolate six normalized motor positions for a four-finger hook.

    Positions are ordered thumb flex, thumb auxiliary, index, middle, ring,
    little. A callback receives the six positions, or a JAKA client sends
    the Revo 2 normalized position/time block over RTU. The hand must be
    calibrated and configured for normalized positions.
    """

    def __init__(self, rc_client=None, *, send_callback=None,
                 open_posture: Sequence[int] = (0, 0, 0, 0, 0, 0),
                 hook_posture: Sequence[int] = (0, 0, 750, 750, 750, 750),
                 chn_id: int = 0, slave_id: int = 127, position_reg: int = 1010,
                 max_width_m: float = 0.08, stroke_time_s: float = 0.5, clock_fn=time.monotonic):
        super().__init__(max_width_m, stroke_time_s, clock_fn)
        if send_callback is None and rc_client is None:
            raise ValueError("Provide send_callback or rc_client")
        self._open_posture = _finite_vector(open_posture, 6, "open_posture")
        self._hook_posture = _finite_vector(hook_posture, 6, "hook_posture")
        postures = np.concatenate((self._open_posture, self._hook_posture))
        if np.any((postures < 0) | (postures > 1000)):
            raise ValueError("Posture positions must be in [0, 1000]")
        self._send_callback = send_callback
        self.rc_client = rc_client
        self.chn_id = _bounded_int(chn_id, "chn_id", 0, 1)
        self._slave_id = _bounded_int(slave_id, "slave_id", 1, 247)
        self._position_reg = _bounded_int(position_reg, "position_reg", 0, 65535 - 11)
        self._stroke_ms = max(1, min(2000, round(1000 * self.stroke_time_s)))

    def command(self, action_scalar: float) -> None:
        closure = _closure_fraction(action_scalar)
        values = np.rint(self._open_posture + closure * (self._hook_posture - self._open_posture))
        posture = tuple(map(int, values))
        if self._send_callback is not None:
            self._send_callback(posture)
        else:
            registers = [word for position in posture for word in (position, self._stroke_ms)]
            header = struct.pack(">BBHHB", self._slave_id, 0x10, self._position_reg,
                                 len(registers), 2 * len(registers))
            _send_tio_frame(self.rc_client, self.chn_id, header + struct.pack(">12H", *registers))
        self._set_target_width(self.max_width_m * (1.0 - closure))


def _center_square(image):
    height, width = image.shape[:2]
    size = min(height, width)
    if size == 0:
        raise ValueError("Camera frame must have nonzero width and height")
    top, left = (height - size) // 2, (width - size) // 2
    return image[top:top + size, left:left + size]


def center_crop_resize_rgb(image) -> np.ndarray:
    """Center-crop RGB8 and resize to a contiguous 256-by-256 RGB image."""
    import cv2

    rgb = np.asarray(image, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB frame must have shape (H, W, 3)")
    square = _center_square(rgb)
    method = cv2.INTER_AREA if square.shape[0] > 256 else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(square, (256, 256), interpolation=method))


def center_crop_resize_depth(depth_m) -> np.ndarray:
    """Center-crop metric depth, keeping depth samples discrete on resize."""
    import cv2

    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError("Depth frame must have shape (H, W)")
    return np.ascontiguousarray(cv2.resize(_center_square(depth), (256, 256),
                                           interpolation=cv2.INTER_NEAREST))


class RealSenseWristStream:
    """Publish host-monotonic timestamps for RGB8 and optional aligned depth.

    An injected callback supplies (RGB, depth in metres) or (host timestamp,
    RGB, depth in metres). An injected pipeline without an SDK module
    supplies SDK-like framesets with depth already aligned when requested.
    """

    center_crop_resize_rgb = staticmethod(center_crop_resize_rgb)
    center_crop_resize_depth = staticmethod(center_crop_resize_depth)

    def __init__(self, sensor_buffer: TimestampedSensorBuffer | None = None, *,
                 enable_depth: bool = False, width: int = 640, height: int = 480,
                 fps: int = 30, serial_number: str | None = None, pipeline=None,
                 rs_module=None, frame_callback=None, clock_fn=time.monotonic):
        self.sensor_buffer = (TimestampedSensorBuffer(require_fixed_rgb=False)
                              if sensor_buffer is None else sensor_buffer)
        self.enable_depth = enable_depth
        self.width = _bounded_int(width, "width", 1, 65535)
        self.height = _bounded_int(height, "height", 1, 65535)
        self.fps = _bounded_int(fps, "fps", 1, 65535)
        self.serial_number = serial_number
        self.device_name = None
        self._pipeline = pipeline
        self._rs = rs_module
        self._frame_callback = frame_callback
        self._clock_fn = clock_fn
        self._align = None
        self._pipeline_started = False
        self._capture_lock = Lock()
        self._stop_event = Event()
        self._frame_ready = Event()
        self._thread = None
        self._latest_frame = None
        self._error = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _start_pipeline(self):
        if self._pipeline_started:
            return
        if self._rs is None and self._pipeline is None:
            try:
                import pyrealsense2
            except ImportError as exc:
                raise RuntimeError("Install pyrealsense2 to use the wrist camera") from exc
            self._rs = pyrealsense2
        if self._rs is None:
            self._pipeline.start()
        else:
            rs = self._rs
            devices = list(rs.context().query_devices())
            if self.serial_number is not None:
                devices = [device for device in devices
                           if device.get_info(rs.camera_info.serial_number) == self.serial_number]
            if not devices:
                raise RuntimeError("No matching Intel RealSense device found")
            candidates = []
            for device in devices:
                name = device.get_info(rs.camera_info.name)
                key = getattr(rs.camera_info, "product_line", None)
                supports = getattr(device, "supports", lambda _: True)
                product = device.get_info(key) if key is not None and supports(key) else ""
                candidates.append((device, name, product.upper()))
            # Prefer an RGB depth camera when several RealSense devices are connected.
            device, name, product = next(
                (item for item in candidates if any(model in item[1].upper() for model in ("L515", "D455"))),
                candidates[0],
            )
            if "T265" in name.upper() or "T265" in product:
                raise RuntimeError(_T265_ERROR)
            config = rs.config()
            config.enable_device(device.get_info(rs.camera_info.serial_number))
            config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
            if self.enable_depth:
                config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
                self._align = rs.align(rs.stream.color)
            if self._pipeline is None:
                self._pipeline = rs.pipeline()
            self._pipeline.start(config)
            self.device_name = name
        self._pipeline_started = True

    def capture_once(self) -> tuple[float, np.ndarray, np.ndarray | None]:
        """Capture, publish, and return one processed frame."""
        with self._capture_lock:
            if self._frame_callback is not None:
                frame = self._frame_callback()
                if len(frame) == 3:
                    timestamp, rgb, depth = frame
                else:
                    rgb, depth = frame
                    timestamp = self._clock_fn()
            else:
                self._start_pipeline()
                frames = self._pipeline.wait_for_frames(1000)
                timestamp = self._clock_fn()
                if self._align is not None:
                    frames = self._align.process(frames)
                color_frame = frames.get_color_frame()
                if not color_frame:
                    raise RuntimeError("RealSense frameset is missing RGB")
                rgb = np.asanyarray(color_frame.get_data())
                depth = None
                if self.enable_depth:
                    depth_frame = frames.get_depth_frame()
                    if not depth_frame:
                        raise RuntimeError("RealSense frameset is missing aligned depth")
                    depth = np.asarray(depth_frame.get_data(), dtype=np.float32) * depth_frame.get_units()

            if self.enable_depth and (depth is None or np.shape(depth) != np.shape(rgb)[:2]):
                raise ValueError("Expected depth aligned to the RGB frame")
            rgb_256 = center_crop_resize_rgb(rgb)
            depth_256 = center_crop_resize_depth(depth) if self.enable_depth else None
            self.sensor_buffer.push_wrist_rgb(timestamp, rgb_256, depth_256)
            self._latest_frame = (float(timestamp), rgb_256, depth_256)
            self._frame_ready.set()
            return self._latest_frame

    def _capture_loop(self):
        try:
            while not self._stop_event.is_set():
                self.capture_once()
                if self._frame_callback is not None:
                    self._stop_event.wait(1.0 / self.fps)
        except Exception as exc:
            self._error = exc
            self._frame_ready.set()

    def start(self) -> None:
        if self.running:
            return
        self._error = None
        self._latest_frame = None
        self._frame_ready.clear()
        self._stop_event.clear()
        if self._frame_callback is None:
            self._start_pipeline()
        self._thread = Thread(target=self._capture_loop, name="realsense-wrist", daemon=True)
        self._thread.start()

    def wait_for_frame(self, timeout_s: float = 5.0) -> tuple[float, np.ndarray, np.ndarray | None]:
        """Wait for the capture thread to publish or report an error."""
        if not self._frame_ready.wait(timeout_s):
            raise TimeoutError("Timed out waiting for a RealSense wrist frame")
        if self._error is not None:
            raise RuntimeError("RealSense wrist capture failed") from self._error
        return self._latest_frame

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                raise RuntimeError("RealSense wrist capture thread did not stop")
            self._thread = None
        with self._capture_lock:
            if self._pipeline_started:
                self._pipeline.stop()
                self._pipeline_started = False

    def close(self) -> None:
        self.stop()


class JakaZu5DoorAdapter(RealRobotAdapter):
    """Run guarded world-frame pose increments on the JAKA Zu 5 controller.

    Hardware publishes the final nine elements of the simulation's 21-D
    state. The direct constructor retains raw wrench readings unless the
    caller sets SafetyConfig.tool_mass_kg or enables taring.
    """

    @classmethod
    def from_sim_calibration(cls, *, base_offset_xyz, base_yaw_rad,
                             config: JakaConfig | None = None,
                             safety: SafetyConfig | None = None, **kwargs):
        """Connect using the six-axis model's base origin (m) and yaw (rad).

        Supply the calibrated base pose in door-world coordinates and a
        hardware-verified home in config. The active TCP must coincide with
        the simulated grip site. For a raw TCP-aligned wrench (+mg at rest),
        inherit the tool mass unless safety supplies a nonzero override.
        Set config.tool_mass_kg=0 for precompensated readings. Pass
        SafetyConfig(enable_admittance=True) to enable directional yielding.
        """
        cfg = replace(JakaConfig() if config is None else config,
                      base_offset_xyz=base_offset_xyz, base_yaw_rad=base_yaw_rad)
        if safety is None:
            safety = SafetyConfig(tool_mass_kg=cfg.tool_mass_kg)
        elif safety.tool_mass_kg == 0:
            safety = replace(safety, tool_mass_kg=cfg.tool_mass_kg)
        return cls(config=cfg, safety=safety, **kwargs)

    def __init__(self, config: JakaConfig | None = None, gripper: GripperDriver | None = None,
                 camera: RealSenseWristStream | None = None, rc_client=None, *,
                 sensor_buffer: TimestampedSensorBuffer | None = None,
                 safety: SafetyConfig | SafetyGuard | None = None, abort_on_trip: bool = True,
                 sleep_fn=time.sleep, clock_fn=time.monotonic):
        cfg = self.config = JakaConfig() if config is None else config
        if sensor_buffer is None:
            sensor_buffer = (TimestampedSensorBuffer(require_fixed_rgb=False)
                             if camera is None else camera.sensor_buffer)
        if camera is not None and camera.sensor_buffer is not sensor_buffer:
            if camera.running:
                raise ValueError("A running camera must already use the adapter's sensor buffer")
            camera.sensor_buffer = sensor_buffer
        super().__init__(sensor_buffer, safety=safety, control_hz=cfg.control_hz,
                         max_skew_s=cfg.max_skew_s, abort_on_trip=abort_on_trip,
                         sleep_fn=sleep_fn, clock_fn=clock_fn)
        self.gripper = gripper
        self.camera = camera
        self._base_transform = dict(base_yaw_rad=cfg.base_yaw_rad, base_offset_xyz=cfg.base_offset_xyz)
        self.rc_client = _new_rc_client(cfg.robot_ip) if rc_client is None else rc_client
        self._connected = False
        self._closed = False
        try:
            _sdk_call(self.rc_client, "login")
            self._connected = True
            if cfg.power_on_connect:
                _sdk_call(self.rc_client, "power_on")
            if cfg.enable_on_connect:
                _sdk_call(self.rc_client, "enable_robot")
        except (Exception, KeyboardInterrupt):
            self._disconnect()
            raise

    def _get_world_pose(self):
        tcp = _read_sdk_vector(self.rc_client, "get_tcp_position")
        return jaka_tcp_to_world_pose(tcp, **self._base_transform)

    def _read_wrist_wrench(self):
        """Read raw local N and N·m for a sensor aligned with the TCP axes."""
        client = self.rc_client
        if not callable(getattr(client, "get_torque_sensor_data", None)):
            return None
        if callable(getattr(client, "get_torque_sensor_mode", None)):
            if not _sdk_call(client, "get_torque_sensor_mode")[1]:
                return None
        # Type 2 leaves gravity and tare compensation to the HAL.
        error, status, wrench = _sdk_call(client, "get_torque_sensor_data", 2)[1]
        if error:
            raise RuntimeError(f"JAKA F/T sensor error {error}, status {status}")
        return _finite_vector(wrench, 6, "wrist_wrench")

    def _publish_robot_state(self):
        pos, quat = self._get_world_pose()
        stamp = self._clock_fn()
        aperture = ((self.config.max_width_m, 0.0) if self.gripper is None
                    else self.gripper.read_state())
        aperture = _finite_vector(aperture, 2, "gripper state")
        self.sensor_buffer.push_robot_state(stamp, np.concatenate((pos, quat, aperture)),
                                            wrist_wrench_6d=self._read_wrist_wrench())

    def _move_to_home(self) -> None:
        if self._closed:
            raise RuntimeError("JAKA adapter is closed")
        client = self.rc_client
        _sdk_call(client, "servo_move_enable", False)
        try:
            if self.gripper is not None:
                self.gripper.open()
            _sdk_call(client, "joint_move", list(map(float, self.config.home_joints_rad)),
                      0, True, float(self.config.joint_move_speed))
            _sdk_call(client, "servo_move_enable", True)
            if self.camera is not None:
                if not self.camera.running:
                    self.camera.start()
                self.camera.wait_for_frame()
            self._publish_robot_state()
        except (Exception, KeyboardInterrupt):
            _cleanup("Disable JAKA servo mode", _sdk_call, client, "servo_move_enable", False)
            raise

    def _dispatch(self, action):
        try:
            super()._dispatch(action)
        except (Exception, KeyboardInterrupt):
            self._plan_started_s = None
            _cleanup("Disable JAKA servo mode", _sdk_call, self.rc_client, "servo_move_enable", False)
            raise

    def _send_osc_delta(self, safe_action_7d: np.ndarray) -> None:
        cfg = self.config
        current_pos, current_quat = self._get_world_pose()
        translation = 0.05 * safe_action_7d[:3].astype(np.float64)
        current_rot = Rotation.from_quat(current_quat)
        target_rot = Rotation.from_rotvec(0.5 * safe_action_7d[3:6]) * current_rot

        if self.gripper is not None:
            self.gripper.command(float(safe_action_7d[6]))

        if cfg.interpolate_substeps:
            fractions = np.arange(1, cfg.servo_substeps + 1) / cfg.servo_substeps
            key_rots = Rotation.from_quat([current_quat, target_rot.as_quat()])
            quats = Slerp([0.0, 1.0], key_rots)(fractions).as_quat()
            for index, (fraction, quat) in enumerate(zip(fractions, quats)):
                if index:
                    self._sleep_fn(cfg.servo_step_s)
                tcp = world_pose_to_jaka_tcp(current_pos + fraction * translation, quat,
                                             **self._base_transform)
                _sdk_call(self.rc_client, "servo_p", tcp.tolist(), 0, 1)
        else:
            tcp = world_pose_to_jaka_tcp(current_pos + translation, target_rot.as_quat(),
                                         **self._base_transform)
            _sdk_call(self.rc_client, "servo_p", tcp.tolist(), 0, cfg.servo_substeps)
        self._publish_robot_state()

    def _disconnect(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._connected:
                _cleanup("Disable JAKA servo mode", _sdk_call, self.rc_client, "servo_move_enable", False)
            if self.camera is not None:
                _cleanup("Stop wrist camera", self.camera.stop)
            if self.gripper is not None:
                _cleanup("Close gripper", self.gripper.close)
        finally:
            if self._connected:
                self._connected = False
                _cleanup("Log out of JAKA", _sdk_call, self.rc_client, "logout")


@contextmanager
def _robot_connection(ip):
    client = _new_rc_client(ip)
    _sdk_call(client, "login")
    try:
        yield client
    finally:
        _sdk_call(client, "logout")


def _robot_diagnostics(client, config):
    joints = _read_sdk_vector(client, "get_joint_position")
    tcp = _read_sdk_vector(client, "get_tcp_position")
    position, quaternion = jaka_tcp_to_world_pose(tcp, base_yaw_rad=config.base_yaw_rad,
                                                   base_offset_xyz=config.base_offset_xyz)
    return dict(robot_ip=config.robot_ip, joint_position_rad=joints.tolist(),
                tcp_mm_rpy=tcp.tolist(), world_position_m=position.tolist(),
                world_quat_xyzw=quaternion.tolist())


def _check_camera(enable_depth, serial_number):
    stream = RealSenseWristStream(enable_depth=enable_depth, serial_number=serial_number)
    try:
        stream.start()
        stamp, rgb, depth = stream.wait_for_frame()
        report = dict(device=stream.device_name, time_s=stamp, rgb_shape=list(rgb.shape),
                      rgb_dtype=str(rgb.dtype), depth_enabled=depth is not None)
        if depth is not None:
            report.update(depth_shape=list(depth.shape), depth_dtype=str(depth.dtype))
        return report
    finally:
        stream.close()


def _teach_home(config, duration):
    with _robot_connection(config.robot_ip) as client:
        try:
            _sdk_call(client, "drag_mode_enable", True)
            deadline = time.monotonic() + duration
            while True:
                sample = _robot_diagnostics(client, config)
                sample["home_joints_rad"] = "home_joints_rad=" + repr(tuple(sample["joint_position_rad"]))
                print(json.dumps(sample), flush=True)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(remaining, 0.25))
        finally:
            _sdk_call(client, "drag_mode_enable", False)


def _check_gripper(ip, preset):
    with _robot_connection(ip) as client:
        gripper = JakaTioModbusGripper(client, preset, power_up_s=1.0, init_wait_s=1.0,
                                      clock_fn=time.monotonic, sleep_fn=time.sleep)
        gripper.open()
        time.sleep(1.0)
        try:
            gripper.command(1.0)
            time.sleep(1.0)
        except (Exception, KeyboardInterrupt):
            _cleanup("Reopen JAKA gripper", gripper.open)
            raise
        gripper.open()
        time.sleep(1.0)
        width, speed = gripper.read_state()
    return dict(mode="check-gripper", robot_ip=ip, preset=preset, status="completed",
                feedback="estimated", max_width_m=gripper.max_width_m, width_m=width, speed_m_s=speed)


def _dry_run(preset=JakaTioModbusGripper.DEFAULT_PRESET):
    class SyntheticRC:
        def __init__(self):
            self.tcp = [-100.0, 0.0, 1000.0, 0.0, 0.0, 0.0]
            self.servo_enabled = False
            self.servo_calls = 0
            self.modbus_frames = 0
            self.logged_in = False

        def login(self):
            self.logged_in = True
            return 0

        def logout(self):
            self.logged_in = False
            return 0

        def power_on(self):
            return 0

        def enable_robot(self):
            return 0

        def servo_move_enable(self, enable):
            self.servo_enabled = enable
            return (0,)

        def joint_move(self, joints, mode, blocking, speed):
            return 0

        def get_tcp_position(self):
            return 0, self.tcp[:]

        def servo_p(self, tcp, mode, steps):
            if not self.servo_enabled:
                return -1
            self.tcp = tcp
            self.servo_calls += 1
            return 0

        def set_tio_vout(self, enable, voltage):
            return 0

        def send_tio_rs485_command(self, channel, frame):
            if not self.logged_in or modbus_crc16(frame) != 0:
                return -1
            self.modbus_frames += 1
            return 0

    config = JakaConfig()
    client = SyntheticRC()
    buffer = TimestampedSensorBuffer(require_fixed_rgb=False)
    now = 0.0

    def clock():
        return now

    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb[:, 320:, 0] = 255
    camera = RealSenseWristStream(buffer, frame_callback=lambda: (rgb, None), clock_fn=clock)

    def sleep(duration):
        nonlocal now
        now += duration
        camera.capture_once()

    camera.capture_once()
    gripper = JakaTioModbusGripper(client, preset, clock_fn=clock)
    with MirrorDoorAdapter(JakaZu5DoorAdapter(
        config, gripper, rc_client=client, sensor_buffer=buffer,
        safety=MirrorDoorAdapter.mirror_safety_config(), sleep_fn=sleep, clock_fn=clock,
    )) as robot:
        obs = robot.reset()
        initial_x = float(obs["proprio"][0])
        action = np.array([0.02, 0., 0., 0., 0.02, 0., 1.], dtype=np.float32)
        for step in range(10):
            obs, done, status = robot.step(action)
            if done or status["safety"]["tripped"] or not np.allclose(status["executed_action"], action):
                raise RuntimeError(f"Synthetic control loop failed at step {step + 1}")
        expected_x = initial_x + 10 * 0.05 * float(action[0])
        expected_time = 10 / config.control_hz
        if (not obs["wrist_only"] or obs["pixels"][0, 0, 0] != 255
                or not np.isclose(obs["proprio"][0], expected_x) or not np.isclose(now, expected_time)
                or client.servo_calls != 10 * config.servo_substeps):
            raise RuntimeError("Synthetic pose, camera alignment, or timing check failed")
    if client.servo_enabled or client.logged_in:
        raise RuntimeError("Synthetic controller cleanup failed")
    return dict(mode="dry-run", preset=preset, steps=10, control_hz=config.control_hz, elapsed_s=now,
                servo_calls=client.servo_calls, modbus_frames=client.modbus_frames,
                wrist_only=obs["wrist_only"], rgb_shape=list(obs["pixels"].shape),
                proprio=obs["proprio"].tolist(), safety=status["safety"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true", help="Run a synthetic closed-loop self-test")
    modes.add_argument("--check-camera", action="store_true", help="Inspect a RealSense wrist frame")
    modes.add_argument("--check-robot", action="store_true", help="Read joint and TCP positions")
    modes.add_argument("--check-gripper", "--test-gripper", action="store_true",
                       help="Cycle a configured TIO gripper with the jaws clear (PGI/AG use 115200 8N1)")
    modes.add_argument("--teach-home", action="store_true", help="Read live positions on an enabled robot in drag mode")
    parser.add_argument("--ip", default=JakaConfig.robot_ip)
    parser.add_argument("--gripper-preset", choices=tuple(JakaTioModbusGripper.PRESETS),
                        default=JakaTioModbusGripper.DEFAULT_PRESET,
                        help="TIO gripper for --check-gripper or --dry-run (default: %(default)s)")
    parser.add_argument("--duration", type=float, default=10.0, help="Teach-home sampling duration in seconds")
    parser.add_argument("--enable-depth", action="store_true", help="Capture aligned depth for --check-camera")
    parser.add_argument("--serial", help="RealSense serial number for --check-camera")
    parser.add_argument("--base-yaw-rad", type=float, default=0.0)
    parser.add_argument("--base-offset-xyz", nargs=3, type=float, default=(0.0, 0.0, 0.0))
    args = parser.parse_args(argv)
    try:
        if args.dry_run:
            report = _dry_run(args.gripper_preset)
        elif args.check_camera:
            report = _check_camera(args.enable_depth, args.serial)
        else:
            config = JakaConfig(robot_ip=args.ip, base_yaw_rad=args.base_yaw_rad,
                                base_offset_xyz=args.base_offset_xyz)
            if args.teach_home:
                duration = _finite_scalar(args.duration, "duration", minimum=0, inclusive=True)
                _teach_home(config, duration)
                return 0
            if args.check_gripper:
                report = _check_gripper(config.robot_ip, args.gripper_preset)
            else:
                with _robot_connection(config.robot_ip) as client:
                    report = _robot_diagnostics(client, config)
        print(json.dumps(report), flush=True)
        return 0
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
