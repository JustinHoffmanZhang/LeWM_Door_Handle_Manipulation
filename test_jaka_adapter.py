"""JAKA hardware adapter and bring-up tests using injected SDKs and clocks."""

import io
import json
import struct
import subprocess
import sys
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
from scipy.spatial.transform import Rotation

from jaka_adapter import (
    BrainCoRevo2Gripper, GripperDriver, JakaConfig, JakaTioDigitalGripper, JakaTioModbusGripper,
    JakaZu5DoorAdapter, RealSenseWristStream, append_modbus_crc16, build_modbus_read_frame,
    center_crop_resize_depth, center_crop_resize_rgb, jaka_tcp_to_world_pose, main, modbus_crc16,
    parse_modbus_read_response, world_pose_to_jaka_tcp,
)
from robot_hal import SafetyConfig, TimestampedSensorBuffer


class ManualClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, duration):
        self.sleeps.append(duration)
        self.now += duration


def fake_rc(tcp=None):
    client = Mock(spec=[
        "login", "logout", "power_on", "enable_robot", "servo_move_enable", "joint_move",
        "get_joint_position", "get_tcp_position", "servo_p", "drag_mode_enable",
        "set_tio_vout", "send_tio_rs485_command", "set_digital_output",
    ])
    for name in client._mock_methods:
        getattr(client, name).return_value = (0,)
    client.login.return_value = 0
    client.enable_robot.return_value = 0
    client.logout.return_value = 0
    client.get_joint_position.return_value = (0, (0.0, 0.6, 1.1, 0.0, -0.25, 0.0))
    client.get_tcp_position.return_value = (
        0, [100.0, 90.0, 920.0, 0.12, 0.29, -0.21] if tcp is None else tcp,
    )

    def servo(target, mode, steps):
        client.get_tcp_position.return_value = (0, target)
        return 0

    client.servo_p.side_effect = servo
    return client


class JakaPoseTests(unittest.TestCase):
    def test_config_defaults_and_validation(self):
        config = JakaConfig()
        self.assertEqual(config.robot_ip, "10.5.5.100")
        self.assertEqual(config.home_joints_rad, (0., 0.52, 1.35, 0., -0.30, 0.))
        self.assertEqual((config.control_hz, config.servo_substeps, config.servo_step_s), (20., 6, 0.008))
        self.assertEqual(config.max_width_m, JakaTioModbusGripper.PRESET_MAX_WIDTH_M["dh_pgi_140_80"])
        self.assertEqual((config.max_width_m, config.tool_mass_kg, config.tcp_offset_z_m),
                         (.08, 1.16, .15))
        self.assertIsNone(config.wrist_camera_extrinsics)
        pose = [.03, -.04, .06, 0., 0., 0., 1.]
        calibrated = JakaConfig(wrist_camera_extrinsics=pose)
        self.assertEqual(calibrated.wrist_camera_extrinsics, tuple(pose))
        for kwargs, label in (
            (dict(home_joints_rad=(1., 2.)), "home_joints_rad"),
            (dict(home_joints_rad=(0., 0., 0., 0., 0., np.nan)), "home_joints_rad"),
            (dict(home_joints_rad=(1j,) * 6), "home_joints_rad"),
            (dict(joint_move_speed=0), "joint_move_speed"),
            (dict(control_hz=np.inf), "control_hz"),
            (dict(max_width_m=-1), "max_width_m"),
            (dict(tool_mass_kg=-1), "tool_mass_kg"),
            (dict(tcp_offset_z_m=np.nan), "tcp_offset_z_m"),
            (dict(wrist_camera_extrinsics=(0,) * 6), "wrist_camera_extrinsics"),
            (dict(wrist_camera_extrinsics=(0,) * 7), "wrist_camera_extrinsics"),
            (dict(wrist_camera_extrinsics=(np.inf, *pose[1:])), "wrist_camera_extrinsics"),
            (dict(servo_substeps=0), "servo_substeps"),
            (dict(servo_substeps=1.5), "servo_substeps"),
            (dict(servo_substeps=True), "servo_substeps"),
            (dict(servo_step_s=-0.01), "servo_step_s"),
            (dict(base_yaw_rad=np.nan), "base_yaw_rad"),
            (dict(base_yaw_rad=np.complex128(0.1j)), "base_yaw_rad"),
            (dict(base_offset_xyz=(0, 0)), "base_offset_xyz"),
            (dict(base_offset_xyz=(0, 0, np.inf)), "base_offset_xyz"),
            (dict(max_skew_s=-1), "max_skew_s"),
            (dict(interpolate_substeps=1), "interpolate_substeps"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, label):
                JakaConfig(**kwargs)
        self.assertEqual(JakaConfig(servo_substeps=np.int64(1), max_skew_s=0).servo_substeps, 1)

    def test_tcp_world_round_trip_and_rpy_convention(self):
        tcp = np.array([410., -160., 730., 0.4, -0.6, 0.9])
        for yaw, offset in ((0.0, (0.0, 0.0, 0.0)), (np.pi / 2, (0.2, 0.4, -0.1))):
            with self.subTest(yaw=yaw, offset=offset):
                transform = dict(base_yaw_rad=yaw, base_offset_xyz=offset)
                position, quat = jaka_tcp_to_world_pose(tcp, **transform)
                base = Rotation.from_euler("z", yaw)
                np.testing.assert_allclose(position, base.apply(tcp[:3] / 1000) + offset)
                self.assertAlmostEqual(np.linalg.norm(quat), 1.)
                expected = (base * Rotation.from_euler("z", tcp[5])
                            * Rotation.from_euler("y", tcp[4]) * Rotation.from_euler("x", tcp[3]))
                np.testing.assert_allclose(Rotation.from_quat(quat).as_matrix(), expected.as_matrix())
                restored = world_pose_to_jaka_tcp(position, -quat, **transform)
                self.assertEqual(restored.dtype, np.float64)
                np.testing.assert_allclose(restored, tcp, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "tcp_mm_rpy"):
            jaka_tcp_to_world_pose([0, 0, 0, 0, 0, np.inf])
        with self.assertRaisesRegex(ValueError, "quat_xyzw"):
            world_pose_to_jaka_tcp([0, 0, 0], [1, 2, 3])


class JakaAdapterTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock()
        self.buffer = TimestampedSensorBuffer(require_fixed_rgb=False)
        self.rgb = np.zeros((2, 3, 3), dtype=np.uint8)
        self.rc = fake_rc()
        self.gripper = Mock(spec=GripperDriver)
        self.gripper.read_state.return_value = (0.06, -0.01)
        self.buffer.push_wrist_rgb(0.0, self.rgb)

    def make_adapter(self, config=None, **kwargs):
        robot = JakaZu5DoorAdapter(config=config, rc_client=self.rc, gripper=self.gripper,
                                   sensor_buffer=self.buffer, sleep_fn=self.clock.sleep,
                                   clock_fn=self.clock, **kwargs)
        self.addCleanup(robot.close)
        return robot

    def test_connect_home_starts_camera_and_publishes_compact_state(self):
        config = JakaConfig(home_joints_rad=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6))
        camera = Mock(spec=RealSenseWristStream)
        camera.running = False
        camera.sensor_buffer = self.buffer

        def start_camera():
            camera.running = True

        camera.start.side_effect = start_camera
        calls = Mock()
        calls.attach_mock(self.rc, "rc")
        calls.attach_mock(self.gripper, "gripper")
        calls.attach_mock(camera, "camera")
        robot = self.make_adapter(config, camera=camera)
        obs = robot.reset()
        self.assertEqual(calls.mock_calls, [
            call.rc.login(), call.rc.power_on(), call.rc.enable_robot(),
            call.rc.servo_move_enable(False), call.gripper.open(),
            call.rc.joint_move(list(config.home_joints_rad), 0, True, config.joint_move_speed),
            call.rc.servo_move_enable(True), call.camera.start(), call.camera.wait_for_frame(),
            call.rc.get_tcp_position(), call.gripper.read_state(),
        ])
        self.assertTrue(obs["wrist_only"])
        pos, quat = jaka_tcp_to_world_pose(self.rc.get_tcp_position.return_value[1])
        np.testing.assert_allclose(obs["proprio"], np.r_[pos, quat, 0.06, -0.01])
        self.assertEqual(obs["proprio"].dtype, np.float32)
        robot.reset()
        camera.start.assert_called_once_with()
        robot.close()
        robot.close()
        self.assertEqual(calls.mock_calls[-4:], [
            call.rc.servo_move_enable(False), call.camera.stop(), call.gripper.close(), call.rc.logout(),
        ])
        self.rc.logout.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "adapter is closed"):
            robot.reset()

    def test_optional_raw_wrench_and_sensor_fault(self):
        self.rc.get_torque_sensor_mode = Mock(return_value=(0, 0))
        self.rc.get_torque_sensor_data = Mock(return_value=(0, (0, 1, [1, 2, 3, 4, 5, 6])))
        robot = self.make_adapter()
        np.testing.assert_array_equal(robot.reset()["wrist_wrench"], np.zeros(6))
        self.rc.get_torque_sensor_data.assert_not_called()
        self.rc.get_torque_sensor_mode.return_value = (0, 1)
        np.testing.assert_array_equal(robot.reset()["wrist_wrench"], np.arange(1, 7))
        self.rc.get_torque_sensor_data.assert_called_once_with(2)
        self.rc.get_torque_sensor_data.return_value = (0, (17, 0, [0] * 6))
        with self.assertRaisesRegex(RuntimeError, "sensor error 17"):
            robot.step(np.zeros(7))
        self.rc.servo_move_enable.assert_called_with(False)

    def test_sim_calibration_compensates_raw_wrench_and_yields_in_world_frame(self):
        cfg = JakaConfig(interpolate_substeps=False, wrist_camera_extrinsics=(0, .04, 0, 0, 0, 0, 1))
        safety = SafetyConfig(enable_admittance=True)
        self.rc.get_tcp_position.return_value = (0, [100, 0, 100, 0, 0, 0])
        raw = [26, 0, cfg.tool_mass_kg * 9.81, 0, 0, 0]
        self.rc.get_torque_sensor_data = Mock(return_value=(0, (0, 1, raw)))
        with JakaZu5DoorAdapter.from_sim_calibration(
            base_offset_xyz=(.4, 0, .9), base_yaw_rad=np.pi / 2, config=cfg,
            safety=safety, rc_client=self.rc, sensor_buffer=self.buffer,
            sleep_fn=self.clock.sleep, clock_fn=self.clock,
        ) as robot:
            obs = robot.reset()
            self.assertEqual(robot.config.wrist_camera_extrinsics, cfg.wrist_camera_extrinsics)
            self.assertEqual(robot.guard.config.tool_mass_kg, 1.16)
            self.assertEqual(safety.tool_mass_kg, 0.)
            self.assertEqual(cfg.base_offset_xyz, (0., 0., 0.))
            np.testing.assert_allclose(obs["proprio"][:3], [.4, .1, 1.])
            np.testing.assert_allclose(obs["wrist_wrench"], [26, 0, 0, 0, 0, 0], atol=1e-6)
            np.testing.assert_allclose(robot.guard.force_push_world, [0, 26, 0], atol=1e-6)
            _, done, status = robot.step([.2, .5, 0, 0, 0, 0, 1])
            self.assertFalse(done, status)
            np.testing.assert_allclose(status["executed_action"], [.2, .3, 0, 0, 0, 0, 1], atol=1e-6)
            np.testing.assert_allclose(self.rc.servo_p.call_args.args[0][:3], [115, -10, 100], atol=1e-5)

    def test_missing_sensor_is_not_gravity_compensated_as_a_measurement(self):
        with JakaZu5DoorAdapter.from_sim_calibration(
            base_offset_xyz=(0, 0, 0), base_yaw_rad=0, rc_client=self.rc,
            safety=SafetyConfig(tool_mass_kg=1.3, enable_admittance=True, tare_wrench=True),
            sensor_buffer=self.buffer, sleep_fn=self.clock.sleep, clock_fn=self.clock,
        ) as robot:
            self.assertEqual(robot.guard.config.tool_mass_kg, 1.3)
            obs = robot.reset()
            np.testing.assert_array_equal(obs["wrist_wrench"], np.zeros(6))
            np.testing.assert_array_equal(robot.guard.wrench_bias, np.zeros(6))
            self.assertIsNone(robot.guard.force_push_world)

    def test_lazy_sdk_construction_and_disabled_power_enable(self):
        fake_sdk = SimpleNamespace(RC=Mock(return_value=self.rc))
        config = JakaConfig(robot_ip="192.168.0.30", power_on_connect=False, enable_on_connect=False)
        with patch.dict(sys.modules, jkrc=fake_sdk):
            with JakaZu5DoorAdapter(config) as robot:
                self.assertFalse(robot.sensor_buffer.require_fixed_rgb)
        fake_sdk.RC.assert_called_once_with(config.robot_ip)
        self.rc.login.assert_called_once_with()
        self.rc.power_on.assert_not_called()
        self.rc.enable_robot.assert_not_called()
        self.rc.logout.assert_called_once_with()

    def test_linear_slerp_substeps_and_20hz_pacing_with_base_transform(self):
        config = JakaConfig(base_yaw_rad=0.7, base_offset_xyz=(0.05, -0.03, 0.09))
        transform = dict(base_yaw_rad=config.base_yaw_rad, base_offset_xyz=config.base_offset_xyz)
        robot = self.make_adapter(config)
        self.clock.now = 0.0
        robot.reset()
        position, quat = jaka_tcp_to_world_pose(self.rc.get_tcp_position.return_value[1], **transform)
        delta = np.array([0.4, -0.1, 0.2, 0.2, 0.3, -0.4, 0.8], dtype=np.float32)
        obs, done, status = robot.step(delta)
        self.assertFalse(done, status)
        np.testing.assert_array_equal(status["executed_action"], delta)
        self.assertEqual(self.rc.servo_p.call_count, 6)
        for index, command in enumerate(self.rc.servo_p.call_args_list, 1):
            tcp, mode, steps = command.args
            self.assertIsInstance(tcp, list)
            self.assertEqual((mode, steps), (0, 1))
            actual_pos, actual_quat = jaka_tcp_to_world_pose(tcp, **transform)
            fraction = index / 6
            np.testing.assert_allclose(actual_pos, position + fraction * 0.05 * delta[:3], atol=1e-8)
            expected = Rotation.from_rotvec(fraction * 0.5 * delta[3:6]) * Rotation.from_quat(quat)
            np.testing.assert_allclose(Rotation.from_quat(actual_quat).as_matrix(),
                                       expected.as_matrix(), atol=1e-8)
        np.testing.assert_allclose(self.clock.sleeps, [0.008] * 5 + [0.01])
        self.gripper.command.assert_called_once_with(float(delta[6]))
        np.testing.assert_allclose(obs["proprio"][:3], position + 0.05 * delta[:3], atol=1e-7)

    def test_single_call_delegates_substeps_to_controller(self):
        config = JakaConfig(interpolate_substeps=False, servo_substeps=4)
        robot = self.make_adapter(config)
        robot.reset()
        start = self.rc.get_tcp_position.return_value[1]
        obs, done, status = robot.step([0.2, 0., 0., 0., 0., 0., -1.])
        self.assertFalse(done, status)
        self.rc.servo_p.assert_called_once()
        tcp, mode, steps = self.rc.servo_p.call_args.args
        self.assertEqual((mode, steps), (0, 4))
        np.testing.assert_allclose(tcp, np.array(start) + [10, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(obs["proprio"][:3], [0.11, 0.09, 0.92])
        self.assertEqual(self.clock.sleeps, [0.05])

    def test_force_trip_holds_pose_and_gripper(self):
        robot = self.make_adapter(JakaConfig(interpolate_substeps=False))
        initial = robot.reset()
        robot.step([0, 0, 0, 0, 0, 0, 0.7])
        self.buffer.push_robot_state(self.clock(), initial["proprio"], [99, 0, 0, 0, 0, 0])
        start = self.rc.get_tcp_position.return_value[1]
        _, done, status = robot.step([1, 0, 0, 1, 0, 0, -1])
        self.assertTrue(done)
        self.assertEqual(status["safety"]["reason"], "force_limit")
        np.testing.assert_allclose(status["executed_action"], [0, 0, 0, 0, 0, 0, 0.7])
        np.testing.assert_allclose(self.rc.servo_p.call_args.args[0], start)
        self.gripper.command.assert_called_with(float(np.float32(0.7)))

    def test_connection_and_servo_faults_check_return_codes(self):
        self.rc.power_on.return_value = (17,)
        with self.assertRaisesRegex(RuntimeError, "power_on.*17"):
            self.make_adapter()
        self.rc.enable_robot.assert_not_called()
        self.rc.logout.assert_called_once_with()
        self.rc = fake_rc()
        robot = self.make_adapter()
        robot.reset()
        self.rc.servo_p.side_effect = None
        self.rc.servo_p.return_value = 23
        with self.assertRaisesRegex(RuntimeError, "servo_p.*23"):
            robot.step([0] * 7)
        self.rc.servo_move_enable.assert_called_with(False)
        with self.assertRaisesRegex(RuntimeError, "Reset the robot before stepping"):
            robot.step([0] * 7)

    def test_cleanup_continues_after_errors_and_is_idempotent(self):
        camera = Mock(spec=RealSenseWristStream)
        camera.sensor_buffer = self.buffer
        camera.stop.side_effect = RuntimeError("capture fault")
        self.gripper.close.side_effect = RuntimeError("gripper fault")
        robot = self.make_adapter(camera=camera)
        self.rc.servo_move_enable.return_value = (42,)
        with self.assertLogs("jaka_adapter", level="WARNING") as log:
            robot.close()
        self.assertEqual(len(log.records), 3)
        robot.close()
        camera.stop.assert_called_once_with()
        self.gripper.close.assert_called_once_with()
        self.rc.logout.assert_called_once_with()


class GripperTests(unittest.TestCase):
    def setUp(self):
        self.rc = fake_rc()
        self.clock = ManualClock()

    def test_modbus_crc16_known_vectors(self):
        self.assertEqual(modbus_crc16(b""), 0xFFFF)
        self.assertEqual(modbus_crc16(b"123456789"), 0x4B37)
        payload = [0x01, 0x03, 0x00, 0x00, 0x00, 0x0A]
        self.assertEqual(modbus_crc16(payload), 0xCDC5)
        self.assertEqual(append_modbus_crc16(payload), bytes.fromhex("01 03 00 00 00 0A C5 CD"))

    def assert_register_writes(self, channel, slave, registers):
        actual = [entry.args for entry in self.rc.send_tio_rs485_command.call_args_list]
        self.assertEqual(len(actual), len(registers))
        for (ch, frame), (register, value) in zip(actual, registers):
            self.assertEqual(ch, channel)
            packet = bytes(frame)
            self.assertEqual(modbus_crc16(packet), 0)
            self.assertEqual(struct.unpack(">BBHH", packet[:-2]), (slave, 0x06, register, value))

    def test_default_pgi_140_80_preset(self):
        gripper = JakaTioModbusGripper(self.rc, clock_fn=self.clock)
        self.assertEqual(gripper.preset, "dh_pgi_140_80")
        self.assertEqual(gripper.max_width_m, 0.08)
        self.assertEqual(gripper.read_state(), (0.08, 0.0))
        gripper.open()
        gripper.command(0.0)
        gripper.command(1.0)
        self.assert_register_writes(0, 1, [(0x0100, 1), (0x0101, 80), (0x0104, 60),
                                           (0x0103, 1000), (0x0103, 500), (0x0103, 0)])
        self.clock.sleep(0.25)
        self.assertAlmostEqual(gripper.read_state()[0], 0.04)
        self.assertLess(gripper.read_state()[1], 0.0)

    def test_ag_145_stroke_and_force(self):
        gripper = JakaTioModbusGripper(self.rc, "dh_ag_145", max_width_m=None)
        self.assertEqual(gripper.max_width_m, 0.145)
        self.assertEqual(gripper.read_state(), (0.145, 0.0))
        gripper.open()
        self.assert_register_writes(0, 1, [(0x0100, 1), (0x0101, 75), (0x0104, 60), (0x0103, 1000)])
        overridden = JakaTioModbusGripper(self.rc, "dh_ag_145", max_width_m=0.1)
        self.assertEqual(overridden.read_state(), (0.1, 0.0))

    def test_modbus_read_frame_and_response(self):
        self.assertEqual(build_modbus_read_frame(1, 0x0202), bytes.fromhex("01 03 02 02 00 01 24 72"))
        self.assertEqual(build_modbus_read_frame(1, 0, 10), bytes.fromhex("01 03 00 00 00 0A C5 CD"))
        response = bytes.fromhex("01 03 02 00 02 39 85")
        self.assertEqual(parse_modbus_read_response(list(response), 1), (2,))
        paired = append_modbus_crc16(bytes.fromhex("01 03 04 00 02 01 F4"))
        self.assertEqual(parse_modbus_read_response(paired, 1, 2), (2, 500))
        for frame, slave, error in (
            (response[:-1] + b"\x00", 1, "CRC"),
            (response, 2, "slave ID"),
            (response[:4], 1, "too short"),
            (append_modbus_crc16(bytes.fromhex("01 04 02 00 02")), 1, "function code"),
            (append_modbus_crc16(bytes.fromhex("01 03 04 00 02")), 1, "byte count"),
            (append_modbus_crc16(bytes.fromhex("01 83 02")), 1, "exception 0x02"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                parse_modbus_read_response(frame, slave)
        for args in ((0, 0, 1), (1, 0xFFFF, 2), (1, 0, 126)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                build_modbus_read_frame(*args)

    def test_modbus_feedback_updates_width_and_speed(self):
        replies = [1000, 2, 750, 500, None, 1001, 1000]
        read = Mock(side_effect=[None if value is None else append_modbus_crc16(
            struct.pack(">BBBH", 1, 0x03, 2, value)) for value in replies])
        gripper = JakaTioModbusGripper(self.rc, chn_id=1, clock_fn=self.clock, read_callback=read)
        gripper.command(1.0)

        self.assertEqual(gripper.read_state(), (0.08, 0.0))
        self.assertEqual(gripper.read_grasp_state(), 2)
        self.clock.sleep(0.25)
        np.testing.assert_allclose(gripper.read_state(), (0.06, -0.08))
        self.assertEqual(gripper.read_state(), (0.04, 0.0))
        self.clock.sleep(0.125)
        np.testing.assert_allclose(gripper.read_state(), (0.02, -0.24))
        with self.assertRaisesRegex(ValueError, "position feedback"):
            gripper.read_state()
        self.clock.sleep(0.125)
        np.testing.assert_allclose(gripper.read_state(), (0.08, 0.16))

        position_request = call(1, bytes.fromhex("01 03 02 02 00 01 24 72"))
        state_request = call(1, build_modbus_read_frame(1, 0x0201))
        self.assertEqual(read.call_args_list, [position_request, state_request] + [position_request] * 5)
        self.assertEqual(self.rc.send_tio_rs485_command.call_count, 4)

    def test_dh_and_jodell_modbus_presets(self):
        cases = [
            ("dh_pge", 1, [(0x0100, 1), (0x0101, 50), (0x0104, 50), (0x0103, 1000), (0x0103, 500), (0x0103, 0)]),
            ("jodell_rg", 9, [(0x03E8, 1), (0x03EA, 50), (0x03EB, 50), (0x03E9, 0), (0x03E9, 128), (0x03E9, 255)]),
        ]
        for preset, slave, registers in cases:
            with self.subTest(preset=preset):
                self.rc.reset_mock()
                self.clock.now = 0.0
                gripper = JakaTioModbusGripper(self.rc, preset, clock_fn=self.clock, stroke_time_s=1.0)
                self.rc.set_tio_vout.assert_not_called()
                gripper.open()
                gripper.command(0.0)
                self.clock.sleep(0.25)
                self.assertAlmostEqual(gripper.read_state()[0], 0.06)
                self.assertLess(gripper.read_state()[1], 0.0)
                gripper.command(1.0)
                self.clock.sleep(1.0)
                self.assertEqual(gripper.read_state(), (0.0, 0.0))
                self.rc.set_tio_vout.assert_called_once_with(1, 0)
                self.assert_register_writes(0, slave, registers)

    def test_modbus_custom_registers_and_bytes_to_list_fallback(self):
        attempts = []

        def sdk_send(channel, frame):
            if isinstance(frame, bytes):
                raise TypeError("Expected list")
            attempts.append((channel, frame))
            return 0

        self.rc.send_tio_rs485_command.side_effect = sdk_send
        gripper = JakaTioModbusGripper(self.rc, slave_id=17, chn_id=1, init_reg=11, init_val=3,
                                      force_reg=12, force_val=40, speed_reg=13, speed_val=60,
                                      pos_reg=14, open_pos_val=20, close_pos_val=100)
        gripper.command(0.5)
        self.rc.set_tio_vout.assert_called_once_with(1, 0)
        self.assertEqual(self.rc.send_tio_rs485_command.call_count, 8)
        for (channel, frame), (reg, val) in zip(attempts, [(11, 3), (12, 40), (13, 60), (14, 80)]):
            self.assertEqual(channel, 1)
            self.assertIsInstance(frame, list)
            self.assertEqual(bytes(frame), append_modbus_crc16(struct.pack(">BBHH", 17, 6, reg, val)))

    def test_published_sdk_tio_method_aliases(self):
        rc = Mock(spec=["set_tio_vout_param", "send_tio_rs_command"])
        rc.set_tio_vout_param.return_value = (0,)
        rc.send_tio_rs_command.return_value = (0,)
        JakaTioModbusGripper(rc).open()
        rc.set_tio_vout_param.assert_called_once_with(1, 0)
        rc.send_tio_rs_command.assert_called_with(
            0, bytearray(append_modbus_crc16(bytes.fromhex("01 06 01 03 03 E8"))),
        )

    def test_digital_outputs_and_smooth_stroke(self):
        gripper = JakaTioDigitalGripper(self.rc, pin_close=2, pin_open=3, stroke_time_s=1.0,
                                       clock_fn=self.clock)
        gripper.open()
        gripper.command(1.0)
        self.assertEqual(self.rc.set_digital_output.call_args_list,
                         [call(1, 2, 0), call(1, 3, 1), call(1, 3, 0), call(1, 2, 1)])
        self.assertEqual(gripper.read_state(), (0.08, 0.0))
        self.clock.sleep(0.25)
        width, speed = gripper.read_state()
        self.assertGreater(width, 0.04)
        self.assertLess(width, 0.08)
        self.assertLess(speed, 0.0)
        gripper.command(0.8)
        self.clock.sleep(0.25)
        self.assertAlmostEqual(gripper.read_state()[0], 0.04)
        self.assertAlmostEqual(gripper.read_state()[1], -0.12)
        self.assertEqual(self.rc.set_digital_output.call_count, 4)
        gripper.open()
        self.assertAlmostEqual(gripper.read_state()[0], 0.04)
        self.clock.sleep(0.25)
        self.assertGreater(gripper.read_state()[1], 0)
        self.clock.sleep(1.0)
        self.assertEqual(gripper.read_state(), (0.08, 0.0))

    def test_revo2_callback_and_modbus_hook_synergy(self):
        send = Mock()
        hand = BrainCoRevo2Gripper(send_callback=send, clock_fn=self.clock)
        hand.open()
        hand.command(0.0)
        self.clock.sleep(0.5)
        self.assertAlmostEqual(hand.read_state()[0], 0.04)
        hand.command(1.0)
        send.assert_has_calls([
            call((0, 0, 0, 0, 0, 0)), call((0, 0, 375, 375, 375, 375)),
            call((0, 0, 750, 750, 750, 750)),
        ])
        hand = BrainCoRevo2Gripper(self.rc, slave_id=126, chn_id=1, position_reg=1010)
        hand.command(1.0)
        channel, packet = self.rc.send_tio_rs485_command.call_args.args
        self.assertEqual(channel, 1)
        self.assertEqual(modbus_crc16(packet), 0)
        self.assertEqual(struct.unpack(">BBHHB", packet[:7]), (126, 0x10, 1010, 12, 24))
        self.assertEqual(struct.unpack(">12H", packet[7:-2]),
                         (0, 500, 0, 500, 750, 500, 750, 500, 750, 500, 750, 500))


def fake_realsense(name="Intel RealSense D455", product="D400"):
    info = SimpleNamespace(name="name", product_line="product", serial_number="serial")
    device = SimpleNamespace(get_info={"name": name, "product": product, "serial": "00003"}.__getitem__)
    config, pipeline, align = Mock(), Mock(), Mock()
    rgb = np.zeros((256, 384, 3), dtype=np.uint8)
    rgb[:, :64] = 12
    rgb[:, 64:192, 0] = 128
    rgb[:, 192:320, 2] = 200
    rgb[:, 320:] = 14
    raw_depth = np.full((256, 384), 2500, dtype=np.uint16)
    raw_depth[:, 64:192] = 1250
    frames = Mock()
    frames.get_color_frame.return_value.get_data.return_value = rgb
    frames.get_depth_frame.return_value.get_data.return_value = raw_depth
    frames.get_depth_frame.return_value.get_units.return_value = 0.001

    def wait_for_frames(timeout_ms):
        time.sleep(0.003)
        return frames

    pipeline.wait_for_frames.side_effect = wait_for_frames
    align.process.return_value = frames
    rs = SimpleNamespace(
        context=lambda: SimpleNamespace(query_devices=lambda: [device]),
        config=lambda: config, pipeline=lambda: pipeline, align=Mock(return_value=align),
        camera_info=info, stream=SimpleNamespace(color="color", depth="depth"),
        format=SimpleNamespace(rgb8="rgb8", z16="z16"),
    )
    return rs, config, pipeline, frames


class RealSenseTests(unittest.TestCase):
    def test_rejects_t265_by_name_or_product_line(self):
        for name, product in (("Tracking Camera T265", "Tracking"), ("RealSense", "T265")):
            with self.subTest(name=name, product=product):
                rs, _, pipeline, _ = fake_realsense(name, product)
                camera = RealSenseWristStream(rs_module=rs)
                with self.assertRaisesRegex(
                    RuntimeError, "^RealSense T265 has no RGB color sensor; mount L515 or D455 on the wrist$",
                ):
                    camera.start()
                pipeline.start.assert_not_called()
                camera.close()

    def test_background_color_depth_alignment_and_metric_crop(self):
        rs, config, pipeline, frames = fake_realsense()
        buffer = TimestampedSensorBuffer(require_fixed_rgb=False)
        camera = RealSenseWristStream(buffer, rs_module=rs, enable_depth=True, clock_fn=lambda: 9.0)
        try:
            camera.start()
            stamp, color, depth = camera.wait_for_frame()
            self.assertTrue(camera.running)
            camera.start()
            self.assertEqual(stamp, 9.0)
            self.assertEqual(camera.device_name, "Intel RealSense D455")
            buffer.push_robot_state(stamp, np.zeros(9))
            obs = buffer.latest_aligned(max_skew_s=0)
            np.testing.assert_array_equal(obs["pixels_wrist"], color)
            np.testing.assert_array_equal(obs["depth_m_wrist"], depth)
            np.testing.assert_array_equal(color[0, [0, 127, 128, 255]],
                                          [[128, 0, 0], [128, 0, 0], [0, 0, 200], [0, 0, 200]])
            np.testing.assert_allclose(depth[0, [0, 127, 128, 255]], [1.25, 1.25, 2.5, 2.5])
            self.assertEqual((color.shape, color.dtype), ((256, 256, 3), np.uint8))
            self.assertEqual((depth.shape, depth.dtype), ((256, 256), np.float32))
            self.assertTrue(color.flags.c_contiguous and depth.flags.c_contiguous)
            self.assertTrue(camera._thread.daemon)
        finally:
            camera.stop()
        camera.close()
        self.assertFalse(camera.running)
        config.enable_device.assert_called_once_with("00003")
        self.assertEqual(config.enable_stream.call_args_list, [
            call("color", 640, 480, "rgb8", 30), call("depth", 640, 480, "z16", 30),
        ])
        rs.align.assert_called_once_with("color")
        rs.align.return_value.process.assert_called_with(frames)
        pipeline.start.assert_called_once_with(config)
        pipeline.stop.assert_called_once_with()

    def test_callback_rgb_only_and_portrait_crop_resize(self):
        image = np.full((8, 4, 3), (10, 20, 30), dtype=np.uint8)
        image[:2] = image[-2:] = 0
        depth = np.ones((8, 4), dtype=np.float64)
        depth[:2] = depth[-2:] = 5.0
        expected_rgb = np.empty((256, 256, 3), dtype=np.uint8)
        expected_rgb[:] = (10, 20, 30)
        np.testing.assert_array_equal(center_crop_resize_rgb(image), expected_rgb)
        np.testing.assert_array_equal(center_crop_resize_depth(depth), np.ones((256, 256), dtype=np.float32))
        camera = RealSenseWristStream(frame_callback=lambda: (3.25, image, depth))
        stamp, rgb, missing = camera.capture_once()
        self.assertEqual(stamp, 3.25)
        np.testing.assert_array_equal(rgb, expected_rgb)
        self.assertIsNone(missing)
        camera.close()

    def test_injected_pipeline_without_sdk_config(self):
        _, _, pipeline, _ = fake_realsense()
        camera = RealSenseWristStream(pipeline=pipeline, enable_depth=True, clock_fn=lambda: 2.0)
        try:
            stamp, rgb, depth = camera.capture_once()
            self.assertEqual(stamp, 2.0)
            self.assertEqual(rgb.shape, (256, 256, 3))
            self.assertAlmostEqual(depth[0, 0], 1.25)
        finally:
            camera.close()
        pipeline.start.assert_called_once_with()
        pipeline.stop.assert_called_once_with()


class JakaCliTests(unittest.TestCase):
    def test_dry_run_is_a_complete_ten_step_self_test(self):
        script = Path(__file__).with_name("jaka_adapter.py")
        result = subprocess.run([sys.executable, "-B", str(script), "--dry-run"],
                                capture_output=True, text=True, timeout=15, check=True)
        report = json.loads(result.stdout)
        self.assertEqual(report["preset"], "dh_pgi_140_80")
        self.assertEqual(report["steps"], 10)
        self.assertEqual(report["servo_calls"], 60)
        self.assertEqual(report["modbus_frames"], 14)
        self.assertEqual(report["control_hz"], 20.0)
        self.assertAlmostEqual(report["elapsed_s"], 0.5)
        self.assertTrue(report["wrist_only"])
        self.assertFalse(report["safety"]["tripped"])

    def test_check_gripper_cycles_selected_preset_and_logs_out(self):
        for options, preset, width, force in (
            ([], "dh_pgi_140_80", 0.08, 80),
            (["--gripper-preset", "dh_ag_145"], "dh_ag_145", 0.145, 75),
        ):
            with self.subTest(preset=preset):
                rc = fake_rc()
                sdk = SimpleNamespace(RC=Mock(return_value=rc))
                clock = ManualClock()
                timer = SimpleNamespace(monotonic=clock, sleep=clock.sleep)
                output = io.StringIO()
                with patch.dict(sys.modules, jkrc=sdk), patch("jaka_adapter.time", timer), redirect_stdout(output):
                    code = main(["--check-gripper", "--ip", "192.168.1.10", *options])
                self.assertEqual(code, 0)
                sdk.RC.assert_called_once_with("192.168.1.10")
                registers = ((0x0100, 1), (0x0101, force), (0x0104, 60),
                             (0x0103, 1000), (0x0103, 0), (0x0103, 1000))
                writes = [call.send_tio_rs485_command(0, append_modbus_crc16(struct.pack(">BBHH", 1, 6, *reg)))
                          for reg in registers]
                self.assertEqual(rc.mock_calls, [call.login(), call.set_tio_vout(1, 0), *writes, call.logout()])
                self.assertEqual(clock.sleeps, [1.0] * 5)
                report = json.loads(output.getvalue())
                self.assertEqual(report, dict(mode="check-gripper", robot_ip="192.168.1.10", preset=preset,
                                              status="completed", feedback="estimated", max_width_m=width,
                                              width_m=width, speed_m_s=0.0))

    def test_check_gripper_reopens_after_interrupt_during_close(self):
        rc = fake_rc()
        sdk = SimpleNamespace(RC=Mock(return_value=rc))
        clock = ManualClock()

        def sleep(duration):
            clock.sleep(duration)
            if len(clock.sleeps) == 4:
                raise KeyboardInterrupt

        timer = SimpleNamespace(monotonic=clock, sleep=sleep)
        with patch.dict(sys.modules, jkrc=sdk), patch("jaka_adapter.time", timer):
            self.assertEqual(main(["--check-gripper"]), 130)
        self.assertEqual(rc.mock_calls[-2:], [
            call.send_tio_rs485_command(0, append_modbus_crc16(bytes.fromhex("01 06 01 03 03 E8"))),
            call.logout(),
        ])

    def test_check_camera_uses_lazy_sdk_and_cleans_up(self):
        rs, _, pipeline, _ = fake_realsense("Intel RealSense L515", "L500")
        output = io.StringIO()
        with patch.dict(sys.modules, pyrealsense2=rs), redirect_stdout(output):
            self.assertEqual(main(["--check-camera", "--serial", "00003", "--enable-depth"]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["device"], "Intel RealSense L515")
        self.assertEqual(report["rgb_shape"], [256, 256, 3])
        self.assertEqual(report["depth_shape"], [256, 256])
        pipeline.stop.assert_called_once_with()

    def test_check_robot_logs_out_and_reports_world_pose(self):
        rc = fake_rc(tcp=[300., 0., 1000., 0., 0., 0.])
        sdk = SimpleNamespace(RC=Mock(return_value=rc))
        output = io.StringIO()
        with patch.dict(sys.modules, jkrc=sdk), redirect_stdout(output):
            result = main(["--check-robot", "--ip", "192.168.1.10", "--base-yaw-rad", str(np.pi / 2),
                           "--base-offset-xyz", "0.1", "0", "0"])
        self.assertEqual(result, 0)
        sdk.RC.assert_called_once_with("192.168.1.10")
        self.assertEqual(rc.mock_calls, [call.login(), call.get_joint_position(), call.get_tcp_position(),
                                        call.logout()])
        report = json.loads(output.getvalue())
        np.testing.assert_allclose(report["world_position_m"], [0.1, 0.3, 1.0])
        np.testing.assert_allclose(report["world_quat_xyzw"], [0.0, 0.0, 2**-0.5, 2**-0.5])

    def test_teach_home_reports_copyable_joints_and_cleans_up_even_on_interrupt(self):
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                rc = fake_rc()
                sdk = SimpleNamespace(RC=Mock(return_value=rc))
                clock = ManualClock()
                output = io.StringIO()
                timer = Mock(monotonic=clock, sleep=Mock(side_effect=KeyboardInterrupt if interrupted
                                                       else clock.sleep))
                with patch.dict(sys.modules, jkrc=sdk), patch("jaka_adapter.time", timer), redirect_stdout(output):
                    code = main(["--teach-home", "--ip", "192.168.1.10", "--duration", "0.4"])
                self.assertEqual(code, 130 if interrupted else 0)
                self.assertEqual(rc.drag_mode_enable.call_args_list, [call(True), call(False)])
                self.assertEqual(rc.mock_calls[-1], call.logout())
                reports = [json.loads(line) for line in output.getvalue().splitlines()]
                self.assertEqual(len(reports), 1 if interrupted else 3)
                self.assertEqual(reports[0]["home_joints_rad"],
                                 "home_joints_rad=(0.0, 0.6, 1.1, 0.0, -0.25, 0.0)")
                self.assertEqual(len(reports[0]["tcp_mm_rpy"]), 6)


if __name__ == "__main__":
    unittest.main()
