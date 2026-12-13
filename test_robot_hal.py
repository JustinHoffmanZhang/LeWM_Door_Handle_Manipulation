"""Unit and live MuJoCo integration tests for the door robot HAL."""

import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import numpy as np

from robot_hal import RealRobotAdapter, SafetyConfig, SafetyGuard, SimDoorAdapter, TimestampedSensorBuffer


def proprio_at(xyz=(0.0, 0.0, 1.0)):
    proprio = np.zeros(23, dtype=np.float32)
    proprio[14:17] = xyz
    return proprio


class SafetyGuardTests(unittest.TestCase):
    def test_invalid_config(self):
        for kwargs in (
            {"eef_min_xyz": (0.0, 0.0)},
            {"eef_max_xyz": (0.0, 0.0, 0.78)},
            {"eef_max_xyz": (np.inf, 0.45, 1.45)},
            {"max_trans_norm": 0},
            {"max_rot_norm": -1},
            {"max_action_delta": np.nan},
            {"max_force_n": 0},
            {"max_torque_nm": -1},
            {"deadline_ms": np.inf},
            {"tare_wrench": "yes"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SafetyConfig(**kwargs)

    def test_workspace_pushback_and_boundary_zeroing(self):
        guard = SafetyGuard()
        for axis in range(3):
            for bounds, inward in ((guard.config.eef_min_xyz, 1), (guard.config.eef_max_xyz, -1)):
                for outside, raw, expected in ((0.0, -0.8, 0.0), (0.0, 0.4, 0.4),
                                               (0.02, -0.8, 0.4), (0.1, 0.4, 1.0),
                                               (0.02, 0.8, 0.8)):
                    with self.subTest(axis=axis, inward=inward, outside=outside, raw=raw):
                        proprio = proprio_at()
                        proprio[14 + axis] = bounds[axis] - outside * inward
                        current = {"proprio": proprio}
                        guard.reset({"proprio": proprio_at()})
                        command = np.zeros(7)
                        command[axis] = raw * inward
                        safe = guard.filter_action(command, current)
                        self.assertAlmostEqual(safe[axis], expected * inward, places=5)

    def test_boundary_reapplied_after_slew_using_latest_position(self):
        guard = SafetyGuard(SafetyConfig(max_action_delta=0.1))
        for bounds, inward in ((guard.config.eef_min_xyz, 1), (guard.config.eef_max_xyz, -1)):
            for outside, expected in ((0.0, 0.0), (0.025, 0.5)):
                with self.subTest(inward=inward, outside=outside):
                    guard.reset({"proprio": proprio_at()})
                    raw = [-inward, 0, 0, 0, 0, 0, 1]
                    self.assertEqual(guard.filter_action(raw)[0], -inward)
                    guard.process_observation({"proprio": proprio_at((bounds[0] - inward * outside, 0, 1))})
                    self.assertAlmostEqual(guard.filter_action(raw)[0], expected * inward, places=5)

    def test_compact_proprio_pushback_and_workspace_trips(self):
        guard = SafetyGuard()
        proprio = np.array([0, 0, 1, 0, 0, 0, 1, 0.03, 0], dtype=np.float64)
        obs = {"proprio": proprio}
        guard.reset(obs)
        self.assertEqual(guard.process_observation(obs)[1:], (False, None))
        proprio[0] = guard.config.eef_max_xyz[0] + 0.02
        self.assertEqual(guard.process_observation(obs)[1:], (True, "workspace_limit"))
        np.testing.assert_array_equal(guard.initial_eef_pos, [0, 0, 1])
        self.assertEqual(guard.eef_pos.dtype, np.float32)
        safe = guard.filter_action([0.8, 0, 0, 0, 0, 0, 1])
        np.testing.assert_allclose(safe, [-0.4, 0, 0, 0, 0, 0, 1], atol=1e-6)
        proprio[0] = np.nan
        self.assertEqual(guard.process_observation(obs)[1:], (True, "non_finite_eef_position"))
        self.assertEqual(guard.workspace_trips, 2)

    def test_invalid_proprio_shapes_trip_and_zero_translation(self):
        for shape in ((), (3,), (16,), (1, 9), (17, 3), (1, 23)):
            with self.subTest(shape=shape):
                guard = SafetyGuard()
                obs = {"proprio": np.zeros(shape)}
                self.assertEqual(guard.process_observation(obs)[1:], (True, "invalid_eef_position_shape"))
                safe = guard.filter_action([0.8, 0, 0, 0.3, 0, 0, 1])
                np.testing.assert_allclose(safe, [0, 0, 0, 0.3, 0, 0, 1])

    def test_slew_limit_and_gripper_exemption(self):
        guard = SafetyGuard()
        guard.filter_action([-0.5] * 6 + [-1.0])
        safe = guard.filter_action([0.5] * 6 + [1.0])
        np.testing.assert_allclose(safe, [0.15] * 6 + [1.0])
        self.assertEqual(safe.dtype, np.float32)
        self.assertEqual(safe.shape, (7,))
        self.assertEqual(guard.clamped_steps, 1)
        safe[:] = 0
        np.testing.assert_allclose(guard.last_action, [0.15] * 6 + [1.0])
        np.testing.assert_array_equal(guard.safe_hold_action(), [0] * 6 + [1.0])

    def test_component_clipping_and_smooth_norm_limits(self):
        guard = SafetyGuard(SafetyConfig(max_trans_norm=0.5, max_rot_norm=0.75, max_action_delta=2))
        raw = np.array([2.0, -0.5, 0, 0.75, 0, -1.0, -2.0])
        safe = guard.filter_action(raw)
        np.testing.assert_allclose(safe[:3], np.array([1.0, -0.5, 0]) * 0.5 / np.sqrt(1.25))
        np.testing.assert_allclose(safe[3:6], [0.45, 0, -0.6])
        self.assertEqual(safe[6], -1.0)
        self.assertEqual(raw[0], 2.0)
        self.assertEqual(guard.clamped_steps, 1)

    def test_slew_can_require_second_norm_clamp(self):
        guard = SafetyGuard(SafetyConfig(max_action_delta=0.2))
        guard.filter_action([0.8, 0.6, 0] * 2 + [-1])
        safe = guard.filter_action([1, 0, 0] * 2 + [-1])
        slew_limited = np.array([1, 0.4, 0] * 2)
        np.testing.assert_allclose(safe[:6], slew_limited / np.linalg.norm(slew_limited[:3]))

    def test_corner_pushback_preserves_norm_limit(self):
        guard = SafetyGuard()
        guard.reset({"proprio": proprio_at((-0.75, -0.75, 1.0))})
        safe = guard.filter_action([0] * 7)
        np.testing.assert_allclose(safe[:3], [1 / np.sqrt(2), 1 / np.sqrt(2), 0])

    def test_force_torque_and_non_finite_wrench_trips(self):
        guard = SafetyGuard()
        for wrench, expected in (
            ([30, 40, 0, 0, 0, 0], "force_limit"),
            ([0, 0, 0, 8, 10, 0], "torque_limit"),
            ([0, np.nan, 0, 0, 0, 0], "non_finite_wrist_wrench"),
            ([0, 0, 0, 0, np.inf, 0], "non_finite_wrist_wrench"),
        ):
            with self.subTest(wrench=wrench):
                raw = {"wrist_wrench": wrench}
                processed, tripped, reason = guard.process_observation(raw)
                self.assertTrue(tripped)
                self.assertEqual(reason, expected)
                self.assertIsNot(processed, raw)
                self.assertIs(processed["wrist_wrench"], wrench)
        self.assertEqual(guard.force_trips, 4)
        self.assertEqual(guard.process_observation({"wrist_wrench": [45, 0, 0, 12, 0, 0]})[1:],
                         (False, None))

    def test_workspace_trips_and_reset_copy(self):
        guard = SafetyGuard()
        initial = {"proprio": proprio_at()}
        guard.reset(initial)
        initial["proprio"][14:17] = np.nan
        np.testing.assert_array_equal(guard.initial_eef_pos, [0, 0, 1])
        np.testing.assert_array_equal(guard.eef_pos, [0, 0, 1])
        self.assertEqual(guard.eef_pos.dtype, np.float32)
        for xyz, expected in (((-0.66, 0, 1), "workspace_limit"),
                              ((0, 0.46, 1), "workspace_limit"),
                              ((0, 0, np.nan), "non_finite_eef_position")):
            with self.subTest(xyz=xyz):
                self.assertEqual(guard.process_observation({"proprio": proprio_at(xyz)})[1:],
                                 (True, expected))
        self.assertEqual(guard.workspace_trips, 3)
        boundary = {"proprio": proprio_at(guard.config.eef_min_xyz)}
        self.assertEqual(guard.process_observation(boundary)[1:], (False, None))
        simultaneous = {"proprio": proprio_at((10, 0, 1)), "wrist_wrench": [46, 0, 0, 0, 0, 0]}
        self.assertEqual(guard.process_observation(simultaneous)[1:],
                         (True, "force_limit+workspace_limit"))
        self.assertEqual((guard.workspace_trips, guard.force_trips), (4, 1))

    def test_wrench_tare_uses_copy_and_checks_residual(self):
        guard = SafetyGuard(SafetyConfig(tare_wrench=True))
        bias = np.array([60.0, 2, 0, 0, 13, 0])
        guard.reset({"wrist_wrench": bias})
        original = bias.copy()
        bias[:] = 0
        raw = {"wrist_wrench": original + [3, 4, 0, 0, 2, 0]}
        processed, tripped, reason = guard.process_observation(raw)
        np.testing.assert_array_equal(processed["wrist_wrench"], [3, 4, 0, 0, 2, 0])
        self.assertEqual(processed["wrist_wrench"].dtype, np.float32)
        self.assertFalse(tripped)
        self.assertIsNone(reason)
        self.assertEqual(raw["wrist_wrench"][0], 63)
        self.assertEqual(guard.process_observation({"wrist_wrench": original * 2})[1:],
                         (True, "force_limit"))
        guard.reset()
        np.testing.assert_array_equal(guard.wrench_bias, np.zeros(6, dtype=np.float32))

    def test_hold_telemetry_and_reset(self):
        guard = SafetyGuard()
        empty = {"mean_plan_ms": 0.0, "p95_plan_ms": 0.0, "max_plan_ms": 0.0,
                 "overruns": 0, "clamped_steps": 0, "force_trips": 0, "workspace_trips": 0}
        self.assertEqual(guard.summary(), empty)
        np.testing.assert_array_equal(guard.safe_hold_action(), [0] * 6 + [-1])
        guard.filter_action([0] * 6 + [2])
        guard.process_observation({"proprio": proprio_at((1, 0, 1)), "wrist_wrench": [50] * 6})
        for elapsed in (10, 50, 60, 80):
            guard.record_plan_time(elapsed)
        self.assertEqual(guard.plan_ms_history, [10.0, 50.0, 60.0, 80.0])
        self.assertEqual(guard.summary(), {"mean_plan_ms": 50, "p95_plan_ms": 77, "max_plan_ms": 80,
                                          "overruns": 2, "clamped_steps": 1, "force_trips": 1,
                                          "workspace_trips": 1})
        guard.reset()
        self.assertEqual(guard.summary(), empty)
        self.assertIsNone(guard.eef_pos)
        self.assertIsNone(guard.last_action)
        np.testing.assert_array_equal(guard.safe_hold_action(), [0] * 6 + [-1])

    def test_invalid_commands(self):
        guard = SafetyGuard()
        for action in ([0] * 6, [0] * 8, np.zeros((7, 1)), [0] * 6 + [np.nan],
                       [np.inf] * 7, np.full(7, complex(0, np.nan)), [object()] * 7):
            with self.subTest(action=action), self.assertRaises(ValueError):
                guard.filter_action(action)
        self.assertIsNone(guard.last_action)
        self.assertEqual(guard.clamped_steps, 0)


class TimestampedSensorBufferTests(unittest.TestCase):
    def test_compact_proprio_is_copied_and_aligned(self):
        buffer = TimestampedSensorBuffer()
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        buffer.push_fixed_rgb(0.99, frame)
        buffer.push_wrist_rgb(1.01, frame)
        proprio = np.arange(9, dtype=np.float64)
        buffer.push_robot_state(1.0, proprio)
        proprio.fill(0)
        for shape in ((8,), (24,), (1, 9)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "proprio must have shape"):
                buffer.push_robot_state(1.02, np.zeros(shape))
        aligned = buffer.latest_aligned()
        self.assertEqual(aligned["time_s"], 1.0)
        self.assertEqual(aligned["proprio"].dtype, np.float32)
        np.testing.assert_array_equal(aligned["proprio"], np.arange(9, dtype=np.float32))

    def test_selects_nearest_frames_for_newest_state_and_copies_data(self):
        buffer = TimestampedSensorBuffer()
        frame = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)[::-1]
        expected = frame.copy()
        depth = np.ones((2, 2), dtype=np.float64)
        proprio = proprio_at()
        buffer.push_fixed_rgb(1.98, frame, depth)
        buffer.push_fixed_rgb(2.07, frame + 10)
        buffer.push_wrist_rgb(1.95, frame + 20, depth + 1)
        buffer.push_wrist_rgb(2.01, frame + 30, depth + 2)
        buffer.push_robot_state(2, proprio, [1] * 6, [2] * 2, [3] * 6)
        buffer.push_robot_state(1.97, proprio_at((0.2, 0, 1)))
        frame.fill(0)
        depth.fill(0)
        proprio.fill(0)

        aligned = buffer.latest_aligned()
        self.assertIsInstance(aligned["time_s"], float)
        self.assertEqual(aligned["time_s"], 2.0)
        np.testing.assert_array_equal(aligned["pixels"], expected)
        np.testing.assert_array_equal(aligned["pixels_wrist"], expected + 30)
        np.testing.assert_array_equal(aligned["depth_m"], np.ones((2, 2)))
        np.testing.assert_array_equal(aligned["depth_m_wrist"], np.full((2, 2), 3))
        for key in ("pixels", "pixels_wrist"):
            self.assertEqual(aligned[key].dtype, np.uint8)
            self.assertTrue(aligned[key].flags.c_contiguous)
        for key, values in (("proprio", proprio_at()), ("wrist_wrench", [1] * 6),
                            ("fingerpad_normal_force", [2] * 2), ("wrist_imu", [3] * 6)):
            self.assertEqual(aligned[key].dtype, np.float32)
            np.testing.assert_array_equal(aligned[key], values)
        for key in ("depth_m", "depth_m_wrist"):
            self.assertEqual(aligned[key].dtype, np.float32)
        aligned["pixels"].fill(0)
        aligned["proprio"].fill(0)
        stable = buffer.latest_aligned()
        np.testing.assert_array_equal(stable["pixels"], expected)
        np.testing.assert_array_equal(stable["proprio"], proprio_at())

    def test_missing_streams_defaults_and_max_skew(self):
        buffer = TimestampedSensorBuffer()
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        with self.assertRaises(TimeoutError):
            buffer.latest_aligned()
        buffer.push_fixed_rgb(1.0, frame)
        buffer.push_wrist_rgb(1.0, frame)
        with self.assertRaises(TimeoutError):
            buffer.latest_aligned()
        buffer.push_robot_state(1.25, proprio_at())
        with self.assertRaisesRegex(ValueError, "fixed RGB"):
            buffer.latest_aligned()
        buffer.push_fixed_rgb(1.25, frame)
        with self.assertRaisesRegex(ValueError, "wrist RGB"):
            buffer.latest_aligned()
        with self.assertRaises(ValueError):
            buffer.latest_aligned(max_skew_s=-0.1)
        aligned = buffer.latest_aligned(max_skew_s=0.25)
        self.assertNotIn("depth_m", aligned)
        self.assertNotIn("depth_m_wrist", aligned)
        for key, size in (("wrist_wrench", 6), ("fingerpad_normal_force", 2), ("wrist_imu", 6)):
            np.testing.assert_array_equal(aligned[key], np.zeros(size, dtype=np.float32))

    def test_old_entries_are_evicted(self):
        buffer = TimestampedSensorBuffer(maxlen=1)
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        buffer.push_fixed_rgb(1, frame)
        buffer.push_fixed_rgb(2, frame)
        buffer.push_wrist_rgb(1, frame)
        buffer.push_robot_state(1, proprio_at())
        with self.assertRaises(ValueError):
            buffer.latest_aligned()
        buffer.push_robot_state(2, proprio_at())
        buffer.push_wrist_rgb(2, frame + 1)
        np.testing.assert_array_equal(buffer.latest_aligned(0)["pixels_wrist"], frame + 1)

    def test_concurrent_callbacks_and_reads(self):
        buffer = TimestampedSensorBuffer(maxlen=16)
        start = Barrier(4, timeout=5)

        def camera_frame(push, stamp):
            image = np.full((2, 2, 3), stamp, dtype=np.uint8)
            depth = np.full((2, 2), stamp, dtype=np.float32)
            push(stamp, image, depth)

        def state(stamp):
            buffer.push_robot_state(stamp, np.full(23, stamp), np.full(6, stamp))

        def write_frames(push):
            start.wait()
            for stamp in range(1, 100):
                camera_frame(push, stamp)

        def write_states():
            start.wait()
            for stamp in range(1, 100):
                state(stamp)

        def read():
            start.wait()
            previous = 0
            for _ in range(100):
                aligned = buffer.latest_aligned(max_skew_s=100)
                stamp = aligned["time_s"]
                self.assertGreaterEqual(stamp, previous)
                previous = stamp
                np.testing.assert_array_equal(aligned["proprio"], np.full(23, stamp))
                np.testing.assert_array_equal(aligned["wrist_wrench"], np.full(6, stamp))
                for suffix in ("", "_wrist"):
                    image = aligned["pixels" + suffix]
                    depth = aligned["depth_m" + suffix]
                    np.testing.assert_array_equal(depth, np.full((2, 2), image[0, 0, 0]))

        for push in (buffer.push_fixed_rgb, buffer.push_wrist_rgb):
            camera_frame(push, 0)
        state(0)
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(write_frames, buffer.push_fixed_rgb),
                       executor.submit(write_frames, buffer.push_wrist_rgb),
                       executor.submit(write_states), executor.submit(read)]
            for future in futures:
                future.result(timeout=10)
        self.assertEqual(buffer.latest_aligned(max_skew_s=0)["time_s"], 99)


class SimDoorAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if "MUJOCO_GL" not in os.environ:
            backend = patch.dict(os.environ, {"MUJOCO_GL": "egl"})
            backend.start()
            cls.addClassCleanup(backend.stop)

        from door_task import make_env
        from door_task.sensors import training_observation

        cls.env = make_env(camera_obs=True, training_sensors=True)
        cls.addClassCleanup(cls.env.close)
        cls.training_observation = staticmethod(training_observation)

    def test_step_requires_reset(self):
        adapter = SimDoorAdapter(env=self.env)
        with patch.object(self.env, "step") as env_step:
            with self.assertRaisesRegex(RuntimeError, "^Reset the environment before stepping$"):
                adapter.step(np.zeros(7))
        env_step.assert_not_called()
        self.assertIsNone(adapter.guard.last_action)

    def test_camera_lag_two_frames_keeps_live_proprio_and_wrench(self):
        adapter = SimDoorAdapter(env=self.env, camera_lag_steps=2, abort_on_trip=False)
        original_step = self.env.step
        initial = adapter.reset()
        raw_samples = [initial]

        def observe_live_step(action):
            result = original_step(action)
            raw_samples.append(self.training_observation(result[0]))
            return result

        with patch.object(self.env, "step", side_effect=observe_live_step):
            for step in range(1, 6):
                obs, done, _ = adapter.step([0.3, 0.1, 0.0, 0, 0, 0.2, -1])
                self.assertFalse(done)
                for key in ("pixels", "pixels_wrist", "depth_m", "depth_m_wrist"):
                    np.testing.assert_array_equal(obs[key], raw_samples[max(0, step - 2)][key])
                for key in ("proprio", "wrist_wrench"):
                    np.testing.assert_array_equal(obs[key], raw_samples[step][key])
                self.assertAlmostEqual(obs["time_s"], step / 20)
        self.assertFalse(np.array_equal(raw_samples[0]["pixels"], raw_samples[3]["pixels"]))
        self.assertFalse(np.array_equal(raw_samples[0]["pixels_wrist"], raw_samples[3]["pixels_wrist"]))
        self.assertFalse(np.allclose(raw_samples[3]["proprio"], raw_samples[5]["proprio"]))
        new_initial = adapter.reset()
        obs, _, _ = adapter.step(np.zeros(7))
        np.testing.assert_array_equal(obs["pixels"], new_initial["pixels"])

    def test_action_filtering_and_abort_status(self):
        guard = SafetyGuard(SafetyConfig(eef_min_xyz=(0.1, -0.65, 0.78), max_rot_norm=0.25))
        adapter = SimDoorAdapter(env=self.env, safety=guard, abort_on_trip=True)
        initial = adapter.reset()
        self.assertLess(initial["proprio"][14], guard.config.eef_min_xyz[0])
        with patch.object(self.env, "step", wraps=self.env.step) as live_step:
            _, done, status = adapter.step([-2, 0, 0, 1, 1, 1, 2])
        safe = status["executed_action"]
        self.assertGreater(safe[0], 0)
        self.assertAlmostEqual(np.linalg.norm(safe[3:6]), 0.25)
        self.assertEqual(safe[6], 1)
        np.testing.assert_array_equal(live_step.call_args.args[0], safe)
        self.assertIn("task_state", status)
        self.assertTrue(done)
        self.assertTrue(status["safety"]["tripped"])
        self.assertEqual(status["safety"]["reason"], "workspace_limit")
        self.assertEqual(status["safety"]["summary"]["clamped_steps"], 1)
        self.assertGreater(status["safety"]["summary"]["workspace_trips"], 0)


class DummyRealRobot(RealRobotAdapter):
    def __init__(self, sensor_buffer, **kwargs):
        super().__init__(sensor_buffer, **kwargs)
        self.homing_calls = 0
        self.disconnect_calls = 0
        self.commands = []
        self.command_times = []
        self.on_send = None
        self.bias = np.array([60, 2, 0, 0, 13, 0], dtype=np.float32)

    def publish(self, stamp, wrench=None, xyz=(0.0, 0.0, 1.0)):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        self.sensor_buffer.push_fixed_rgb(stamp, image)
        self.sensor_buffer.push_wrist_rgb(stamp, image)
        self.sensor_buffer.push_robot_state(stamp, proprio_at(xyz), self.bias if wrench is None else wrench)

    def _move_to_home(self):
        self.homing_calls += 1
        self.publish(float(self.homing_calls - 1))

    def _send_osc_delta(self, safe_action_7d):
        self.commands.append(safe_action_7d.copy())
        self.command_times.append(time.monotonic())
        if self.on_send is not None:
            callback, self.on_send = self.on_send, None
            callback()

    def _disconnect(self):
        self.disconnect_calls += 1


class RealRobotAdapterTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0

        def sleep(period_s):
            self.now += period_s

        self.sleep = self._start_patch(patch("robot_hal.time.sleep", side_effect=sleep))
        self._start_patch(patch("robot_hal.time.monotonic", side_effect=lambda: self.now))
        self.adapter = DummyRealRobot(TimestampedSensorBuffer(), safety=SafetyConfig(tare_wrench=True))

    def _start_patch(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def test_reset_tare_20hz_pacing_slew_and_latency(self):
        adapter = self.adapter
        with adapter as robot:
            initial = robot.reset()
            self.assertEqual(robot.homing_calls, 1)
            np.testing.assert_array_equal(initial["wrist_wrench"], np.zeros(6))
            self.now += 0.01
            _, done, status = robot.step([-0.4] * 6 + [-1])
            self.assertFalse(done)
            self.assertEqual(status["safety"]["summary"]["mean_plan_ms"], 10)
            self.assertAlmostEqual(self.now, 0.05)
            robot.publish(0.05, robot.bias + [5, 0, 0, 0, 2, 0])
            self.now += 0.02
            obs, done, status = robot.step([0.4] * 6 + [1])
            self.assertFalse(done)
            np.testing.assert_allclose(robot.command_times, [0.01, 0.07])
            self.assertAlmostEqual(self.now, 0.10)
            np.testing.assert_allclose(robot.commands[-1], [0.25] * 6 + [1])
            np.testing.assert_array_equal(obs["wrist_wrench"], [5, 0, 0, 0, 2, 0])
            self.assertEqual(status["safety"]["summary"]["clamped_steps"], 1)
            self.assertAlmostEqual(status["safety"]["summary"]["mean_plan_ms"], 15)
            self.now += 0.075
            _, done, status = robot.step([0.4] * 6 + [1])
            self.assertFalse(done)
            self.assertEqual(self.sleep.call_count, 2)
            self.assertEqual(status["safety"]["summary"]["overruns"], 1)
            self.assertAlmostEqual(status["safety"]["summary"]["max_plan_ms"], 75)
            self.assertAlmostEqual(robot.command_times[-1], 0.175)
            self.now += 0.01
            robot.step([0.4] * 6 + [1])
            self.assertAlmostEqual(robot.command_times[-1], 0.185)
            self.assertAlmostEqual(self.now, 0.225)
        self.assertEqual(adapter.disconnect_calls, 1)

    def test_preexisting_trip_sends_only_hold_and_latches_until_reset(self):
        adapter = self.adapter
        adapter.reset()
        adapter.step([0] * 6 + [1])
        adapter.publish(0.05, adapter.bias + [50, 0, 0, 0, 0, 0])
        obs, done, status = adapter.step([1, 0, 0, 0, 0, 0, -1])
        self.assertTrue(done)
        self.assertEqual(len(adapter.commands), 2)
        self.assertAlmostEqual(adapter.command_times[-1], 0.05)
        np.testing.assert_array_equal(adapter.commands[-1], [0] * 6 + [1])
        np.testing.assert_array_equal(status["executed_action"], adapter.commands[-1])
        self.assertTrue(status["safety"]["tripped"])
        self.assertEqual(status["safety"]["reason"], "force_limit")
        self.assertEqual(status["safety"]["summary"]["force_trips"], 1)
        self.assertEqual(obs["wrist_wrench"][0], 50)
        adapter.publish(0.1)
        self.assertTrue(adapter.step([1, 0, 0, 0, 0, 0, -1])[1])
        np.testing.assert_array_equal(adapter.commands[-1], [0] * 6 + [1])
        adapter.reset()
        self.assertFalse(adapter.step([1, 0, 0, 0, 0, 0, -1])[1])
        np.testing.assert_array_equal(adapter.commands[-1], [1, 0, 0, 0, 0, 0, -1])

    def test_trip_during_actuation_window_issues_immediate_hold(self):
        adapter = self.adapter
        adapter.reset()
        self.now += 0.01

        def finish_send():
            self.now += 0.005

        def publish_during_sleep(period_s):
            self.assertEqual(len(adapter.commands), 1)
            self.assertAlmostEqual(period_s, 0.035)
            self.now += period_s
            adapter.publish(self.now, adapter.bias + [0, 0, 0, 0, 0, 13])

        adapter.on_send = finish_send
        self.sleep.side_effect = publish_during_sleep
        obs, done, status = adapter.step([0.5, 0, 0, 0, 0, 0, 1])
        self.assertTrue(done)
        self.assertEqual(status["safety"]["reason"], "torque_limit")
        self.assertAlmostEqual(obs["time_s"], 0.05)
        self.assertEqual(obs["wrist_wrench"][5], 13)
        np.testing.assert_array_equal(adapter.commands, [[0.5, 0, 0, 0, 0, 0, 1], [0] * 6 + [1]])
        np.testing.assert_array_equal(status["executed_action"], adapter.commands[-1])
        np.testing.assert_allclose(adapter.command_times, [0.01, 0.05])

    def test_post_command_observation_can_match_new_camera_frame(self):
        adapter = self.adapter
        adapter.reset()
        pixels = np.ones((2, 2, 3), dtype=np.uint8)
        adapter.on_send = lambda: adapter.sensor_buffer.push_fixed_rgb(0.0, pixels)
        obs, done, _ = adapter.step(np.zeros(7))
        self.assertFalse(done)
        np.testing.assert_array_equal(obs["pixels"], pixels)
        np.testing.assert_array_equal(obs["wrist_wrench"], np.zeros(6))

    def test_nonaborting_trip_reports_status_and_dispatches(self):
        adapter = self.adapter
        adapter.abort_on_trip = False
        adapter.reset()
        adapter.publish(0.05, adapter.bias + [50, 0, 0, 0, 0, 0])
        _, done, status = adapter.step([0.5, 0, 0, 0, 0, 0, 1])
        self.assertFalse(done)
        self.assertTrue(status["safety"]["tripped"])
        self.assertEqual(status["safety"]["summary"]["force_trips"], 1)
        np.testing.assert_array_equal(adapter.commands, [[0.5, 0, 0, 0, 0, 0, 1]])

    def test_trip_counters_only_count_changed_safety_observations(self):
        adapter = self.adapter
        adapter.abort_on_trip = False
        adapter.reset()
        action = np.zeros(7)
        wrench = adapter.bias + [50, 0, 0, 0, 0, 0]

        adapter.on_send = lambda: adapter.publish(0.0, wrench)
        obs, done, status = adapter.step(action)
        self.assertFalse(done)
        self.assertEqual(status["safety"]["reason"], "force_limit")
        self.assertEqual(status["safety"]["summary"]["force_trips"], 1)
        obs["wrist_wrench"].fill(0)

        obs, _, status = adapter.step(action)
        self.assertEqual(status["safety"]["reason"], "force_limit")
        self.assertEqual(status["safety"]["summary"]["force_trips"], 1)
        np.testing.assert_array_equal(obs["wrist_wrench"], [50, 0, 0, 0, 0, 0])

        adapter.publish(0.1, wrench)
        _, _, status = adapter.step(action)
        self.assertEqual(status["safety"]["summary"]["force_trips"], 2)

        adapter.publish(0.1, wrench, xyz=(0.40, 0, 1))
        _, _, status = adapter.step([1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(status["safety"]["reason"], "force_limit+workspace_limit")
        self.assertEqual(status["safety"]["summary"]["force_trips"], 3)
        self.assertEqual(status["safety"]["summary"]["workspace_trips"], 1)
        self.assertLess(adapter.commands[-1][0], 0)

    def test_sensor_alignment_failure_holds_and_requires_reset(self):
        adapter = self.adapter
        adapter.reset()
        adapter.step([0] * 6 + [1])
        adapter.sensor_buffer.push_robot_state(10.0, proprio_at(), adapter.bias)
        with self.assertRaisesRegex(ValueError, "max_skew_s"):
            adapter.step([1, 0, 0, 0, 0, 0, -1])
        np.testing.assert_array_equal(adapter.commands[-1], [0] * 6 + [1])
        with self.assertRaisesRegex(RuntimeError, "Reset"):
            adapter.step(np.zeros(7))


if __name__ == "__main__":
    unittest.main()
