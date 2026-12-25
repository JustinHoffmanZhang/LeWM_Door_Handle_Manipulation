"""Unit and live MuJoCo integration tests for the door robot HAL."""

import os
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from robot_hal import (
    DoorRobotAdapter, MirrorDoorAdapter, RealRobotAdapter, SafetyConfig, SafetyGuard,
    SimDoorAdapter, TimestampedSensorBuffer, _wrist_rotation,
)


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
            {"enable_admittance": 1},
            {"admittance_gain_per_n": -1},
            {"admittance_rate_gain": -0.001},
            {"admittance_rate_horizon_s": np.inf},
            {"tool_mass_kg": np.nan},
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
        for shape in ((), (3,), (16,), (20,), (22,), (1, 9), (17, 3), (1, 23)):
            with self.subTest(shape=shape):
                guard = SafetyGuard()
                obs = {"proprio": np.zeros(shape)}
                self.assertIsNone(_wrist_rotation(np.ones(shape)))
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

    def test_common_pose_tail_gravity_admittance_and_hinge_side_workspace(self):
        rot = Rotation.from_euler("xyz", [0.5, -0.6, 0.7])
        tail = np.r_[0.40, -0.15, 1.1, rot.as_quat(), 0.08, -0.01]
        cfg = SafetyConfig(tool_mass_kg=1.16, enable_admittance=True)
        self.assertEqual(cfg.eef_min_xyz, (-0.65, -0.65, 0.78))
        self.assertEqual(cfg.eef_max_xyz, (0.55, 0.45, 1.45))
        local = rot.inv().apply([0., 26., 0.])
        wrench = np.r_[local + rot.inv().apply([0., 0., 1.16 * 9.81]),
                       rot.inv().apply([-8., 0., 0.])]
        for size in (9, 21, 23, 25):
            with self.subTest(size=size):
                guard = SafetyGuard(cfg)
                p = np.r_[np.arange(size - 9), tail]
                sample = dict(proprio=p, wrist_wrench=wrench)
                guard.reset(sample)
                np.testing.assert_allclose(guard.initial_eef_pos, tail[:3])
                np.testing.assert_allclose(_wrist_rotation(p), rot.as_matrix())
                obs, tripped, reason = guard.process_observation(sample)
                self.assertFalse(tripped, reason)
                np.testing.assert_allclose(obs["wrist_wrench"][:3], local, atol=1e-6)
                np.testing.assert_allclose(guard.force_push_world, [0, 26, 0], atol=1e-6)
                safe = guard.filter_action([.4, .5, 0, -.4, 0, .2, 1])
                np.testing.assert_allclose(safe, [.4, .3, 0, -.3, 0, .2, 1], atol=1e-6)
                p[-9] = .55
                self.assertFalse(guard.process_observation(sample)[1])
                self.assertEqual(guard.filter_action([1, 0, 0, 0, 0, 0, 1])[0], 0.)
                p[-9] = .56
                self.assertEqual(guard.process_observation(sample)[1:], (True, "workspace_limit"))

    def test_gravity_and_tare_follow_rotated_wrist(self):
        bias = np.array([2., -1., 3., .1, .2, .3])
        for size in (9, 21, 23):
            for tare in (True, False):
                guard = SafetyGuard(SafetyConfig(tool_mass_kg=.52, tare_wrench=tare))
                for i, angles in enumerate(([0, 0, 0], [90, 0, 0], [-35, 60, 45])):
                    rot = Rotation.from_euler("xyz", angles, degrees=True)
                    p = proprio_at()
                    p[17:21] = rot.as_quat()
                    push = np.array([0, 0, 43 if i else 0])
                    raw = np.r_[rot.inv().apply(push + [0, 0, .52 * 9.81]), np.zeros(3)]
                    sample = dict(proprio=p[-size:], wrist_wrench=raw + bias * tare)
                    if not i:
                        guard.reset(sample)
                    obs, tripped, _ = guard.process_observation(sample)
                    self.assertFalse(tripped)
                    np.testing.assert_allclose(guard.force_push_world, push, atol=1e-5)
                    np.testing.assert_allclose(obs["wrist_wrench"][:3], rot.inv().apply(push), atol=1e-5)

    def test_admittance_preserves_tangent_and_rotates_torque(self):
        guard = SafetyGuard(SafetyConfig(enable_admittance=True))
        p = proprio_at()
        p[17:21] = Rotation.from_euler("z", 90, degrees=True).as_quat()
        sample = dict(proprio=p, wrist_wrench=[26, 0, 0, 0, 8, 0])
        safe = guard.filter_action([.4, .5, 0, -.4, 0, .2, 1], sample)
        np.testing.assert_allclose(safe, [.4, .3, 0, -.3, 0, .2, 1], atol=1e-6)
        self.assertEqual(guard.summary()["admittance_steps"], 1)
        guard.reset()
        self.assertEqual(guard.summary()["admittance_steps"], 0)

    def test_rising_force_brakes_before_deadband_and_releases_on_fall(self):
        cfg = SafetyConfig(enable_admittance=True, max_action_delta=2)
        self.assertEqual((cfg.max_force_n, cfg.max_torque_nm), (45., 12.))
        self.assertEqual((cfg.admittance_rate_gain, cfg.admittance_rate_horizon_s), (.002, .05))
        guard = SafetyGuard(cfg)
        action = [.6, .3, 0, 0, 0, 0, 1]
        p = np.r_[np.zeros(12), 0, 0, 1, 0, 0, 0, 1, .08, 0]

        def sample(t, force):
            return dict(time_s=t, proprio=p, wrist_wrench=[force, 0, 0, 0, 0, 0])

        guard.reset(sample(0, 10))
        # 120 N/s predicts 22 N even though 16 N is below the 18 N deadband.
        self.assertFalse(guard.process_observation(sample(.05, 16))[1])
        np.testing.assert_allclose(guard.filter_action(action), [.36, .3, 0, 0, 0, 0, 1])
        np.testing.assert_allclose(guard.filter_action(action, sample(.10, 15)), action)
        np.testing.assert_allclose(guard.filter_action(action, sample(.15, 15)), action)
        self.assertEqual(guard.admittance_steps, 1)
        # A forecast above 45 N suppresses the push but never fabricates a trip.
        self.assertFalse(guard.process_observation(sample(.2, 32))[1])
        np.testing.assert_allclose(guard.filter_action(action), [0, .3, 0, 0, 0, 0, 1], atol=1e-7)
        self.assertEqual(guard.force_trips, 0)
        # Falling above the deadband still yields to measured force.
        self.assertAlmostEqual(guard.filter_action(action, sample(.25, 22))[0], .5)
        self.assertEqual(guard.process_observation(sample(.3, 46))[1:], (True, "force_limit"))

    def test_predicted_hard_contact_overrides_slew_without_commanding_retreat(self):
        guard = SafetyGuard(SafetyConfig(enable_admittance=True, max_action_delta=.1))
        p = np.r_[0, 0, 1, 0, 0, 0, 1, .08, 0]
        low = dict(proprio=p, wrist_wrench=[0, 0, 0, 0, 0, 0], time_s=0.)
        high = dict(proprio=p, wrist_wrench=[16, 0, 0, 0, 0, 0], time_s=.02)
        for x, expected in ((.8, 0.), (0., 0.), (-.2, -.2)):
            with self.subTest(x=x):
                guard.reset(low)
                action = [x, .3, 0, 0, 0, 0, -1]
                guard.filter_action(action)
                np.testing.assert_allclose(guard.filter_action(action, high),
                                           [expected, .3, 0, 0, 0, 0, -1])

    def test_rate_uses_sample_interval_and_clears_on_gaps_or_reset(self):
        guard = SafetyGuard(SafetyConfig(enable_admittance=True))
        p = np.r_[0, 0, 1, 0, 0, 0, 1, .08, 0]
        low = dict(proprio=p, wrist_wrench=[10, 0, 0, 0, 0, 0])
        high = dict(proprio=p, wrist_wrench=[16, 0, 0, 0, 0, 0])
        action = [.6, 0, 0, 0, 0, 0, 1]
        for dt in (.2, 0., -.05, np.nan):
            with self.subTest(dt=dt):
                guard.reset(dict(low, time_s=0))
                np.testing.assert_allclose(guard.filter_action(action, dict(high, time_s=dt)), action)
        guard.reset(low)
        self.assertAlmostEqual(guard.filter_action(action, high)[0], .36)
        guard.reset(low)
        guard.process_observation({"proprio": p})
        np.testing.assert_allclose(guard.filter_action(action, high), action)
        guard.reset(low)
        guard.reset()
        np.testing.assert_allclose(guard.filter_action(action, high), action)
        guard = SafetyGuard(SafetyConfig(enable_admittance=True, admittance_rate_gain=0))
        guard.reset(low)
        np.testing.assert_allclose(guard.filter_action(action, high), action)

    def test_hard_projection_overrides_slew_and_uses_latest_sample(self):
        guard = SafetyGuard(SafetyConfig(enable_admittance=True, max_action_delta=.1))
        p = proprio_at()
        p[20] = 1
        action = [.8, .3, 0, 0, 0, 0, -1]
        guard.filter_action(action)
        guard.process_observation(dict(proprio=p, wrist_wrench=[40, 0, 0, 0, 0, 0]))
        np.testing.assert_allclose(guard.filter_action(action), [0, .3, 0, 0, 0, 0, -1])
        self.assertLess(guard.filter_action([-.2, .3, 0, 0, 0, 0, -1])[0], 0)
        guard.reset()
        invalid = dict(proprio=proprio_at(), wrist_wrench=[40, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(guard.filter_action(action, invalid), action)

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
    def test_jaka_full_state_is_preserved(self):
        buffer = TimestampedSensorBuffer(require_fixed_rgb=False)
        buffer.push_wrist_rgb(1., np.zeros((2, 2, 3), dtype=np.uint8))
        buffer.push_robot_state(1., np.arange(21))
        np.testing.assert_array_equal(buffer.latest_aligned()["proprio"], np.arange(21))

    def test_wrist_only_pairs_newest_state_and_copies_both_views(self):
        rgb = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        depth = np.arange(8, dtype=np.float32).reshape(2, 4)
        for with_depth in (False, True):
            with self.subTest(with_depth=with_depth):
                buffer = TimestampedSensorBuffer(require_fixed_rgb=np.bool_(False))
                self.assertIs(buffer.require_fixed_rgb, False)
                buffer.push_robot_state(5.0, proprio_at())
                buffer.push_robot_state(4.0, proprio_at())
                buffer.push_wrist_rgb(5.02, rgb, depth if with_depth else None)
                buffer.push_wrist_rgb(5.07, rgb + 1)
                sample = buffer.latest_aligned(max_skew_s=0.03)
                self.assertEqual(sample["time_s"], 5.0)
                self.assertIs(sample["wrist_only"], True)
                np.testing.assert_array_equal(sample["pixels"], rgb)
                np.testing.assert_array_equal(sample["pixels_wrist"], rgb)
                sample["pixels"].fill(0)
                np.testing.assert_array_equal(sample["pixels_wrist"], rgb)
                if with_depth:
                    np.testing.assert_array_equal(sample["depth_m"], depth)
                    sample["depth_m"].fill(0)
                    np.testing.assert_array_equal(sample["depth_m_wrist"], depth)
                else:
                    self.assertNotIn("depth_m", sample)
                    self.assertNotIn("depth_m_wrist", sample)
                np.testing.assert_array_equal(buffer.latest_aligned()["pixels"], rgb)

    def test_wrist_only_missing_streams_and_skew_rejection(self):
        for value in (None, 0, 1, "false"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "must be a boolean"):
                TimestampedSensorBuffer(require_fixed_rgb=value)
        rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        for missing in ("robot", "wrist"):
            with self.subTest(missing=missing):
                buffer = TimestampedSensorBuffer(require_fixed_rgb=False)
                if missing == "robot":
                    buffer.push_wrist_rgb(1.0, rgb)
                else:
                    buffer.push_robot_state(1.0, proprio_at())
                with self.assertRaisesRegex(TimeoutError, "^Robot state and wrist RGB stream must have data$"):
                    buffer.latest_aligned()
        buffer.push_wrist_rgb(1.25, rgb)
        with self.assertRaisesRegex(ValueError, "^wrist RGB timestamp exceeds max_skew_s$"):
            buffer.latest_aligned(max_skew_s=0.2)
        self.assertTrue(buffer.latest_aligned(max_skew_s=0.25)["wrist_only"])

    def test_optional_fixed_stream_uses_normal_pairing_and_checks_its_skew(self):
        buffer = TimestampedSensorBuffer(require_fixed_rgb=False)
        wrist = np.full((2, 2, 3), 2, dtype=np.uint8)
        fixed = np.full_like(wrist, 1)
        buffer.push_robot_state(1.0, proprio_at())
        buffer.push_wrist_rgb(1.0, wrist, np.ones((2, 2)))
        buffer.push_fixed_rgb(0.75, fixed)
        with self.assertRaisesRegex(ValueError, "^fixed RGB timestamp exceeds max_skew_s$"):
            buffer.latest_aligned()
        buffer.push_fixed_rgb(1.01, fixed)
        sample = buffer.latest_aligned()
        np.testing.assert_array_equal(sample["pixels"], fixed)
        np.testing.assert_array_equal(sample["pixels_wrist"], wrist)
        self.assertNotIn("wrist_only", sample)
        self.assertNotIn("depth_m", sample)
        self.assertIn("depth_m_wrist", sample)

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

    def test_tool_mass_detection_is_opt_in_and_respects_overrides(self):
        self.assertEqual(SimDoorAdapter.default_tool_mass_kg(self.env), .52)
        self.assertEqual(SimDoorAdapter.default_tool_mass_kg(SimpleNamespace()), 0.)
        gripper = type("PGI14080Gripper", (), {})()
        arm = SimpleNamespace(gripper={"right": gripper})
        self.assertEqual(SimDoorAdapter.default_tool_mass_kg(SimpleNamespace(robots=[arm])), 1.16)
        env = SimpleNamespace(robots=[SimpleNamespace(name="JakaZu5")])
        cfg = SafetyConfig()
        self.assertEqual(SimDoorAdapter(env, cfg).guard.config.tool_mass_kg, 0.)
        robot = SimDoorAdapter(env, cfg, auto_tool_mass=True)
        self.assertEqual(robot.guard.config.tool_mass_kg, 1.16)
        self.assertEqual(cfg.tool_mass_kg, 0.)
        manual = SafetyConfig(tool_mass_kg=.7)
        self.assertEqual(SimDoorAdapter(env, manual, auto_tool_mass=True).guard.config.tool_mass_kg, .7)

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


class MirrorDoorAdapterTests(unittest.TestCase):
    def test_observation_reflection_and_involution(self):
        position = np.array([0.23, -0.11, 0.94], dtype=np.float32)
        quat = Rotation.from_euler("xyz", [0.4, -0.2, 0.6]).as_quat().astype(np.float32)
        compact = np.r_[position, quat, np.array([0.035, -0.02], dtype=np.float32)]
        rgb = np.arange(30, dtype=np.uint8).reshape(2, 5, 3)
        depth = np.arange(10, dtype=np.float32).reshape(2, 5)
        reflection = np.diag([-1, 1, 1])
        for proprio in (compact, np.r_[np.arange(1, 13, dtype=np.float32), compact],
                        np.r_[np.arange(1, 15, dtype=np.float32), compact]):
            with self.subTest(size=proprio.size):
                obs = dict(proprio=proprio, pixels=rgb, pixels_wrist=rgb + 1, depth_m=depth,
                           depth_m_wrist=depth + 1, wrist_wrench=np.arange(1, 7),
                           fingerpad_normal_force=np.array([4., 8.]), wrist_only=True)
                original = {key: value.copy() for key, value in obs.items() if isinstance(value, np.ndarray)}
                physical = Mock(spec=DoorRobotAdapter)
                physical.reset.return_value = obs
                mirror = MirrorDoorAdapter(physical)
                actual = mirror.reset()
                self.assertIsNot(actual, obs)
                self.assertIs(actual["wrist_only"], True)
                for key in ("pixels", "pixels_wrist", "depth_m", "depth_m_wrist"):
                    np.testing.assert_array_equal(actual[key], obs[key][:, ::-1])
                    self.assertTrue(actual[key].flags.c_contiguous)
                self.assertEqual(actual["proprio"].dtype, np.float32)
                np.testing.assert_array_equal(actual["proprio"][-9:-6], reflection @ position)
                np.testing.assert_allclose(
                    Rotation.from_quat(actual["proprio"][-6:-2]).as_matrix(),
                    reflection @ Rotation.from_quat(quat).as_matrix() @ reflection,
                )
                np.testing.assert_array_equal(actual["proprio"][-2:], compact[-2:])
                if proprio.size == 23:
                    signs = np.tile([-1, 1, -1, 1, -1, 1, -1], 2)
                    np.testing.assert_array_equal(actual["proprio"][:14], signs * proprio[:14])
                np.testing.assert_array_equal(actual["wrist_wrench"], [-1, 2, 3, 4, -5, -6])
                np.testing.assert_array_equal(actual["fingerpad_normal_force"], [8, 4])
                for key in ("fingerpad_normal_force", "wrist_wrench"):
                    self.assertEqual(actual[key].dtype, np.float32)
                    self.assertTrue(actual[key].flags.c_contiguous)
                twice = MirrorDoorAdapter(mirror).reset()
                for key, value in original.items():
                    np.testing.assert_array_equal(obs[key], value)
                    np.testing.assert_array_equal(twice[key], value)

    def test_step_reflects_action_and_preserves_inner_status(self):
        obs = {"pixels": None, "depth_m_wrist": None, "wrist_wrench": None}
        action = np.array([0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -1.0], dtype=np.float32)
        expected_physical = action * np.array([-1, 1, 1, 1, -1, -1, 1], dtype=np.float32)
        original_status = {"executed_action": expected_physical, "extra": "value"}
        physical = Mock(spec=DoorRobotAdapter)
        physical.step.return_value = obs, True, original_status
        adapter = MirrorDoorAdapter(physical)
        reflected_obs, done, status = adapter.step(action)
        self.assertEqual(reflected_obs, obs)
        self.assertTrue(done)
        self.assertEqual(status["extra"], "value")
        np.testing.assert_array_equal(physical.step.call_args.args[0], expected_physical)
        np.testing.assert_array_equal(status["executed_action"], action)
        self.assertEqual(status["executed_action"].dtype, np.float32)
        self.assertIs(original_status["executed_action"], expected_physical)
        self.assertFalse(adapter.paces_step)
        adapter.close()
        physical.close.assert_called_once_with()

    def test_rejects_invalid_actions_before_forwarding(self):
        physical = Mock(spec=DoorRobotAdapter)
        adapter = MirrorDoorAdapter(physical)
        for action in (None, [[0] * 7], [0] * 6, [float("nan")] * 7, [float("inf")] * 7,
                       [0j] * 7, ["0"] * 7, [[0], 1, 2, 3, 4, 5, 6]):
            with self.subTest(action=action), self.assertRaisesRegex(
                ValueError, r"^Expected a finite real action of shape \(7,\)$",
            ):
                adapter.step(action)
        physical.step.assert_not_called()

    def test_mirrored_safety_clamp_reports_canonical_action_and_pacing(self):
        config = SafetyConfig(eef_min_xyz=(-0.6, -0.4, 0.7), eef_max_xyz=(0.25, 0.3, 1.3),
                              max_trans_norm=0.4, max_rot_norm=0.3, max_action_delta=0.5,
                              max_force_n=35, max_torque_nm=8, deadline_ms=55, tare_wrench=True)
        mirrored = MirrorDoorAdapter.mirror_safety_config(config)
        self.assertEqual(mirrored.eef_min_xyz, (-0.25, -0.4, 0.7))
        self.assertEqual(mirrored.eef_max_xyz, (0.6, 0.3, 1.3))
        self.assertEqual(MirrorDoorAdapter.mirror_safety_config(mirrored), config)
        self.assertEqual(MirrorDoorAdapter.mirror_safety_config(),
                         MirrorDoorAdapter.mirror_safety_config(SafetyConfig()))

        physical = DummyRealRobot(TimestampedSensorBuffer(), safety=mirrored)
        adapter = MirrorDoorAdapter(physical)
        self.assertTrue(adapter.paces_step)
        self.assertTrue(MirrorDoorAdapter(adapter).paces_step)
        with patch("robot_hal.time.sleep"):
            adapter.reset()
            physical.publish(0.01, xyz=(-0.25, 0.0, 1.0))
            _, done, status = adapter.step([1.0, 1.0, 0.0, 0.0, 0.8, 0.0, 0.5])
        self.assertFalse(done)
        np.testing.assert_allclose(physical.commands[-1], [0, 0.4, 0, 0, -0.3, 0, 0.5])
        np.testing.assert_allclose(status["executed_action"], [0, 0.4, 0, 0, 0.3, 0, 0.5])
        self.assertEqual(status["safety"]["summary"]["clamped_steps"], 1)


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

        adapter.publish(0.1, wrench, xyz=(adapter.guard.config.eef_max_xyz[0] + 0.05, 0, 1))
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
