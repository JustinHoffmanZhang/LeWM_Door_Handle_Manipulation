"""JAKA model, reset geometry and physics-rate force limiting."""
from pathlib import Path
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from robosuite.models.grippers import ALL_GRIPPERS, GRIPPER_MAPPING
from robosuite.models.robots.robot_model import REGISTERED_ROBOTS
from robosuite.robots import FixedBaseRobot, ROBOT_CLASS_MAPPING

from door_scenes import SCENES
from .environment import make_env
from .jaka_robot import (
    JakaZu5, PGI14080Gripper, JAKA_TOOL_MASS_KG, JAKA_TCP_OFFSET_M,
    JAKA_WRIST_CAM_POS_M, JAKA_WRIST_CAM_QUAT, JAKA_WRIST_GAZE_QPOS_RIGHT,
)
from .scripted_policy import ScriptedDoorPolicy
from .verify_jaka import YAWS, handle_visible


class JakaRobotTests(unittest.TestCase):
    def test_official_links_and_limits(self):
        self.assertIs(REGISTERED_ROBOTS["JakaZu5"], JakaZu5)
        self.assertIs(ROBOT_CLASS_MAPPING["JakaZu5"], FixedBaseRobot)
        arm = JakaZu5()
        self.assertEqual(arm.dof, 6)
        self.assertEqual(arm.init_qpos.shape, (6,))
        source = ET.parse(Path(__file__).parent / "assets/jaka_zu5/jaka_zu5.urdf")
        model = arm.get_model()
        self.assertEqual(model.nmesh, 7)
        for link in source.findall("link"):
            if link.get("name") == "world":
                continue
            name = arm.naming_prefix + link.get("name")
            mesh = arm.asset.find(f"mesh[@name='{name}']")
            self.assertEqual(Path(mesh.get("file")).name,
                             Path(link.find("visual/geometry/mesh").get("filename")).name)
            self.assertGreater(model.mesh(name).vertnum[0], 100)
            self.assertAlmostEqual(model.body(name).mass[0], float(link.find("inertial/mass").get("value")))
        for joint in source.findall("joint[@type='revolute']"):
            limit = joint.find("limit")
            compiled = model.joint(arm.naming_prefix + joint.get("name"))
            np.testing.assert_allclose(compiled.range, [float(limit.get(k)) for k in ("lower", "upper")])

    def test_gripper_and_wrist(self):
        self.assertIn("PGI14080Gripper", ALL_GRIPPERS)
        self.assertIs(GRIPPER_MAPPING["PGI14080Gripper"], PGI14080Gripper)
        env = make_env(robot="JakaZu5", door_hand="right", wrist_gaze_init=True, compliant_osc=True)
        self.addCleanup(env.close)
        obs = env.reset()
        robot = env.robots[0]
        model = env.sim.model._model
        grip = robot.gripper["right"]
        self.assertEqual(grip.dof, 1)
        self.assertEqual(len(grip.actuators), 2)
        np.testing.assert_allclose(obs["robot0_joint_pos"], JAKA_WRIST_GAZE_QPOS_RIGHT)
        np.testing.assert_allclose([model.joint(j).range for j in grip.joints], [[0, .04], [0, .04]])
        np.testing.assert_allclose(grip.format_action([1]), [.8, .8])
        prefix = grip.naming_prefix
        housing = model.geom(prefix + "housing")
        np.testing.assert_allclose(2 * housing.size, [.095, .0617, .086])
        self.assertLess(max(housing.rgba[:3]), .1)
        self.assertEqual(model.body(prefix + "right_gripper").mass[0], 1.0)
        self.assertAlmostEqual(model.body_subtreemass[housing.bodyid[0]], JAKA_TOOL_MASS_KG)
        np.testing.assert_allclose(model.body(prefix + "eef").pos, [0, 0, JAKA_TCP_OFFSET_M])
        cam = model.camera("robot0_eye_in_hand")
        np.testing.assert_allclose(cam.pos, JAKA_WRIST_CAM_POS_M)
        np.testing.assert_allclose(cam.quat, JAKA_WRIST_CAM_QUAT)
        self.assertEqual(cam.fovy[0], 58)
        controller = robot.part_controllers["right"]
        self.assertEqual(controller.input_ref_frame, "world")
        np.testing.assert_allclose(controller.kp, 75)
        np.testing.assert_allclose(controller.kd, 2 * np.sqrt(75) * 1.2)

    def test_all_reset_sightlines(self):
        for scene in SCENES:
            env = make_env(robot="JakaZu5", door_hand="right", scene=scene, wrist_gaze_init=True)
            try:
                for yaw in YAWS:
                    with self.subTest(scene=scene, yaw=yaw):
                        env.placement_initializer.rotation = np.deg2rad(-90 + yaw)
                        obs = env.reset()
                        self.assertTrue(handle_visible(env, obs["handle_pos"]))
            finally:
                env.close()

    def test_directional_yield_on_locked_door(self):
        env = make_env(robot="JakaZu5", door_hand="right", compliant_osc=True)
        self.addCleanup(env.close)
        obs = env.reset()
        policy = ScriptedDoorPolicy(env, obs)
        for _ in range(140):
            obs = env.step(policy.action(obs))[0]
        self.assertGreater(policy.contact_steps, 5)
        limiter = env.force_limiter
        before = limiter.interventions
        for _ in range(25):
            env.step([0, 1, 0, 0, 0, 0, 1])
        self.assertEqual(limiter.samples, 165 * 25)
        self.assertGreater(limiter.interventions, before)
        self.assertLess(limiter.peak_force, 45.)
        self.assertLess(limiter.peak_torque, 12.)
        env.reset()
        self.assertEqual(env.force_limiter.samples, 0)

    def test_panda_impulse_falls_back_and_counts_only_measured_trip(self):
        env = make_env(robot="Panda", inner_force_limit=True)
        self.addCleanup(env.close)
        env.reset()
        limiter = env.force_limiter
        controller = env.robots[0].part_controllers["right"]
        body = limiter.model.site_bodyid[limiter.site.id]
        limiter.data.xfrc_applied[body, 0] = 500.0
        mujoco.mj_step1(limiter.model, limiter.data)
        compensation = controller.torque_compensation.copy()
        limiter.ctrl[limiter.indices] = compensation - 5.0
        limiter.apply(controller)
        self.assertEqual(limiter.interventions, 1)
        self.assertEqual(limiter.trips, 0)
        np.testing.assert_allclose(limiter.ctrl[limiter.indices], compensation, atol=1e-8)

        mujoco.mj_step2(limiter.model, limiter.data)
        limiter.data.xfrc_applied[body, 0] = 0.0
        limiter.measure()
        self.assertGreaterEqual(limiter.force_norm, 45.0)
        self.assertEqual(limiter.trips, 1)

    def test_limiter_keeps_first_acceptable_or_lowest_load_blend(self):
        env = make_env(inner_force_limit=True)
        self.addCleanup(env.close)
        env.reset()
        limiter = env.force_limiter
        controller = env.robots[0].part_controllers["right"]
        compensation = controller.torque_compensation.copy()

        # A flat response around the command defeats the Jacobian probes.
        # Half the command meets the target in one case and only improves
        # the load in the other, where further damping increases the torque.
        def wrench():
            delta = limiter.ctrl[limiter.indices][0] - compensation[0]
            torque = half_torque if np.isclose(delta, 2.0) else 12.0
            return np.zeros(3), np.array([torque, 0., 0.])

        for half_torque in (7.0, 10.0):
            with self.subTest(half_torque=half_torque), patch.object(limiter, "_world_wrench", wrench):
                limiter.ctrl[limiter.indices] = compensation + 4.0
                limiter.apply(controller)
                np.testing.assert_allclose(limiter.ctrl[limiter.indices], compensation + 2.0)
                self.assertEqual(limiter.trips, 0)

    def test_explicit_limiter_and_robot_validation(self):
        with self.assertRaises(ValueError):
            make_env(robot="Other")
        env = make_env(inner_force_limit=True)
        self.addCleanup(env.close)
        env.reset()
        env.step(np.zeros(7))
        self.assertEqual(env.force_limiter.samples, 25)
