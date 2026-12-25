"""Exercise the complete expert rollout, including a previously slipping door pose."""

import unittest

import numpy as np

from .environment import make_env
from .scripted_policy import ScriptedDoorPolicy, run_episode


class ScriptedDoorTests(unittest.TestCase):
    def assert_opens(self, result):
        self.assertTrue(result["success"], result)
        self.assertGreaterEqual(result["door_deg"], 60.0)
        self.assertGreater(result["pull_start"]["tip_drop_m"], 0.04)
        self.assertGreater(result["pull_start"]["bolt_retraction_m"], 0.011)
        self.assertGreater(result["pull_start"]["press_deg"], 30)
        self.assertEqual(list(result["stage_start_steps"]),
                         ["approach", "align", "grasp", "turn", "pull"])

    def test_opens_fixed_and_offset_doors(self):
        for seed, randomize in ((0, False), (107, True)):
            with self.subTest(seed=seed, randomize=randomize):
                self.assert_opens(run_episode(seed, randomize, 400))

    def test_opens_right_doors_from_wrist_gaze(self):
        for scene, seed in (("door01", 0), ("door10", 107)):
            with self.subTest(scene=scene):
                result = run_episode(seed, True, 400, scene=scene,
                                     door_hand="right", wrist_gaze_init=True)
                self.assert_opens(result)
                self.assertGreater(result["handle_deg"], 0)

    def test_hinge_side_gaze_and_pull(self):
        for scene, yaw in (("door09", -20), ("door01", 10)):
            with self.subTest(scene=scene, yaw=yaw):
                env = make_env(scene=scene, door_hand="right", right_base_layout="hinge_side",
                               compliant_osc=True, wrist_gaze_init=True, horizon=320)
                self.addCleanup(env.close)
                env.placement_initializer.rotation = np.deg2rad(-90 + yaw)
                obs = env.reset()
                data, model = env.sim.data, env.sim.model
                camera = model.camera_name2id("robot0_eye_in_hand")
                local = (obs["handle_pos"] - data.cam_xpos[camera]) @ data.cam_xmat[camera].reshape(3, 3)
                half_extent = -local[2] * np.tan(np.deg2rad(model.cam_fovy[camera] / 2))
                self.assertLess(np.max(np.abs(local[:2])), half_extent)
                controller = env.robots[0].part_controllers["right"]
                np.testing.assert_allclose(controller.kp, 75)
                np.testing.assert_allclose(controller.kd, 2 * np.sqrt(75) * 1.2)

                panel = model.geom_name2id("Door_panel")
                elbow = model.body_name2id("robot0_link4")
                record = env._record_contact_events

                def check_contacts():
                    # Include contacts that end between 20 Hz observations.
                    for a, b in data.contact.geom:
                        if a == panel or b == panel:
                            self.assertNotEqual(model.geom_bodyid[b if a == panel else a], elbow)
                    record()

                env._record_contact_events = check_contacts
                policy = ScriptedDoorPolicy(env, obs)
                for _ in range(env.horizon):
                    obs, _, done, info = env.step(policy.action(obs))
                    if policy.stage == "align":
                        offset = obs["robot0_eef_pos"] - obs["handle_pos"]
                        self.assertLess(offset @ policy.grasp_rotation[:, 2], 0.004)
                    self.assertTrue(np.all(data.qpos[:7] > model.jnt_range[:7, 0]))
                    self.assertTrue(np.all(data.qpos[:7] < model.jnt_range[:7, 1]))
                    if done or info["success"]:
                        break
                self.assertTrue(info["success"], info["task_state"])

    def test_jaka_grasps_turns_and_holds(self):
        for hand, yaw in (("right", 20), ("left", 0)):
            with self.subTest(hand=hand):
                env = make_env(robot="JakaZu5", scene="door09", door_hand=hand,
                               wrist_gaze_init=True, compliant_osc=True, horizon=400)
                self.addCleanup(env.close)
                env.placement_initializer.rotation = np.deg2rad(-90 + yaw)
                obs = env.reset()
                policy = ScriptedDoorPolicy(env, obs)
                held = 0
                for _ in range(env.horizon):
                    obs, _, _, info = env.step(policy.action(obs))
                    if info["success"]:
                        held += 1
                        angle = info["task_state"]["door_angle"]
                        self.assertLess(angle, np.deg2rad(65))
                        self.assertGreaterEqual(angle, env.success_angle)
                        if held == 30:
                            break
                self.assertEqual(held, 30)
                self.assertEqual(env.force_limiter.trips, 0)

    def test_right_handle_geometry(self):
        env = make_env(door_hand="right", randomize_placement=True)
        self.addCleanup(env.close)
        obs = env.reset()
        data, model = env.sim.data, env.sim.model
        frame = data.get_body_xmat(env.door.frame_body)
        # An outside viewer looks along frame +Y with world +Z up.
        view_right = np.cross(frame[:, 1], [0, 0, 1])
        hinge, spindle = (data.xanchor[model.joint_name2id(name)] for name in env.door.joints[:2])
        self.assertGreater(np.dot(obs["handle_pos"] - hinge, view_right), 0)
        self.assertLess(np.dot(obs["handle_pos"] - spindle, view_right), 0)

    def test_wrist_gaze_starts_at_fixed_pose(self):
        for hand in ("left", "right"):
            with self.subTest(hand=hand):
                env = make_env(door_hand=hand, wrist_gaze_init=True, randomize_placement=True)
                self.addCleanup(env.close)
                robot = env.robots[0]
                camera = env.sim.model.camera_name2id("robot0_eye_in_hand")
                obs = env.reset()
                initial_qpos = robot.get_robot_joint_positions().copy()
                initial_handle = obs["handle_pos"].copy()
                for reset in (False, True):
                    if reset:
                        obs = env.reset()
                        self.assertFalse(np.allclose(obs["handle_pos"], initial_handle))
                    np.testing.assert_array_equal(robot.get_robot_joint_positions(), initial_qpos)
                    data = env.sim.data
                    optical_axis = -data.cam_xmat[camera].reshape(3, 3)[:, 2]
                    for origin in (data.cam_xpos[camera], obs["robot0_eef_pos"]):
                        to_handle = obs["handle_pos"] - origin
                        self.assertGreater(optical_axis @ to_handle / np.linalg.norm(to_handle), 0.85)

    def test_truncated_reach_is_a_failure(self):
        result = run_episode(0, False, 3)
        self.assertFalse(result["success"])
        self.assertEqual(result["steps"], 3)
