"""Exercise the complete expert rollout, including a previously slipping door pose."""

import unittest

import numpy as np

from .environment import make_env
from .scripted_policy import run_episode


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
