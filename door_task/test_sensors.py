"""Sensor alignment during an actual grasp, without requiring a graphics backend."""

import unittest

import numpy as np

from .environment import make_env
from .scripted_policy import ScriptedDoorPolicy
from .sensors import training_observation


class TrainingSensorTests(unittest.TestCase):
    def test_grasp_and_reset(self):
        env = make_env(training_sensors=True)
        self.addCleanup(env.close)
        obs = env.reset()
        initial = training_observation(obs)
        self.assertEqual(set(initial), {"time_s", "proprio", "wrist_wrench", "wrist_imu",
                                        "fingerpad_normal_force"})
        self.assertEqual(initial["proprio"].shape, (23,))
        np.testing.assert_array_equal(initial["fingerpad_normal_force"], [0, 0])

        policy = ScriptedDoorPolicy(env, obs)
        bilateral = False
        for step in range(1, 401):
            obs, _, done, info = env.step(policy.action(obs))
            sample = training_observation(obs)
            self.assertAlmostEqual(sample["time_s"], step / env.control_freq)
            np.testing.assert_allclose(sample["proprio"][-2:],
                                       [np.subtract(*obs["robot0_gripper_qpos"]),
                                        np.subtract(*obs["robot0_gripper_qvel"])], atol=1e-6)
            for name in ("wrist_wrench", "wrist_imu"):
                self.assertEqual(sample[name].shape, (6,))
                self.assertTrue(np.isfinite(sample[name]).all())
            if policy.stage in ("grasp", "turn"):
                bilateral |= bool(np.all(sample["fingerpad_normal_force"] > 0.1))
            if done or info["success"]:
                break
        self.assertTrue(info["success"])
        self.assertTrue(bilateral)
        reset = training_observation(env.reset())
        self.assertEqual(reset["time_s"], 0)
        np.testing.assert_array_equal(reset["fingerpad_normal_force"], [0, 0])
