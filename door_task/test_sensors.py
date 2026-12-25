"""Wrist camera format and sensor alignment during an actual grasp."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import door_v1

from .environment import camera_observation, make_env
from .scripted_policy import ScriptedDoorPolicy
from .sensors import training_observation


class TrainingSensorTests(unittest.TestCase):
    def test_jaka_native_proprio_and_depth(self):
        env = make_env(robot="JakaZu5", door_hand="right", camera_obs=True,
                       training_sensors=True, wrist_only=True, camera_depths=True)
        self.addCleanup(env.close)
        for obs in (env.reset(), env.step(np.r_[np.zeros(6), 1.])[0]):
            sample = training_observation(obs)
            self.assertEqual(sample["proprio"].shape, (21,))
            expected = np.r_[obs["robot0_joint_pos"], obs["robot0_joint_vel"],
                             obs["robot0_eef_pos"], obs["robot0_eef_quat_site"],
                             sum(obs["robot0_gripper_qpos"]), sum(obs["robot0_gripper_qvel"])]
            np.testing.assert_allclose(sample["proprio"], expected, atol=1e-6)
            depth = sample["depth_m_wrist"]
            self.assertEqual(depth.dtype, np.float32)
            self.assertEqual(depth.shape, (256, 256))
            self.assertTrue(np.all(np.isfinite(depth) & (depth > 0)))
            self.assertLess(depth[128, 128], 1.0)

    def test_native_wrist_depth(self):
        env = make_env(camera_obs=True, training_sensors=True, wrist_only=True, camera_depths=True)
        self.addCleanup(env.close)
        for obs in (env.reset(), env.step(np.zeros(7))[0]):
            sample = training_observation(obs)
            self.assertNotIn("pixels", sample)
            self.assertEqual(sample["pixels_wrist"].shape, (256, 256, 3))
            depth = sample["depth_m_wrist"]
            self.assertEqual(depth.dtype, np.float32)
            self.assertEqual(depth.shape, (256, 256))
            self.assertTrue(np.all(np.isfinite(depth) & (depth > 0)))

    def test_native_depth_collection_and_resume(self):
        for flags in (["--jaka-v2"], ["--jaka", "--camera-depths"]):
            with self.subTest(flags=flags), TemporaryDirectory() as directory:
                root = Path(directory) / "external" / "dataset"
                argv = ["door_v1.py", *flags, "--data-root", str(root), "--episodes", "1"]
                samples = []

                def capture(obs):
                    samples.append(training_observation(obs)["depth_m_wrist"].copy())
                    return camera_observation(obs)

                with (redirect_stdout(StringIO()), patch("sys.argv", argv),
                      patch.object(door_v1, "HORIZON", 3),
                      patch.object(door_v1, "disk_free", return_value=100 * door_v1.GB),
                      patch("door_task.environment.camera_observation", side_effect=capture)):
                    door_v1.main()
                    door_v1.main()
                self.assertEqual(len(samples), 4)
                self.assertTrue((root / "manifest.csv").is_file())
                self.assertTrue((root / ".pipeline.lock").is_file())
                with h5py.File(door_v1.episode_path(root, 0)) as episode:
                    v2 = "--jaka-v2" in flags
                    self.assertEqual(episode.attrs["right_base_layout"], "hinge_side" if v2 else "legacy")
                    self.assertEqual(episode.attrs["compliant_osc"], v2)
                    self.assertTrue(episode.attrs["camera_depths"])
                    depth = episode["obs/depth_m_wrist"]
                    self.assertEqual(depth.shape, (4, 256, 256))
                    self.assertEqual(depth.dtype, np.float32)
                    np.testing.assert_array_equal(depth[:], samples)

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
