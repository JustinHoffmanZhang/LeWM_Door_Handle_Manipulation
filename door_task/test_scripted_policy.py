"""Exercise the complete expert rollout, including a previously slipping door pose."""

import unittest

from .scripted_policy import run_episode


class ScriptedDoorTests(unittest.TestCase):
    def test_opens_fixed_and_offset_doors(self):
        for seed, randomize in ((0, False), (107, True)):
            with self.subTest(seed=seed, randomize=randomize):
                result = run_episode(seed, randomize, 400)
                self.assertTrue(result["success"], result)
                self.assertGreaterEqual(result["door_deg"], 60.0)
                self.assertGreater(result["pull_start"]["tip_drop_m"], 0.04)
                self.assertGreater(result["pull_start"]["bolt_retraction_m"], 0.011)
                self.assertGreater(result["pull_start"]["press_deg"], 30)
                self.assertEqual(list(result["stage_start_steps"]),
                                 ["approach", "align", "grasp", "turn", "pull"])

    def test_truncated_reach_is_a_failure(self):
        result = run_episode(0, False, 3)
        self.assertFalse(result["success"])
        self.assertEqual(result["steps"], 3)
