"""Keep execution diagnostics in the same coordinate frames as the simulator."""
import unittest

import numpy as np

from experiments.instrument import action_diagnostic


class ActionDiagnosticsTest(unittest.TestCase):
    def test_rotated_base_and_blocked_motion(self):
        # A 90-degree base yaw maps base +x onto world +y.
        proprio = np.zeros(14)
        proprio[3:7] = [0, 0, np.sqrt(0.5), np.sqrt(0.5)]
        before = {"proprio_robocasa": proprio, "pose": [0, 0.35, 0]}
        after_proprio = proprio.copy()
        after_proprio[7] = 0.02
        after = {"proprio_robocasa": after_proprio, "pose": [0, 0.37, 0]}
        scene = {"init": {"reach_home_world": [0, 0, 0], "reach_goal_world": [0, 0.4, 0]},
                 "goal": {"pose": [0, 0.39, 0]}}
        row = action_diagnostic({"eef_translation": [0.1, 0, 0]}, before, after,
                                {"blocking_converged": False, "sim_steps": 200}, scene)
        self.assertAlmostEqual(row["command_error_m"], 0.08)
        self.assertAlmostEqual(row["realized_fraction_along_command"], 0.2)
        self.assertAlmostEqual(row["intended_target_home_radius_m"], 0.45)
        self.assertTrue(row["workspace_projection_expected"])
        self.assertAlmostEqual(row["distance_goal_pose_m"], 0.02)
        self.assertAlmostEqual(row["distance_env_target_m"], 0.03)
        self.assertIsNone(row["joint_guard_active"])

    def test_zero_command_and_missing_proprio(self):
        row = action_diagnostic({"eef_translation": [0, 0, 0]}, {}, {"pose": [0, 0, 0]}, {}, {})
        self.assertEqual(row["intended_norm_m"], 0)
        self.assertNotIn("command_error_m", row)


if __name__ == "__main__":
    unittest.main()
