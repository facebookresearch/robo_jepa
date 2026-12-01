"""No-simulator regression tests for native RoboCasa training-frame proprioception."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.deployment.robots.robocasa.robot_env import RoboCasaEnv


def native_obs():
    # Quaternion signs are data: preserve them rather than applying scipy's choice.
    return {
        "robot0_base_pos": np.array([2., -1., .7]),
        "robot0_base_quat": np.array([0., 0., -.7071067811865476, -.7071067811865476]),
        "robot0_base_to_eef_pos": np.array([.4, -.2, .45]),
        "robot0_base_to_eef_quat": np.array([-.9, -.1, -.2, .3741657387]),
        "robot0_base_to_eef_quat_site": np.array([0., 0., 0., 1.]),
        "robot0_gripper_qpos": np.array([.021, -.021]),
    }


def fallback_env(center_height=.7, translation=(2., -1., 0.)):
    env = object.__new__(RoboCasaEnv)
    center = np.array(translation) + np.array([0., 0., center_height])
    base_R = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    relative_pos = np.array([.4, -.2, .45])
    relative_R = Rotation.from_euler("xyz", [190, 15, 0], degrees=True).as_matrix()
    eef_R = base_R @ relative_R
    eef = center + base_R @ relative_pos
    quat_xyzw = Rotation.from_matrix(eef_R).as_quat()
    quat_wxyz = quat_xyzw[[3, 0, 1, 2]]
    def site_id(name):
        if name != "mobilebase0_center":
            raise ValueError(name)
        return 0
    data = SimpleNamespace(site_xpos=np.stack([center, eef]),
                           site_xmat=np.stack([base_R.reshape(-1), np.eye(3).reshape(-1)]),
                           get_site_xmat=lambda name: base_R,
                           get_body_xquat=lambda name: quat_wxyz,
                           get_body_xmat=lambda name: eef_R)
    model = SimpleNamespace(site_name2id=site_id)
    robot = SimpleNamespace(arms=["right"], eef_site_id={"right": 1},
                            robot_model=SimpleNamespace(
                                base=SimpleNamespace(correct_naming=lambda name: "mobilebase0_" + name),
                                eef_name={"right": "robot0_right_hand"}))
    env._env = SimpleNamespace(sim=SimpleNamespace(model=model, data=data), robots=[robot])
    return env, center, relative_pos, relative_R


class RoboCasaProprioTest(unittest.TestCase):
    def test_native_sensor_layout_and_quaternion_signs(self):
        env = object.__new__(RoboCasaEnv)  # no simulator needed when native sensors exist
        obs = native_obs()
        actual = env._build_robocasa_proprio(obs)
        expected = np.concatenate([obs["robot0_base_pos"], obs["robot0_base_quat"],
                                   obs["robot0_base_to_eef_pos"], obs["robot0_base_to_eef_quat"][:3], [.021]])
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.shape, (14,))
        self.assertEqual(actual.dtype, np.float64)
        # The site-oriented quaternion is deliberately different from the required body one.
        self.assertFalse(np.array_equal(actual[10:13], obs["robot0_base_to_eef_quat_site"][:3]))

    def test_center_site_fallback_handles_yaw_torso_height_and_body_rotation(self):
        from robosuite.utils.transform_utils import mat2quat
        for height in (.7, .91):
            env, center, rel_pos, rel_R = fallback_env(center_height=height)
            actual = env._build_robocasa_proprio({"robot0_gripper_qpos": [.021, -.021]})
            np.testing.assert_allclose(actual[:3], center, atol=1e-7)
            np.testing.assert_allclose(actual[7:10], rel_pos, atol=1e-7)
            np.testing.assert_allclose(actual[10:13], mat2quat(rel_R)[:3], atol=1e-6)
            self.assertAlmostEqual(actual[9], .45)
            # Old floor-body reconstruction would have returned .45 + height.
            self.assertNotAlmostEqual(actual[9], .45 + height)

    def test_world_translation_leaves_relative_state_unchanged(self):
        env_a, _, _, _ = fallback_env(translation=(2., -1., 0.))
        env_b, _, _, _ = fallback_env(translation=(4., 3., .2))
        obs = {"robot0_gripper_qpos": [.021, -.021]}
        a, b = env_a._build_robocasa_proprio(obs), env_b._build_robocasa_proprio(obs)
        np.testing.assert_allclose(b[:3] - a[:3], [2., 4., .2], atol=1e-7)
        np.testing.assert_allclose(a[3:], b[3:], atol=1e-7)

    def test_metric_action_delta_stays_in_relative_xyz_slots(self):
        env = object.__new__(RoboCasaEnv)
        before, after = native_obs(), native_obs()
        delta = np.array([.02, -.03, .01])
        after["robot0_base_to_eef_pos"] += delta
        difference = env._build_robocasa_proprio(after) - env._build_robocasa_proprio(before)
        expected = np.zeros(14)
        expected[7:10] = delta
        np.testing.assert_allclose(difference, expected, atol=1e-12)

    def test_missing_native_sensors_and_site_fail_instead_of_using_floor_body(self):
        env, _, _, _ = fallback_env()
        def missing(name):
            raise ValueError("site missing")
        env._env.sim.model.site_name2id = missing
        with self.assertRaises((RuntimeError, ValueError)):
            env._build_robocasa_proprio({"robot0_gripper_qpos": [.021, -.021]})


if __name__ == "__main__":
    unittest.main()
