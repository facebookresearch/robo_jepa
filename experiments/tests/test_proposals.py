"""CPU checks for opt-in CEM ablations and historical configuration compatibility."""
import unittest
from pathlib import Path

import numpy as np
import torch

from app.robo_jepa.mpc.mpc_utils import sample_translation_noise, select_final_plan
from experiments.runner import PLANNER_DEFAULTS, commands, ladder, parser


def config(*args):
    return ladder(parser().parse_args(["run", "--preset", "legacy", "--output", "/tmp/proposal-test", *args]))[0]


class ProposalTest(unittest.TestCase):
    def test_legacy_random_stream_is_unchanged(self):
        np.random.seed(18)
        r = np.random.uniform(size=16)
        a = np.random.uniform(size=16) * 2 * np.pi
        b = np.random.uniform(size=16) * 2 * np.pi
        expected = np.stack([r * np.cos(a) * np.cos(b), r * np.cos(a) * np.sin(b), r * np.sin(a)], axis=1)
        next_expected = np.random.normal(size=4)
        np.random.seed(18)
        np.testing.assert_array_equal(sample_translation_noise(16), expected)
        np.testing.assert_array_equal(np.random.normal(size=4), next_expected)

    def test_gaussian_noise_has_unit_variance_in_each_axis(self):
        np.random.seed(42)
        samples = sample_translation_noise(100000, "gaussian")
        np.testing.assert_allclose(samples.mean(0), np.zeros(3), atol=0.012)
        np.testing.assert_allclose(samples.std(0), np.ones(3), atol=0.012)
        self.assertTrue((np.linalg.norm(samples, axis=1) > 1).any())

    def test_best_retains_a_sampled_route(self):
        # Averaging left/right routes can drive through the obstacle.
        plans = torch.tensor([[[0., 1., 0.]], [[0., -1., 0.]]])
        mean = plans.mean(0)
        scores = torch.tensor([1., 2.])
        self.assertIs(select_final_plan(mean, plans, scores), mean)
        chosen = select_final_plan(mean, plans, scores, "best")
        torch.testing.assert_close(chosen, plans[1])
        chosen.zero_()
        self.assertEqual(plans[1, 0, 1], -1)

    def test_historical_defaults_and_command_overrides(self):
        c = config()
        self.assertTrue(set(PLANNER_DEFAULTS).isdisjoint(c))
        c = config("--proposal-distribution", "gaussian", "--final-selection", "best",
                   "--action-repeat", "1", "--maxnorm", "0.2", "--robot-init-std", "0.1",
                   "--momentum-std", "0.4")
        self.assertEqual(c["proposal_distribution"], "gaussian")
        self.assertEqual(c["final_selection"], "best")
        _, planner = commands(c, Path("/tmp/trial"))
        for flag, value in [("--action_repeat", "1"), ("--maxnorm", "0.2"),
                            ("--robot_init_std", "0.1"), ("--momentum_std", "0.4")]:
            self.assertEqual(planner[planner.index(flag) + 1], value)

    def test_invalid_scales(self):
        for flag, value in [("--maxnorm", "0"), ("--robot-init-std", "nan"),
                            ("--momentum-std", "1"), ("--momentum-std", "-0.1")]:
            with self.assertRaises(ValueError):
                config(flag, value)


if __name__ == "__main__":
    unittest.main()
