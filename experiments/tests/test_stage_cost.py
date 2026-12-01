"""CPU integration tests: intermediate goal costs change actual CEM trajectory choice."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from app.robo_jepa.mpc.mpc_utils import cem, l1
from experiments.runner import ladder, parser


class State:
    def __init__(self, batch=1):
        self.features = torch.zeros(batch, 1, 2, 1, 1, 1)

    def repeat(self, n):
        return State(n)

    def to(self, device):
        return self


class StageCostTest(unittest.TestCase):
    def plan(self, weight=None, horizon=2):
        scores = []
        def objective(goal, predicted):
            scores.append(predicted.clone())
            return l1(goal, predicted)
        tick = 0
        def step(action, history, **kwargs):
            nonlocal tick
            # A reaches exactly at the endpoint after a large detour. B stays near goal.
            errors = [0.0 if tick == horizon - 1 else 2.0, 0.2]
            tick += 1
            return torch.tensor(errors).reshape(2, 1, 1, 1, 1, 1).expand(2, 1, 2, 1, 1, 1), history
        np.random.seed(3)
        kwargs = {} if weight is None else {"stage_cost_weight": weight}
        with patch("app.robo_jepa.mpc.mpc_utils.sample_translation_noise",
                   return_value=np.array([[0.1, 0., 0.], [-0.1, 0., 0.]])):
            result = cem(None, State(), torch.zeros(1, 1, 2, 1, 1, 1), samples=2, cutoff=2,
                         cem_steps=1, rollout=horizon, maxnorm=1., robot_init_std=1.,
                         momentum_mean=0., step_func=step, device="cpu", objective=objective,
                         final_selection="best", **kwargs)
        return result, len(scores)

    def test_stage_cost_favors_near_goal_path_over_terminal_only_detour(self):
        terminal, terminal_calls = self.plan(0.)
        mixed, mixed_calls = self.plan(0.5)
        self.assertGreater(terminal[1][-1][0, 0].item(), 0.)
        self.assertLess(mixed[1][-1][0, 0].item(), 0.)
        # Elite averages per view: terminal (0 - .2)/2; mixture (-.5 - .2)/2.
        torch.testing.assert_close(terminal[0][0], torch.tensor([-.1, -.1]))
        torch.testing.assert_close(mixed[0][0], torch.tensor([-.35, -.35]))
        self.assertEqual((terminal_calls, mixed_calls), (1, 2))

    def test_zero_is_identical_to_default_and_one_step_blend_is_identity(self):
        for a, b in [(self.plan(), self.plan(0.)), (self.plan(0., 1), self.plan(1., 1))]:
            self.assertEqual(a[1], b[1])
            for list_a, list_b in zip(a[0], b[0]):
                for x, y in zip(list_a, list_b):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_invalid_weights_and_dict_goals_fail_before_model_execution(self):
        for w in (-.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                cem(None, State(), None, stage_cost_weight=w)
        with self.assertRaisesRegex(ValueError, "subgoal"):
            cem(None, State(), {1: torch.zeros(1)}, stage_cost_weight=.5)

    def test_config_preserves_defaults_and_records_nondefault(self):
        def config(*args):
            return ladder(parser().parse_args(["run", "--preset", "legacy", "--output", "/tmp/stage-cost", *args]))[0]
        self.assertNotIn("stage_cost_weight", config())
        self.assertEqual(config("--stage-cost-weight", ".5")["stage_cost_weight"], .5)
        for value in ("-1", "1.1", "nan"):
            with self.assertRaises(ValueError):
                config("--stage-cost-weight", value)


if __name__ == "__main__":
    unittest.main()
