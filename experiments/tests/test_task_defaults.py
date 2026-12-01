"""Task defaults match the recorded benchmark without changing other tasks."""
import json
import unittest
from pathlib import Path

from experiments.runner import commands, ladder, parser


FIXTURES = Path(__file__).with_name("fixtures")
MACHINE_FIELDS = {"output", "models_dir", "port", "master_port"}


def resolved(*args):
    namespace = parser().parse_args(["run", "--output", "/tmp/task-defaults", *args])
    return namespace, ladder(namespace)[0]


class TaskDefaultsTest(unittest.TestCase):
    def test_short_user_command_matches_measured_n256_recipe(self):
        args, config = resolved("--task", "obstacle_reach", "--model-size", "1B", "--trials", "10")
        expected = json.loads((FIXTURES / "obstacle_n256_config.json").read_text())
        self.assertEqual({k: v for k, v in config.items() if k not in MACHINE_FIELDS}, expected)
        self.assertFalse(args.report)
        server, planner = commands(config, Path("/tmp/trial"))
        self.assertIn("left_to_right", server)
        self.assertIn("--raw-video-only", planner)

    def test_other_tasks_and_legacy_preset_keep_previous_defaults(self):
        expected = json.loads((FIXTURES / "legacy_task_defaults.json").read_text())
        for task in ("reach", "object_reach", "push"):
            _, config = resolved("--task", task)
            self.assertEqual({k: v for k, v in config.items() if k not in MACHINE_FIELDS}, expected[task])
        _, config = resolved("--preset", "legacy")
        self.assertEqual({k: v for k, v in config.items() if k not in MACHINE_FIELDS}, expected["obstacle_reach"])

    def test_explicit_options_override_task_defaults(self):
        args, config = resolved("--samples", "64", "--seed", "2", "--trials", "3",
                                "--horizon", "3", "--model-size", "100M", "--report",
                                "--quant", "none", "--attn", "sdpa", "--no-raw-video-only",
                                "--obstacle-direction", "right_to_left", "--init-std", "0.1")
        self.assertEqual((config["samples"], config["seed"], config["trials"], config["horizon"]), (64, 2, 3, 3))
        self.assertEqual(config["model_size"], "100m")
        self.assertEqual(config["obstacle_direction"], "right_to_left")
        self.assertNotIn("quant_load_cpu", config)
        self.assertNotIn("raw_video_only", config)
        self.assertTrue(args.report)
        _, planner = commands(config, Path("/tmp/trial"))
        self.assertEqual(planner[planner.index("--robot_init_std") + 1], "0.1")

    def test_named_presets_keep_historical_geometry(self):
        args = parser().parse_args(["run", "--preset", "smoke", "--output", "/tmp/smoke"])
        configs = ladder(args)
        self.assertEqual([c["samples"] for c in configs], [16, 64, 256])
        self.assertEqual((configs[0]["seed"], configs[0]["horizon"], configs[0]["planning_steps"]), (0, 5, 6))
        self.assertNotIn("obstacle_direction", configs[0])

    def test_running_cost_cannot_silently_ignore_new_planner_controls(self):
        with self.assertRaisesRegex(ValueError, "legacy CEM"):
            resolved("--running-cost")
        _, config = resolved("--preset", "legacy", "--running-cost")
        self.assertTrue(config["running_cost"])


if __name__ == "__main__":
    unittest.main()
