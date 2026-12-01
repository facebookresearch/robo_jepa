"""Planner randomness can change without changing the paired task/environment."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.runner import commands, ladder, parser, run_trial, task_spec


def config(output, *extra):
    return ladder(parser().parse_args(["run", "--preset", "legacy", "--output", str(output), "--seed", "7", *extra]))[0]


class PlannerSeedTest(unittest.TestCase):
    def test_default_config_compatibility(self):
        c = config("/tmp/seed-test")
        self.assertNotIn("planner_seed_offset", c)
        self.assertEqual(c, config("/tmp/seed-test", "--planner-seed-offset", "0"))
        with self.assertRaises(ValueError):
            config("/tmp/seed-test", "--planner-seed-offset", "-1")

    def test_task_and_commands_are_unaffected(self):
        for task in ("reach", "object_reach", "obstacle_reach", "push"):
            original = config("/tmp/seed-test", "--task", task)
            offset = config("/tmp/seed-test", "--task", task, "--planner-seed-offset", "1000")
            for seed in (7, 8):
                self.assertEqual(task_spec(original, seed), task_spec(offset, seed))
            self.assertEqual(commands(original, Path("/tmp/trial")), commands(offset, Path("/tmp/trial")))

    def test_actual_launch_environment_separates_seeds(self):
        for offset in (0, 1000):
            with tempfile.TemporaryDirectory() as td:
                c = config(td, "--planner-seed-offset", str(offset))
                # Stop exactly at process creation: inspect the real launch environment
                # without starting a server, taking ports, or touching the GPU.
                with patch("experiments.runner.socket.socket"), \
                     patch("experiments.runner.subprocess.Popen", side_effect=RuntimeError("stop-before-spawn")) as spawn:
                    with self.assertRaisesRegex(RuntimeError, "stop-before-spawn"):
                        run_trial(c, 8)
                env = spawn.call_args.kwargs["env"]
                self.assertEqual(env["EXPERIMENT_TASK_SEED"], "8")
                self.assertEqual(env["EXPERIMENT_SEED"], str(8 + offset))
                task = json.loads((Path(td) / "trial_00008/tasks/task.json").read_text())
                self.assertEqual(task["init"]["reach_task_seed"], 8)
                self.assertEqual(task["goal"]["reach_task_seed"], 8)
                server = spawn.call_args.args[0]
                self.assertEqual(server[server.index("--seed") + 1], str(c["scene"]))


if __name__ == "__main__":
    unittest.main()
