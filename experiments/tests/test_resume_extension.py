"""Resume extensions preserve completed episodes and reject changed experiments."""
import json
import tempfile
import unittest
from pathlib import Path

from experiments.runner import ladder, parser, prepare


class ResumeExtensionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.source = root / "weights"
        self.source.mkdir()
        (self.source / "config.json").write_text('{"test_model": true}')
        for name in ("encoder.pth.tar", "world_model.pth.tar"):
            (self.source / name).write_bytes(b"test-only-checkpoint")
        self.out = root / "run"
        self.original = self.config()
        prepare(self.original, resume=False)
        self.finished = self.out / "trial_00007" / "metrics.json"
        self.finished.parent.mkdir()
        self.finished.write_text('{"success":true}')
        self.revision = (self.out / "revision.json").read_bytes()

    def config(self, *extra):
        return ladder(parser().parse_args([
            "run", "--preset", "legacy", "--output", str(self.out), "--checkpoint-dir", str(self.source),
            "--seed", "7", "--trials", "1", *extra]))[0]

    def assert_original_preserved(self):
        self.assertEqual(json.loads((self.out / "config.json").read_text()), self.original)
        self.assertEqual(self.finished.read_text(), '{"success":true}')
        self.assertEqual((self.out / "revision.json").read_bytes(), self.revision)

    def test_extend_and_resume_without_replacing_finished_data(self):
        new = self.config("--trials", "10")
        prepare(new, resume=True)
        self.assertEqual(json.loads((self.out / "config.json").read_text()), new)
        self.assertEqual(self.finished.read_text(), '{"success":true}')
        self.assertEqual((self.out / "revision.json").read_bytes(), self.revision)
        prepare(new, resume=True)
        self.assertEqual(self.finished.read_text(), '{"success":true}')

    def test_reject_changed_seed_or_planner_while_extending(self):
        for extra in [("--seed", "8"), ("--horizon", "3"), ("--samples", "64"),
                      ("--action-repeat", "1"), ("--model-size", "1b")]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                prepare(self.config("--trials", "10", *extra), resume=True)
            self.assert_original_preserved()

    def test_reject_decrease(self):
        prepare(self.config("--trials", "10"), resume=True)
        with self.assertRaisesRegex(ValueError, "decrease"):
            prepare(self.original, resume=True)
        self.assertEqual(json.loads((self.out / "config.json").read_text())["trials"], 10)

    def test_reject_changed_checkpoint_before_updating_config(self):
        (self.source / "world_model.pth.tar").write_bytes(b"different-and-larger-test-checkpoint")
        with self.assertRaisesRegex(ValueError, "checkpoint files changed"):
            prepare(self.config("--trials", "10"), resume=True)
        self.assert_original_preserved()

    def test_extension_requires_resume(self):
        with self.assertRaises(ValueError):
            prepare(self.config("--trials", "10"), resume=False)
        self.assert_original_preserved()


if __name__ == "__main__":
    unittest.main()
