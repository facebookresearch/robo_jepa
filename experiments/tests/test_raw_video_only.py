"""Exercise the real post-episode branches without loading a model or simulator."""
import ast
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import os
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from experiments.runner import ROOT, commands, ladder, parser


class RawVideoOnlyTest(unittest.TestCase):
    def test_opt_in_command_and_default_config_compatibility(self):
        def config(*extra):
            return ladder(parser().parse_args(['run', "--preset", "legacy", '--output', '/tmp/raw-video-test', *extra]))[0]
        default = config()
        raw = config('--raw-video-only')
        self.assertNotIn('raw_video_only', default)
        self.assertTrue(raw.pop('raw_video_only'))
        self.assertEqual(default, raw)
        server0, planner0 = commands(default, Path('/tmp/trial'))
        server1, planner1 = commands(config('--raw-video-only'), Path('/tmp/trial'))
        self.assertEqual(server0, server1)
        self.assertEqual(planner1, planner0 + ['--raw-video-only'])

    def test_skips_composite_but_preserves_saved_arrays_raw_videos_and_terminator(self):
        source = ROOT / 'scripts/deployment/agents/world_model/policy_client.py'
        tree = ast.parse(source.read_text())
        blocks = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.If) or ast.unparse(node.test) != 'rank == 0':
                continue
            names = {ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}
            if 'process' in names or 'np.savez' in names:
                blocks.append(node)
        self.assertEqual(len(blocks), 2)
        code = compile(ast.Module(body=sorted(blocks, key=lambda n: n.lineno), type_ignores=[]), str(source), 'exec')
        recorded = []
        for raw_only in (False, True):
            with tempfile.TemporaryDirectory() as td:
                output = str(Path(td) / 'episode')
                args = SimpleNamespace(raw_video_only=raw_only, total_steps=1, episodes=1,
                                       goal_name='goal', model_name='model', execution_prefix=1,
                                       output_filename=output, gamma=.99, bypass_input=True)
                process = Mock(return_value=np.zeros((2, 8, 8, 3), dtype=np.uint8))
                video = Mock()
                env = SimpleNamespace(step=Mock(return_value=({}, 0, False, {})))
                raw_frames = [np.full((4, 4, 3), i, dtype=np.uint8) for i in (1, 2, 3)]
                ns = dict(np=np, os=os, pd=SimpleNamespace(DataFrame=lambda x: x), rank=0,
                          c=1, args=args, ep=0, task_name='task', env=env,
                          embodiment_name='franka_omron_state_delta',
                          split_7d_action=lambda x: {'eef_translation': x[:3]},
                          images=raw_frames, stats={'step': [0]}, global_stats=defaultdict(list),
                          emb_dists=[np.zeros(2)], mpc_dists=[np.zeros(2)], process=process,
                          frames=[], img_keys=['img_0', 'img_1'],
                          raw_images={'img_0': raw_frames, 'img_1': raw_frames},
                          poses=[np.arange(7)] * 3, joints=[np.arange(7)] * 3,
                          episode_rewards=[.4], episode_disc_return=.4,
                          episode_step_infos=[{'success': False, 'sim_steps': 200}],
                          logger=SimpleNamespace(info=lambda *x: None),
                          mediapy=SimpleNamespace(write_video=video))
                with redirect_stdout(StringIO()):
                    exec(code, ns)
                self.assertEqual(process.call_count, 0 if raw_only else 1)
                env.step.assert_called_once()
                np.testing.assert_array_equal(env.step.call_args.args[0]['eef_translation'], np.zeros(3))
                written = {Path(call.args[0]).name: call for call in video.call_args_list}
                self.assertEqual(set(written), {'episode_task_0_img_0_raw.mp4', 'episode_task_0_img_1_raw.mp4'} |
                                 (set() if raw_only else {'episode_task_0.mp4'}))
                for camera in (0, 1):
                    call = written[f'episode_task_0_img_{camera}_raw.mp4']
                    np.testing.assert_array_equal(call.args[1], np.stack(raw_frames))
                    self.assertEqual(call.kwargs['fps'], 5)
                with np.load(Path(td) / 'episode_task_0.npz') as data:
                    recorded.append({key: data[key].copy() for key in data.files})
        self.assertEqual(recorded[0].keys(), recorded[1].keys())
        for key in recorded[0]:
            np.testing.assert_array_equal(recorded[0][key], recorded[1][key])


if __name__ == '__main__':
    unittest.main()
