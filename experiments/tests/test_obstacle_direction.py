import json
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/deployment'))
import robots.robocasa.blocking_robot_env as module
from experiments.runner import ladder,parser,commands

class DirectionTest(unittest.TestCase):
    def wrapper(self,direction):
        w=object.__new__(module.ObstacleReachBlockingRoboCasaEnv)
        env=SimpleNamespace(_get_base_world_pose=lambda:(np.zeros(3),np.eye(3)),_reach_home_eef_pos=np.array([.4,0,1.25]),_reach_min_distance=.2,_reach_max_distance=.35)
        for k,v in dict(_env=env,_obstacle_clearance_m=.03,_obstacle_lateral_jitter_std=.015,_obstacle_endpoint_below_top_m=.05,_obstacle_direction=direction).items():object.__setattr__(w,k,v)
        return w
    def test_sides_clearance_height_and_band_for_many_seeds(self):
        meta=dict(world_pos=[.4,0,1.103],world_top_z=1.283,y_half_extent_m=.135,name='test')
        for direction,sign in [('left_to_right',1),('right_to_left',-1)]:
            w=self.wrapper(direction)
            for seed in range(20):
                a,b=w._sample_obstacle_reach_targets(seed,meta)
                self.assertGreaterEqual(sign*a[1],.165)
                self.assertLessEqual(sign*b[1],-.165)
                self.assertGreaterEqual(np.linalg.norm(a-b),.2)
                self.assertLessEqual(np.linalg.norm(a-b),.35)
                self.assertTrue(np.all(np.abs(np.array([a[2],b[2]])-1.233)<=module._OBSTACLE_REACH_ENDPOINT_Z_TOL_M))
    def test_random_matches_previous_sampler_bitwise(self):
        fixture=Path(__file__).with_name('fixtures')/'obstacle_random_targets.json'
        expected=json.loads(fixture.read_text())
        w=self.wrapper('random')
        for seed,targets in expected['seeds'].items():
            np.testing.assert_array_equal(w._sample_obstacle_reach_targets(int(seed),expected['meta']),targets)
    def test_cli_records_nondefault_and_omits_default(self):
        base=['run', "--preset", "legacy",'--output','/tmp/direction-check']
        default=ladder(parser().parse_args(base))[0];self.assertNotIn('obstacle_direction',default)
        c=ladder(parser().parse_args(base+['--obstacle-direction','left_to_right']))[0]
        server,_=commands(c,Path('/tmp/trial'))
        self.assertEqual(server[server.index('--obstacle-direction')+1],'left_to_right')
if __name__=='__main__':unittest.main()
